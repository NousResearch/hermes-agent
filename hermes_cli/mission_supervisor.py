"""Infrastructure-aware mission supervisor and run monitor.

Guarantees:
1. Distinguishes: queued, running, waiting_for_approval, completed, failed, infra_blocked, lost_or_orphaned.
2. Circuit breaker: if a run returns run_not_found or a checkpoint write fails:
   - Records the diagnostic failure.
   - Transitions affected mission to INFRA_BLOCKED.
   - Stops repeated polling of invalid/unresolvable run IDs.
   - Sends a deduplicated alert (suppressing identical alerts until state materially changes).
   - Allows unrelated safe work to continue.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional
import urllib.request
import urllib.error

logger = logging.getLogger(__name__)

STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_WAITING_FOR_APPROVAL = "waiting_for_approval"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
STATUS_INFRA_BLOCKED = "infra_blocked"
STATUS_LOST_OR_ORPHANED = "lost_or_orphaned"

VALID_SUPERVISOR_STATES = {
    STATUS_QUEUED,
    STATUS_RUNNING,
    STATUS_WAITING_FOR_APPROVAL,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_INFRA_BLOCKED,
    STATUS_LOST_OR_ORPHANED,
}


@dataclass
class RunStatusResult:
    run_id: str
    status: str
    raw_status: Optional[str] = None
    approval: Optional[dict[str, Any]] = None
    output: str = ""
    error: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)
    is_terminal: bool = False
    is_invalid_run_id: bool = False


class MissionSupervisor:
    """Supervises active runs and missions, enforcing circuit breakers and deduplicated alerts."""

    def __init__(
        self,
        *,
        gateway_base_url: str = "http://127.0.0.1:8642",
        kanban_db_path: Optional[Path | str] = None,
        mission_ledger_path: Optional[Path | str] = None,
        alert_sink: Optional[Callable[[dict[str, Any]], None]] = None,
    ):
        self.gateway_base_url = gateway_base_url.rstrip("/")
        self.kanban_db_path = Path(kanban_db_path) if kanban_db_path else Path(r"C:\Users\brook\AppData\Local\hermes\kanban.db")
        if mission_ledger_path is None:
            from hermes_cli.kanban_mission_ledger import ledger_path
            mission_ledger_path = ledger_path()
        self.mission_ledger_path = Path(mission_ledger_path)
        self.alert_sink = alert_sink or self._default_alert_sink
        self.invalid_run_ids: set[str] = set()
        self._last_alert_fingerprints: dict[str, str] = {}
        self._diagnostics_log: list[dict[str, Any]] = []

    def _default_alert_sink(self, alert: dict[str, Any]) -> None:
        logger.warning("[supervisor_alert] %s", json.dumps(alert))

    def _read_api_key(self, profile: Optional[str] = None) -> str:
        hermes_dir = self.kanban_db_path.parent
        candidates = []
        if profile:
            candidates.append(hermes_dir / "profiles" / profile / ".env")
        candidates.append(hermes_dir / ".env")
        for env_path in candidates:
            if env_path.exists():
                try:
                    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                        if line.startswith("API_SERVER_KEY="):
                            return line.split("=", 1)[1].strip().strip('"')
                except Exception:
                    pass
        return ""

    def poll_run(
        self,
        run_id: str,
        *,
        profile: Optional[str] = None,
        status_url: Optional[str] = None,
        mission_id: Optional[str] = None,
        ledger_run_id: Optional[str] = None,
        lease_token: Optional[str] = None,
    ) -> RunStatusResult:
        """Poll run status with circuit-breaker protection against invalid run IDs."""
        if run_id in self.invalid_run_ids:
            if ledger_run_id and lease_token:
                self._mark_durable_run_not_found(
                    ledger_run_id,
                    reason=f"Circuit breaker active: polling suppressed for invalid run {run_id}",
                    lease_token=lease_token,
                )
            return RunStatusResult(
                run_id=run_id,
                status=STATUS_INFRA_BLOCKED,
                error=f"Circuit breaker active: polling suppressed for invalid run {run_id}",
                is_terminal=True,
                is_invalid_run_id=True,
            )

        if status_url:
            path = status_url if status_url.startswith("/") else f"/{status_url}"
        elif profile and profile != "default":
            path = f"/p/{profile}/v1/runs/{run_id}"
        else:
            path = f"/v1/runs/{run_id}"

        url = f"{self.gateway_base_url}{path}"
        headers = {"Authorization": f"Bearer {self._read_api_key(profile)}"}
        req = urllib.request.Request(url, headers=headers, method="GET")

        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                body = json.loads(resp.read().decode("utf-8") or "{}")
                raw_st = str(body.get("status") or "").lower()
                approval = body.get("approval")
                output = str(body.get("output") or "")
                error = str(body.get("error") or "")

                if raw_st in {"queued"}:
                    st = STATUS_QUEUED
                    terminal = False
                elif raw_st in {"running", "started"}:
                    st = STATUS_RUNNING
                    terminal = False
                elif raw_st == "waiting_for_approval":
                    st = STATUS_WAITING_FOR_APPROVAL
                    terminal = False
                elif raw_st == "completed":
                    st = STATUS_COMPLETED
                    terminal = True
                elif raw_st in {"failed", "cancelled", "interrupted"}:
                    st = STATUS_FAILED
                    terminal = True
                elif raw_st in {"unknown", "lost", "orphaned"}:
                    st = STATUS_LOST_OR_ORPHANED
                    terminal = True
                else:
                    st = STATUS_RUNNING
                    terminal = False

                if ledger_run_id and lease_token:
                    if terminal:
                        self._release_durable_mission(ledger_run_id, lease_token)
                    else:
                        self._heartbeat_durable_mission(ledger_run_id, lease_token)

                return RunStatusResult(
                    run_id=run_id,
                    status=st,
                    raw_status=raw_st,
                    approval=approval,
                    output=output,
                    error=error,
                    is_terminal=terminal,
                )

        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                # Failure 1 & 4: Run not found -> Immediate infrastructure failure
                err_text = ""
                try:
                    err_json = json.loads(exc.read().decode("utf-8") or "{}")
                    err_text = err_json.get("error", {}).get("message", "")
                except Exception:
                    pass

                diag = {
                    "event": "run_not_found",
                    "run_id": run_id,
                    "url": url,
                    "profile": profile,
                    "mission_id": mission_id,
                    "error_text": err_text,
                    "timestamp": time.time(),
                }
                self._diagnostics_log.append(diag)
                self.invalid_run_ids.add(run_id)

                if mission_id:
                    self.transition_mission_infra_blocked(
                        mission_id,
                        reason=f"Run {run_id} returned 404 run_not_found: {err_text}",
                        diagnostics=diag,
                    )
                if ledger_run_id:
                    self._mark_durable_run_not_found(
                        ledger_run_id,
                        reason=f"Run {run_id} returned 404 run_not_found: {err_text}",
                        diagnostics=diag,
                        lease_token=lease_token,
                    )

                return RunStatusResult(
                    run_id=run_id,
                    status=STATUS_INFRA_BLOCKED,
                    error=f"run_not_found (404): {err_text}",
                    diagnostics=diag,
                    is_terminal=True,
                    is_invalid_run_id=True,
                )
            else:
                return RunStatusResult(
                    run_id=run_id,
                    status=STATUS_INFRA_BLOCKED,
                    error=f"HTTP {exc.code} during run status query",
                    is_terminal=False,
                )
        except Exception as exc:
            if ledger_run_id and lease_token:
                self._heartbeat_durable_mission(ledger_run_id, lease_token)
            return RunStatusResult(
                run_id=run_id,
                status=STATUS_INFRA_BLOCKED,
                error=f"Connection/transport error: {exc}",
                is_terminal=False,
            )

    def poll_ledger_run(
        self,
        ledger_run_id: str,
        *,
        lease_owner: str,
        lease_ttl_seconds: int = 60,
        **poll_kwargs: Any,
    ) -> RunStatusResult:
        """Claim a durable mission, poll its gateway run, and keep the lease alive."""
        lease_token = self.claim_mission_lease(
            ledger_run_id, lease_owner, ttl_seconds=lease_ttl_seconds
        )
        if not lease_token:
            return RunStatusResult(
                run_id=ledger_run_id,
                status=STATUS_INFRA_BLOCKED,
                error="durable mission lease unavailable",
                is_terminal=False,
            )
        gateway_run_id = poll_kwargs.pop("run_id", ledger_run_id)
        return self.poll_run(
            gateway_run_id,
            **poll_kwargs,
            ledger_run_id=ledger_run_id,
            lease_token=lease_token,
        )

    def claim_mission_lease(
        self, run_id: str, owner: str, *, ttl_seconds: int = 60
    ) -> Optional[str]:
        """Claim a mission lease when the canonical ledger already contains the run."""
        if not self.mission_ledger_path.exists():
            return None
        try:
            from hermes_cli.mission_ledger import acquire_lease
            return acquire_lease(
                run_id, owner, ttl_seconds=ttl_seconds, path=self.mission_ledger_path
            )
        except Exception as exc:
            logger.warning("mission lease claim failed for %s: %s", run_id, exc)
            return None

    def reclaim_expired_mission_leases(
        self, *, owner: str = "mission-supervisor:recovery", ttl_seconds: int = 60
    ) -> list[dict[str, str]]:
        """Reclaim expired non-terminal leases without touching active workers."""
        if not self.mission_ledger_path.exists():
            return []
        try:
            now = int(time.time())
            with sqlite3.connect(self.mission_ledger_path, timeout=2.0) as conn:
                run_ids = [row[0] for row in conn.execute(
                    """SELECT run_id FROM missions
                       WHERE lease_expires_at IS NOT NULL AND lease_expires_at <= ?
                         AND state NOT IN ('DELIVERED', 'DEAD_LETTER')""",
                    (now,),
                ).fetchall()]
            recovered = []
            for run_id in run_ids:
                token = self.claim_mission_lease(run_id, owner, ttl_seconds=ttl_seconds)
                if token:
                    recovered.append({"run_id": str(run_id), "lease_token": token})
            return recovered
        except Exception as exc:
            logger.warning("expired mission lease recovery failed: %s", exc)
            return []

    def _heartbeat_durable_mission(self, run_id: str, lease_token: str) -> None:
        try:
            from hermes_cli.mission_ledger import heartbeat
            heartbeat(run_id, lease_token, path=self.mission_ledger_path)
        except Exception as exc:
            logger.warning("mission heartbeat failed for %s: %s", run_id, exc)

    def _release_durable_mission(self, run_id: str, lease_token: Optional[str]) -> None:
        if not lease_token:
            return
        try:
            from hermes_cli.mission_ledger import release_lease
            release_lease(run_id, lease_token, path=self.mission_ledger_path)
        except Exception as exc:
            logger.warning("mission lease release failed for %s: %s", run_id, exc)

    def _mark_durable_run_not_found(
        self,
        run_id: str,
        *,
        reason: str,
        diagnostics: Optional[dict[str, Any]] = None,
        lease_token: Optional[str] = None,
    ) -> None:
        try:
            from hermes_cli.mission_ledger import transition
            transition(
                run_id,
                "FAILED_RETRYABLE",
                detail=reason,
                error_code="run_not_found",
                actor="mission-supervisor",
                lease_token=lease_token,
                path=self.mission_ledger_path,
            )
        except Exception as exc:
            logger.warning("durable run_not_found update failed for %s: %s", run_id, exc)
        finally:
            self._release_durable_mission(run_id, lease_token)

    def transition_mission_infra_blocked(
        self,
        mission_id: str,
        reason: str,
        *,
        diagnostics: Optional[dict[str, Any]] = None,
    ) -> bool:
        """Transitions mission to INFRA_BLOCKED in kanban.db and sends one deduplicated alert."""
        updated = False
        if self.kanban_db_path.exists():
            try:
                with sqlite3.connect(self.kanban_db_path, timeout=5.0) as conn:
                    conn.execute(
                        """
                        UPDATE mission_meta
                        SET workflow_state = 'INFRA_BLOCKED',
                            blocking_reason = ?,
                            updated_at = ?
                        WHERE mission_id = ?
                        """,
                        (reason, str(int(time.time())), mission_id),
                    )
                    conn.commit()
                    updated = True
            except Exception as exc:
                logger.error("Failed to update mission %s in kanban.db: %s", mission_id, exc)

        alert_payload = {
            "mission_id": mission_id,
            "status": "INFRA_BLOCKED",
            "reason": reason,
            "diagnostics": diagnostics or {},
            "timestamp": time.time(),
        }
        self._send_deduplicated_alert(mission_id, alert_payload)
        return updated

    def _send_deduplicated_alert(self, key: str, payload: dict[str, Any]) -> None:
        """Sends an alert if and only if its material content differs from the last sent alert."""
        content_for_hash = json.dumps(
            {"status": payload.get("status"), "reason": payload.get("reason")},
            sort_keys=True,
        )
        if self._last_alert_fingerprints.get(key) == content_for_hash:
            return  # Suppress duplicate alert

        self._last_alert_fingerprints[key] = content_for_hash
        try:
            self.alert_sink(payload)
        except Exception as exc:
            logger.error("Failed to emit alert for %s: %s", key, exc)

    def report_checkpoint_failure(self, mission_id: str, error: str) -> None:
        """Immediately blocks mission on checkpoint failure and stops repeated ops."""
        diag = {
            "event": "checkpoint_write_failed",
            "mission_id": mission_id,
            "error": error,
            "timestamp": time.time(),
        }
        self._diagnostics_log.append(diag)
        self.transition_mission_infra_blocked(
            mission_id,
            reason=f"Durable checkpoint write failed: {error}",
            diagnostics=diag,
        )
