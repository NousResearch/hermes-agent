"""Transfer this Hermes into a Hermes Cloud agent without Desktop: ``hermes cloud transfer``.

The same steps Settings ▸ Backup & Transfer runs (``apps/desktop/src/lib/agent-transfer.ts``), with
this machine as the source: ``hermes backup`` of the whole Hermes home, its bytes posted to the
cloud agent's ``/api/ops/transfer/chunk`` 8 MB at a time, then ``/api/ops/transfer/restore``, which
runs ``hermes import --keep-host --messaging-off --routines-paused`` there and reports the undo
point the cloud agent took of itself first. Every request to the cloud agent carries a machine pass
from :func:`hermes_cli.cloud_agents.agents.mint_agent_token` (this install's Nous sign-in, Cloud scope
``cloud_agents:manage``); a pass the agent answers 401 to is re-minted once.

A new cloud agent comes from :func:`create_and_wait`: the portal's eligibility check, one create
under one ``Idempotency-Key`` (retried with that key, so a lost answer never makes two), then the
agent read every few seconds until its dashboard is up.

Callers run everything under :func:`hermes_cli.cloud_agents.accounts.default_scope`.
"""

from __future__ import annotations

import base64
import contextlib
import contextvars
import dataclasses
import io
import secrets
import time
import uuid
from argparse import Namespace
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

from hermes_cli.cloud_agents import accounts, agents, machines, portal, sync
from hermes_cli.cloud_agents.portal import CloudAgentsError
from hermes_cli.cloud_agents.self_id import own_identity

CHUNK_BYTES = 8 * 1024 * 1024
_RETRIES = 5
_RESYNCS = 5
_POLL_S = 1.0
#: A restoring cloud agent pauses its gateway; this many status reads in a row may fail meanwhile.
_POLL_FAILURES = 10
_REQUEST_TIMEOUT_S = 300.0
_READY_POLL_S = 5.0
#: The portal's own advice for following a create (docs/agents-provisioning).
_READY_TIMEOUT_S = 600.0
_REACHABLE_TIMEOUT_S = 300.0
_STARTING_STATUSES = frozenset({"PROVISIONING", "STARTING"})
#: Create refusals the portal says to retry with the same key.
_CREATE_RETRY_CODES = frozenset({"create_in_progress", "rate_limited", "capacity_unavailable",
                                 "temporarily_unavailable", "portal_error", "portal_unreachable"})
_CREATE_ATTEMPTS = 6

Progress = Callable[[str], None]


class TransferError(RuntimeError):
    """A step failed before the cloud agent changed anything."""


class TransferRestoreError(TransferError):
    """The restore failed after it was requested. With *undo_archive* set the cloud agent had
    already taken its undo point, so it may be half-restored: :func:`undo` puts it back."""

    def __init__(self, message: str, undo_archive: Optional[str]):
        super().__init__(message)
        self.undo_archive = undo_archive


@dataclass(frozen=True)
class TransferResult:
    undo_archive: str
    messaging_off: tuple[str, ...]
    routines_paused: int
    gateway_down: bool


class _HttpError(TransferError):
    def __init__(self, status: int, detail: Any):
        self.status, self.detail = status, detail
        super().__init__(_detail_text(detail) or f"The cloud agent answered {status}.")


def _detail_text(detail: Any) -> str:
    if isinstance(detail, dict):
        return str(detail.get("message") or detail.get("detail") or "")
    return str(detail or "")


def _final(exc: Exception) -> bool:
    """A 4xx other than timeout/rate limit answers the same on every attempt."""
    return isinstance(exc, _HttpError) and 400 <= exc.status < 500 and exc.status not in (408, 429)


class AgentDashboard:
    """One cloud agent's dashboard API, called with a machine pass."""

    def __init__(self, agent_id: str, url: str):
        self.agent_id, self.url = agent_id, url.rstrip("/")
        self._token = ""

    def _pass(self, rejected: str = "") -> str:
        self._token = agents.mint_agent_token(self.agent_id, rejected=rejected)["access_token"]
        return self._token

    def _send(self, method: str, path: str, token: str, **kwargs: Any) -> httpx.Response:
        try:
            with httpx.Client(timeout=kwargs.pop("timeout", _REQUEST_TIMEOUT_S)) as client:
                return client.request(method, f"{self.url}{path}", headers={"Authorization": f"Bearer {token}"},
                                      **kwargs)
        except httpx.HTTPError as exc:
            raise TransferError(f"Could not reach the cloud agent: {exc}") from None

    def call(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        response = self._send(method, path, self._token or self._pass(), **kwargs)
        if response.status_code == 401:  # an expired or refused pass: mint another once
            response = self._send(method, path, self._pass(rejected=self._token), **kwargs)
        body = portal.json_body(response)
        if response.status_code >= 400:
            raise _HttpError(response.status_code, body.get("detail", body))
        return body


def _retry(work: Callable[[], dict[str, Any]], sleep: Callable[[float], None]) -> dict[str, Any]:
    last: Exception = TransferError("No attempt was made.")
    for attempt in range(_RETRIES):
        try:
            return work()
        except TransferError as exc:
            if _final(exc):
                raise
            last = exc
            sleep(min(8.0, 0.5 * 2 ** attempt))
    raise last


# --- the cloud agent: find it, start it, create it ------------------------------------------------

def dashboard_for(agent: dict[str, Any]) -> AgentDashboard:
    """The agent's dashboard, refused for an agent with no dialable address or for this machine."""
    if own_identity().matches(agent):
        raise TransferError(f"{agent['name']} is this Hermes itself.")
    url = sync.url_key(agent.get("dashboardUrl"))
    if not url or not sync.connectable(agent):
        raise TransferError(f"{agent['name']} has no dashboard address yet.")
    return AgentDashboard(agent["id"], url)


def wait_ready(agent_id: str, progress: Progress, *, sleep: Callable[[float], None] = time.sleep,
               timeout_s: float = _READY_TIMEOUT_S) -> dict[str, Any]:
    """Read the agent until its dashboard address exists and it is no longer provisioning or
    starting; ERROR stops with its ``lastError``."""
    _, session = accounts.session_for(None)
    deadline = time.monotonic() + timeout_s
    last_status = ""
    while True:
        agent = portal.get_agent(session, agent_id)
        status = agent["status"]
        if status == "ERROR":
            raise TransferError(f"{agent['name']} failed to start: {agent.get('lastError') or 'no reason given'}")
        if agent.get("dashboardUrl") and status not in _STARTING_STATUSES:
            return agent
        if status != last_status:
            progress(f"{agent['name']} is {status.lower()} ...")
            last_status = status
        if time.monotonic() > deadline:
            raise TransferError(f"{agent['name']} is still {status.lower()} after {int(timeout_s // 60)} minutes. "
                                "It stays in your Hermes Cloud agents; run the transfer again once it is running.")
        sleep(_READY_POLL_S)


def wake(agent: dict[str, Any], progress: Progress, *, sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """*agent* running: a stopped or sleeping one is started and waited for."""
    if agent.get("status") == "RUNNING" and agent.get("isSleeping") is not True:
        return agent
    progress(f"Starting {agent['name']} ...")
    agents.start_agent(agent["id"])
    return wait_ready(agent["id"], progress, sleep=sleep)


def create_and_wait(name: str, progress: Progress, *, sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Create a cloud agent named *name* and wait until its dashboard is up."""
    account, session = accounts.session_for(None)
    key = str(uuid.uuid4())
    for attempt in range(_CREATE_ATTEMPTS):
        try:
            created = portal.create_agent(session, name, key)
            break
        except CloudAgentsError as exc:
            if exc.code not in _CREATE_RETRY_CODES or attempt == _CREATE_ATTEMPTS - 1:
                raise
            sleep(float(exc.extra.get("retryAfterSeconds") or 5 * (attempt + 1)))
    progress(f"Created {created['name']} ({created['id']}).")
    agent = wait_ready(created["id"], progress, sleep=sleep)
    machines.relist(account, session, own_identity())  # saved for Desktop, and its pass can be minted
    return agent


def wait_reachable(dashboard: AgentDashboard, progress: Progress, *, sleep: Callable[[float], None] = time.sleep,
                   timeout_s: float = _REACHABLE_TIMEOUT_S) -> dict[str, Any]:
    """The agent's ``/api/status`` once its dashboard answers (a new or waking agent takes a while)."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return dashboard.call("GET", "/api/status", timeout=30.0)
        except TransferError as exc:
            if _final(exc) or time.monotonic() > deadline:
                raise
            progress("Waiting for the cloud agent's dashboard to answer ...")
            sleep(_READY_POLL_S)


def check_receivable(status: dict[str, Any], name: str) -> None:
    if not status.get("import_keep_host"):
        raise TransferError(f"{name} needs a Hermes update before it can receive a transfer.")
    # Its restore writes config.yaml; a cloud agent on remote configuration has none and refuses it.
    if status.get("config_file_tooling") is False:
        raise TransferError(f"{name} keeps its settings in remote configuration, so it cannot receive a transfer.")


# --- backup, copy, restore -------------------------------------------------------------------------

def back_up(progress: Progress) -> tuple[Path, int]:
    """A full ``hermes backup --routines-paused`` of this Hermes home into its ``backups/`` folder,
    and how many scheduled jobs it carries paused. Pausing them in the archive, not only in the
    receiver's restore, keeps a cloud agent older than ``--routines-paused`` from running them."""
    from hermes_cli.backup import run_backup
    from hermes_cli.backup_keep_host import ROUTINES_PAUSED_LINE
    from hermes_constants import get_default_hermes_root

    out = get_default_hermes_root() / "backups" / f"hermes-transfer-{datetime.now():%Y-%m-%d-%H%M%S}.zip"
    progress("Backing up this Hermes ...")
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            complete = run_backup(Namespace(output=str(out), quick=False, label=None, keep=0, routines_paused=True))
    except SystemExit:
        complete = False
    lines = [line for line in printed.getvalue().splitlines() if line.strip()]
    if not complete:
        out.unlink(missing_ok=True)
        raise TransferError("The backup did not complete, so nothing was sent.\n" + "\n".join(lines)[-600:])
    paused = next((line[len(ROUTINES_PAUSED_LINE):] for line in lines if line.startswith(ROUTINES_PAUSED_LINE)), "0")
    return out, int(paused) if paused.isdigit() else 0


def _offset_gap(exc: TransferError) -> Optional[int]:
    """For a 409 ``offset_gap``: what the cloud agent holds (-1 unknown); None for any other error."""
    detail = getattr(exc, "detail", None)
    if getattr(exc, "status", 0) != 409 or not isinstance(detail, dict) or detail.get("code") != "offset_gap":
        return None
    received = detail.get("received")
    return received if isinstance(received, int) else -1


def copy_archive(dashboard: AgentDashboard, archive: Path, on_fraction: Callable[[float], None], *,
                 sleep: Callable[[float], None] = time.sleep) -> tuple[int, str]:
    """Post *archive* to a new transfer upload, one chunk at a time; ``(size, upload_id)``."""
    size = archive.stat().st_size
    upload_id, offset, resyncs = "", 0, 0
    with archive.open("rb") as handle:
        while offset < size:
            handle.seek(offset)
            data = base64.b64encode(handle.read(CHUNK_BYTES)).decode("ascii")
            at, sent_id = offset, upload_id
            try:
                sent = _retry(lambda: dashboard.call(
                    "POST", "/api/ops/transfer/chunk", params={"profile": "default"},
                    json={"data": data, "offset": at, "upload_id": sent_id}), sleep)
            except TransferError as exc:
                received = _offset_gap(exc)
                if received is None or resyncs >= _RESYNCS:
                    raise
                resyncs += 1
                resume = 0 <= received <= at and bool(upload_id)  # else start a fresh upload
                offset, upload_id = (received, upload_id) if resume else (0, "")
                continue
            upload_id = str(sent["upload_id"])
            offset = min(size, at + CHUNK_BYTES)
            on_fraction(offset / size if size else 1.0)
    if not upload_id:
        raise TransferError("The backup is empty, so there is nothing to transfer.")
    return size, upload_id


_RERUN_ONLY = "Run the same import again; it may restore them."  # the import's closing line when nothing else failed


def failure_text(lines: list[str]) -> str:
    """What went wrong, from an action's log: the import's own list of files it could not restore
    (up to the blank line that ends it) when it printed one, else the last lines; plus that running
    the same action again may finish an import whose only missing files may come with its second run,
    which the import says in its closing line (the log's last non-empty line) and nowhere else."""
    start = next((i for i, line in enumerate(lines) if line.strip().startswith("Warnings (")
                  and "skipped):" in line), -1)
    end = next((i for i in range(start + 1, len(lines)) if not lines[i].strip()), len(lines))
    text = ([lines[start].strip(), *[line.strip() for line in lines[start + 1:end] if line[:1].isspace()][:5]]
            if start >= 0 else lines[-3:])
    last = next((line.strip() for line in reversed(lines) if line.strip()), "")
    if last == _RERUN_ONLY:
        # Neutral: an undo (``undo()``) reads its log through here too, and the transfer is what it reverses.
        text.append("Run it again: this run installed memory provider plugins, and the next run may restore "
                    "these files.")
    return "\n".join(text)


def wait_for_action(dashboard: AgentDashboard, name: str, progress: Progress, *,
                    on_undo: Callable[[str], None] = lambda _archive: None,
                    sleep: Callable[[float], None] = time.sleep, action_id: Optional[str] = None) -> dict[str, Any]:
    """Poll ``/api/actions/<name>/status`` until it stops; a non-zero exit raises its last lines. With
    *action_id* it asks about that one import, which the agent may report interrupted."""
    params: dict[str, Any] = {"lines": 40, **({"action_id": action_id, "profile": "default"} if action_id else {})}
    failures, undo_seen, last_line = 0, False, ""
    while True:
        sleep(_POLL_S)
        try:
            status = dashboard.call("GET", f"/api/actions/{name}/status", params=params, timeout=30.0)
            failures = 0
        except TransferError as exc:
            failures += 1
            if _final(exc) or failures > _POLL_FAILURES:
                raise
            continue
        if status.get("undo_archive") and not undo_seen:
            undo_seen = True
            on_undo(str(status["undo_archive"]))
        lines = [str(line) for line in status.get("lines") or []]
        if lines and lines[-1] != last_line:
            last_line = lines[-1]
            progress(last_line)
        if status.get("interrupted"):
            raise TransferError(f"The {name} stopped before it finished.")
        if not status.get("running"):
            if status.get("exit_code") != 0:
                raise TransferError(failure_text(lines) or f"{name} failed.")
            return status


def _start_import(dashboard: AgentDashboard, path: str, body: dict[str, Any], operations: bool,
                  sleep: Callable[[float], None]) -> dict[str, Any]:
    """POST an import. An agent with per-import authority (``import_operations`` on its status)
    takes a request key, so a reply lost on the way back is retried and answers with the import it
    already started; an older one would start a second import, so it gets one attempt."""
    if not operations:
        return dashboard.call("POST", path, params={"profile": "default"}, json=body)
    keyed = {**body, "request_key": secrets.token_hex(16)}
    return _retry(lambda: dashboard.call("POST", path, params={"profile": "default"}, json=keyed), sleep)


def restore(dashboard: AgentDashboard, size: int, upload_id: str, progress: Progress, *,
            sleep: Callable[[float], None] = time.sleep, operations: bool = False) -> TransferResult:
    started = _start_import(dashboard, "/api/ops/transfer/restore", {"size": size, "upload_id": upload_id},
                            operations, sleep)
    undo: list[str] = []
    try:
        finished = wait_for_action(dashboard, started.get("name") or "import", progress,
                                   on_undo=undo.append, sleep=sleep, action_id=started.get("action_id"))
    except TransferError as exc:
        raise TransferRestoreError(str(exc), undo[0] if undo else None) from None
    if not undo:
        raise TransferRestoreError("The cloud agent did not report its undo point.", None)
    return TransferResult(undo_archive=undo[0], messaging_off=tuple(finished.get("messaging_off") or ()),
                          routines_paused=int(finished.get("routines_paused") or 0),
                          gateway_down=bool(finished.get("gateway_down")))


def transfer(dashboard: AgentDashboard, name: str, progress: Progress,
             on_fraction: Callable[[float], None], *, source: contextvars.Context,
             sleep: Callable[[float], None] = time.sleep) -> TransferResult:
    """Back up this Hermes, copy it to the cloud agent and restore it there. The backup runs in
    *source*, the caller's context from before :func:`accounts.default_scope`: that scope is the
    Nous sign-in's home, not necessarily the Hermes home this command was run for."""
    status = wait_reachable(dashboard, progress, sleep=sleep)
    check_receivable(status, name)
    archive, paused = source.run(back_up, progress)
    try:
        progress(f"Copying {archive.stat().st_size / 1e6:.1f} MB to {name} ...")
        size, upload_id = copy_archive(dashboard, archive, on_fraction, sleep=sleep)
    finally:
        archive.unlink(missing_ok=True)  # it holds every key and login; the cloud agent has it now
    progress(f"Restoring on {name} ...")
    result = restore(dashboard, size, upload_id, progress, sleep=sleep,
                     operations=bool(status.get("import_operations")))
    # The jobs arrive paused from the archive, so the receiver's own pass finds none to pause.
    return dataclasses.replace(result, routines_paused=max(result.routines_paused, paused))


def undo(dashboard: AgentDashboard, undo_archive: str, progress: Progress, *,
         sleep: Callable[[float], None] = time.sleep) -> None:
    """Put the cloud agent back the way it was, from the backup it took before the restore. The agent
    refuses (409) while another import runs or once a later restore replaced what this undoes."""
    operations = bool(dashboard.call("GET", "/api/status", timeout=30.0).get("import_operations"))
    started = _start_import(dashboard, "/api/ops/import",
                            {"archive": undo_archive, "force": True, "keep_host": True}, operations, sleep)
    wait_for_action(dashboard, started.get("name") or "import", progress, sleep=sleep,
                    action_id=started.get("action_id"))
