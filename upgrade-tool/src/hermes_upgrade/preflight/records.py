"""Interpret persisted claims without invoking their (often destructive) upstream readers.

v2026.8.3:hermes_cli/update_lock.py:170-198 ages v1 markers at 20 minutes;
v0.21.6:hermes_cli/update_lock.py:5-19 adds birth and delegates. Heartbeat freshness:
v2026.8.3:hermes_cli/cron.py:265-269 and v1.0.2:hermes_cli/cron.py:444-446.
"""

import json
import math
import os
import re
import sqlite3
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

from hermes_upgrade.engine.home import Installation
from hermes_upgrade.preflight import process


def _number(value: object) -> float:
    if type(value) not in {float, int, str}:
        raise ValueError("invalid numeric field")
    n = float(str(value))
    if not math.isfinite(n) or n < 0:
        raise ValueError("invalid timestamp")
    return n


def _owner(
    pid: int,
    *,
    ticks: object = None,
    ct: object = None,
    before: float | None = None,
    tolerance: float = 0.001,
    ns: object = None,
    boot_seconds: object = None,
    boot_epoch: object = None,
    boot_id: object = None,
    check_preboot: bool = False,
) -> bool:
    recorded_ticks = _number(ticks) if ticks is not None else None
    recorded_epoch = _number(ct) if ct is not None else None
    recorded_boot = _number(boot_seconds) if boot_seconds is not None else None
    current = process.inspect(pid, namespace=ns, boot_epoch=boot_epoch, boot_id=boot_id)
    if current is None:
        return False
    if (check_preboot and current.boot_seconds is not None and recorded_epoch is not None
            and recorded_epoch < current.epoch - current.boot_seconds - 120):
        return False  # Independent role-lock probe still refuses a live holder after a clock step.
    if recorded_boot is not None:
        if current.boot_seconds is None:
            raise ValueError("boot-relative start time unavailable")
        return current.boot_seconds == recorded_boot
    if recorded_ticks is not None:
        return current.fingerprint == recorded_ticks
    if recorded_epoch is not None:
        return abs(current.epoch - recorded_epoch) <= tolerance
    if before is not None and current.epoch > before + 2:
        return False
    raise ValueError(f"PID {pid} exists but the record lacks its birth time")


def _host(record: dict[str, Any], installation: Installation) -> bool:
    home = record.get("home")
    if record.get("protocolVersion") != 1 or record.get("role") not in {"gateway", "serve", "desktop-serve"}:
        raise ValueError("unsupported host record protocol or role")
    if not home or not Path(home).is_absolute():
        raise ValueError("host record does not identify a launch home")
    homes = {h.path for h in installation.homes}
    if Path(home).resolve() not in homes and not any(
        Path(p).is_absolute() and Path(p).resolve() in homes for p in record.get("profiles", [])
    ):
        return False
    epoch = record.get("bootEpoch")
    return _owner(
        record["pid"],
        ticks=record.get("startTime"),
        ct=record.get("createTime"),
        tolerance=2,
        boot_epoch=epoch,
        check_preboot=not epoch and record["role"] == "gateway",
    )


def _update(path: Path, text: str) -> bool:
    if not text:
        return time.time() - path.stat().st_mtime < 5
    lines = [line.strip() for line in text.splitlines()]
    pid, started = int(lines[0]), _number(lines[1])
    ct = None
    for line in lines[2:]:
        if line.startswith("ct:"):
            ct = _number(line[3:])
        elif match := re.fullmatch(r"delegate:(\d+) ct:([\d.]+)", line):
            if _owner(int(match[1]), ct=match[2], tolerance=2):
                return True
        elif not re.fullmatch(r"run:[\w.-]+", line):
            raise ValueError("unknown update marker field")
    if ct is None and time.time() - started > 1200:
        return False
    return _owner(pid, ct=ct, before=started, tolerance=2)


def _executions(path: Path) -> bool:
    for suffix in ("-wal", "-journal"):
        sidecar = Path(str(path.resolve(strict=True)) + suffix)
        try:
            size = sidecar.stat().st_size
        except FileNotFoundError:
            continue
        if size:
            raise ValueError("execution ledger has uncheckpointed data")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        conn.execute("PRAGMA trusted_schema=OFF")
        if path.name == "state.db":
            schema = conn.execute("SELECT type FROM sqlite_master WHERE name='gateway_heartbeats'").fetchone()
            if schema is None:
                return False
            if schema != ("table",):
                raise ValueError("invalid gateway heartbeat table")
            for pid, started, host in conn.execute("SELECT pid,started_at,host FROM gateway_heartbeats"):
                if host != (os.uname().nodename if hasattr(os, "uname") else "host"):
                    raise ValueError("heartbeat names an unverified host")
                if _owner(pid, before=_number(started)):
                    return True
            return False
        if conn.execute("SELECT type FROM sqlite_master WHERE name='executions'").fetchone() != ("table",):
            raise ValueError("missing executions table")
        rows = conn.execute(
            "SELECT pid,process_started_at FROM executions WHERE status IN ('claimed','running')"
        )
        return any(_owner(pid, ticks=ticks) for pid, ticks in rows)


def _entry(name: str, row: dict[str, Any]) -> bool:
    if name == "spawn-ledger.json":
        boot = row.get("boot_id")
        return _owner(
            row["pid"],
            boot_id=boot,
            ct=row.get("create_time"),
            tolerance=2,
            boot_seconds=row.get("boot_start") if boot else None,
        )
    if name == "processes.json":
        if row.get("pid_scope", "host") != "host":
            raise ValueError("child process is not in the local PID scope")
        return _owner(row["pid"], ticks=row.get("host_start_time"))
    return _owner(row["pid"], ct=row.get("process_start_time"))


def active(path: Path, installation: Installation) -> bool:
    """Return whether the record identifies activity, raising rather than guessing on unknown input."""
    name = path.name
    if name == "gateway.sock.path":
        target = Path(path.read_text(encoding="utf-8").strip())
        if not target.is_absolute():
            raise ValueError("invalid control socket pointer")
        try:
            target.lstat()
        except FileNotFoundError:
            return False
        raise ValueError(f"control endpoint {target} may still be serving")
    if name in {"executions.db", "state.db"}:
        return _executions(path)
    if name == "dashboard_clients.heartbeat":
        from ruamel.yaml import YAMLError

        from hermes_upgrade.lib import yamlio

        config = path.parents[1] / "config.yaml"
        minutes = 2.0
        try:
            cfg = yamlio.load(config.read_text(encoding="utf-8-sig"))
            minutes = _number(yamlio.get(cfg, ("scale_to_zero", "idle_timeout_minutes"), 2)) or 2
        except FileNotFoundError:
            pass
        except YAMLError as exc:
            raise ValueError(f"cannot determine heartbeat timeout from {config}") from exc
        return time.time() - path.stat().st_mtime < minutes * 60
    text = path.read_text(encoding="utf-8-sig")
    if name == ".hermes-update-in-progress":
        return _update(path, text)
    if name in {"ticker_heartbeat", "ticker_last_success"}:
        fields = text.split()
        if len(fields) not in {1, 2}:
            raise ValueError("invalid ticker timestamp")
        stamp = _number(fields[0])
        if time.time() - stamp > 200:
            return False
        return len(fields) == 1 or _owner(int(fields[1]), before=stamp)
    record = json.loads(text)
    if name == "gateway.pid" and type(record) in {int, str}:
        return _owner(int(record))
    if name in {"spawn-ledger.json", "active_sessions.json", "processes.json"}:
        rows = record["entries"] if isinstance(record, dict) else record
        if not isinstance(rows, list):
            raise ValueError("invalid registry")
        return any(_entry(name, row) for row in rows)
    if not isinstance(record, dict):
        raise ValueError("invalid record")
    if name == "gateway.lifecycle.json":
        if record["phase"] == "exited":
            return False
        if record["phase"] != "running":
            raise ValueError("unknown lifecycle phase")
        return _owner(
            record["pid"],
            ct=record.get("create_time"),
            before=_number(record["start_time"]),
            ns=record.get("pidns"),
            tolerance=2,
        )
    if name == "gateway.heartbeat":
        stamp = datetime.fromisoformat(record["updated_at"])
        if stamp.tzinfo is None:
            raise ValueError("heartbeat timestamp has no timezone")
        # Gateway initialization time, not necessarily the kernel process birth.
        return _owner(record["pid"], before=_number(record.get("start_time") or stamp.timestamp()))
    if name.startswith("host-"):
        return _host(record, installation)
    if name.endswith(".lock") and not name.endswith(".json.lock"):
        owner_home = record.get("hermes_home")
        if owner_home and Path(owner_home).resolve() not in {h.path for h in installation.homes}:
            return False
    if name == "backend.lock.json":
        raise ValueError("SSH backend record cannot establish local PID identity")
    if name == "dashboard-compute-host.json":
        return _owner(record["host_pid"], before=_number(record["started_at"]))
    if name.endswith(".json.lock"):
        started = _number(record["startedAt"])
        return time.time() - started <= 600 and _owner(record["pid"], before=started)
    if name == "gateway_state.json" and "pid" not in record and "desired_state" in record:
        return False  # Container run intent, not an observed process.
    return _owner(record["pid"], ticks=record.get("start_time"), ns=record.get("pidns"))
