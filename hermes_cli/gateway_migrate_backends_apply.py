"""``hermes gateway migrate --backends --apply / --restore / --status``: move this home from the old
``hermes dashboard`` / ``hermes serve`` backend to the gateway's Webapp on the same address.

Shape copied from ``hermes gateway migrate --multiplex`` (``gateway_migrate.py``): plan + preflight that
change nothing, a manifest written before the first change, apply, verify, and a compensator that puts
everything back. The manifest (``backend_migration.json`` in the home) is the single record of the
host's prior state and of where a run got to (``step``); ``--status`` reads it, ``--restore`` undoes a
finished migration from it, and a manifest left in a non-final state by a killed run is rolled back by
the next invocation before anything else happens (never continued forward).

Exit codes: 0 migrated / restored / nothing to do; 2 invalid invocation; 3 blocked by preflight (nothing
changed); 4 failed, rolled back and the old backend verified working; 5 failed and rollback incomplete
(manual steps printed); 6 this kind of backend cannot be migrated automatically (nothing changed);
7 (``--detach`` only) the background run was started but did not confirm it got the run lock; 8 (``--expect``)
the backend found now is not the one the plan was confirmed for, or an earlier run is unfinished
(nothing changed).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import shlex
import stat
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

from hermes_cli.config import atomic_config_replace
from hermes_cli.gateway_migrate import set_multiplex_flag
from hermes_cli.gateway_migrate_backends_plan import (
    _LEGACY_ENV_DROPIN, _SECRET_KEY, APPLY_STEPS, EXIT_BLOCKED, EXIT_OK, EXIT_UNSUPPORTED, EXIT_USAGE, BackendPlan,
    _forceable, backend_mode, build_plan, format_address, format_plan, is_system_launchd, manual_steps, parse_address,
    idle_gateway, provider_names, running_on,
)
from hermes_cli.gateway_migrate_backends_detach import (
    clear_refusal, detach, read_refusal, record_refusal, refusal_status,
)
from hermes_cli.gateway_migrate_backends_timeouts import (
    RESTART_HANDOFF_SECONDS, ROLLBACK_VERIFY_SECONDS, VERIFY_SECONDS,
)

logger = logging.getLogger(__name__)

EXIT_ROLLED_BACK, EXIT_ROLLBACK_INCOMPLETE = 4, 5
#: Unit-file states in which systemd starts the old unit at boot: the rollback enables it again.
_ENABLED = frozenset({"enabled", "enabled-runtime", "linked", "linked-runtime", "alias", "indirect"})


def rec_enabled(rec: dict) -> bool:
    if rec.get("supervisor") == "scheduled-task":
        return rec.get("unit_file_state") != "disabled"
    return rec.get("supervisor") != "systemd" or (rec.get("unit_file_state") or "") in _ENABLED


#: Old backends a rollback starts again from their recorded command line and environment: a hand-started
#: process, and a Windows Startup-folder entry (Explorer runs it only at sign-in).
_RESPAWNED = frozenset({"manual", "startup-folder"})
#: Old backends stopped by their recorded process identity (pid and start time), not through a unit.
_BY_PID = _RESPAWNED | {"scheduled-task"}


def env_writes(plan: BackendPlan) -> dict[str, str]:
    """The ``.env`` keys the apply writes: sign-in settings only the old launcher had, plus a new signing
    key when none exists anywhere (values never leave memory except into ``.env``)."""
    import secrets
    writes = dict(plan.carry)
    if plan.generate_secret:
        writes[_SECRET_KEY] = secrets.token_urlsafe(32)
    return writes

MANIFEST_NAME = "backend_migration.json"
BACKUP_DIR = "backend_migration"
FINAL_STATES = frozenset({"done", "rolled_back", "restored"})
RESTORE_STEPS = ("stop_gateway", "restore_files", "restore_gateway_service", "start_old_backend",
                 "verify_old_backend")


class StepFailed(RuntimeError):
    pass


# --------------------------------------------------------------------------- manifest


def manifest_path(home: Path) -> Path:
    return Path(home) / MANIFEST_NAME


def read_manifest(home: Path) -> Optional[dict]:
    try:
        data = json.loads(manifest_path(home).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


_MANIFEST_KEYS = ("state", "steps", "old_backend", "gateway", "backups", "dial")


def unreadable_manifest(home: Path) -> Optional[str]:
    """Why ``backend_migration.json`` exists but cannot be trusted (unreadable, not JSON, a record
    without the fields a rollback needs), else None. Such a home is never treated as un-migrated: a
    new run would overwrite the backups the earlier one may still need."""
    path = manifest_path(home)
    if not path.exists():
        return None
    data = read_manifest(home)
    if data is None:
        return f"{path} exists but cannot be read as a migration record"
    if data.get("state") not in ("running", "failed", *FINAL_STATES):
        return f"{path} has an unrecognized migration state"
    missing = [k for k in _MANIFEST_KEYS if k not in data]
    return f"{path} is missing {', '.join(missing)}" if missing else None


def _refuse_unreadable(home: Path, problem: str, as_json: bool) -> int:
    folder = Path(home) / BACKUP_DIR
    message = (f"{problem}. A backend migration may have stopped half-way and this command cannot tell "
               f"how far it got, so it changes nothing. Check the gateway and the old backend by hand; the "
               f"backups of config.yaml and .env are in {folder}. Once this home is as you want it, move "
               f"{manifest_path(home)} aside and run the command again.")
    if as_json:
        print(json.dumps({"applied": False, "error": "manifest_unreadable", "message": message}))
    else:
        print(f"✗ {message}")
    return EXIT_BLOCKED


def write_manifest(home: Path, data: dict) -> None:
    from utils import atomic_json_write
    # File and directory entry are both on disk before the next step changes anything.
    atomic_json_write(manifest_path(home), data, mode=0o600, fsync_dir=True)


class Run:
    """One run's manifest, persisted on every step transition (what ``--status`` reads)."""

    def __init__(self, host, data: dict):
        self.host, self.data = host, data
        #: config.yaml's bytes as this run wrote them (in memory only), for :func:`note_gateway_config_write`.
        self.config_as_written: Optional[bytes] = None

    def save(self) -> None:
        write_manifest(self.host.home, self.data)

    def step(self, name: str, state: str = "running", message: Optional[str] = None) -> None:
        for s in self.data["steps"]:
            if s["name"] == name:
                s["state"] = state
        if state == "running":
            self.data["step"] = name
            if self.data.get("kind") == "apply" and name not in self.data.setdefault("entered", []):
                # The journal of apply steps whose changes may have started: rollback and restore undo
                # only these. Saved below, before the step's first change.
                self.data["entered"].append(name)
        if message is not None:
            self.data["message"] = message
        self.save()

    def done_steps(self) -> list[str]:
        return [s["name"] for s in self.data["steps"] if s["state"] in ("done", "running", "failed")]

    def finish(self, state: str, message: str) -> None:
        self.data.update(state=state, message=message, finished_at=self.host.now())
        self.save()


def write_private_file(path: Path, data: bytes) -> None:
    """Replace *path* with *data* through a temp file that is 0600 from its creation (secret bytes are
    never in a file anyone else can read, whatever the umask or the old file's mode), fsynced, then
    renamed over *path* with the directory entry fsynced too."""
    from utils.files import fsync_directory
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.unlink(missing_ok=True)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    fsync_directory(path.parent)


def _backup_folder(home: Path) -> Path:
    folder = Path(home) / BACKUP_DIR
    folder.mkdir(mode=0o700, exist_ok=True)
    return folder


def _backup(home: Path, name: str, target: str, *, home_dir: Optional[Path] = None) -> Optional[str]:
    """Copy ``home/name`` byte for byte into the backup folder of *home_dir* (default *home*), mode 600;
    None when it does not exist."""
    src = Path(home) / name
    if not src.exists():
        return None
    dst = _backup_folder(home_dir or home) / target
    write_private_file(dst, src.read_bytes())
    return str(dst)


def _write_private(home: Path, target: str, text: str) -> str:
    dst = _backup_folder(home) / target
    write_private_file(dst, text.encode("utf-8"))
    return str(dst)


def _file_mode(path: Path) -> Optional[int]:
    with contextlib.suppress(OSError):
        return stat.S_IMODE(Path(path).stat().st_mode)
    return None


def new_manifest(plan: BackendPlan, host) -> dict:
    from gateway.status import get_process_start_time
    home = Path(plan.home)
    clear_refusal(home)  # this run's manifest is the newer record from here on
    backups = {"config": _backup(home, "config.yaml", "config.yaml.bak"), "env": _backup(home, ".env", "env.bak"),
               "launcher_env": None, "config_mode": _file_mode(home / "config.yaml"),
               "env_mode": _file_mode(home / ".env")}
    if plan.rec.get("supervisor") in _RESPAWNED:
        # A hand-started backend is started again from its exact command line and environment: both may
        # carry credentials, so they are kept only in 0600 files (the manifest has the redacted argv).
        backups["launcher_argv"] = _write_private(home, "launcher-argv.json", json.dumps(list(plan.old_argv)))
        if (env := host.process_env(plan.rec["pid"]) if plan.rec.get("pid") else None) is not None:
            backups["launcher_env"] = _write_private(home, "launcher-env.json", json.dumps(env))
    return {
        "version": 1, "kind": "apply", "state": "running", "step": "manifest", "message": "",
        "steps": [{"name": n, "state": "done" if n == "preflight" else "pending"} for n in APPLY_STEPS],
        "entered": [],
        "old_address": format_address(plan.old_host, plan.old_port),
        "new_address": format_address(plan.new_host, plan.new_port),
        # ``old_host``: where the old backend answers (its own bind, never assumed loopback);
        # ``verify_hosts``: every address the gateway must answer on (a specific IP plus its loopback
        # companion). ``host`` is kept for manifests written before both existed.
        "dial": {"host": plan.old_probe_host, "old_host": plan.old_probe_host, "verify_hosts": plan.verify_hosts,
                 "old_port": plan.old_port, "new_port": plan.new_port},
        "started_at": host.now(), "finished_at": None,
        "pid": os.getpid(), "pid_start_time": get_process_start_time(os.getpid()),
        "backups": backups, "old_backend": plan.rec, "old_backend_enabled": rec_enabled(plan.rec),
        "gateway": plan.gateway, "linger": plan.linger, "webapp_before": _webapp_before(host),
        "auth_before": plan.auth_before, "copied_env_keys": sorted(plan.carry),
        "keep_webapp_address": plan.keep_webapp,
    }


# --------------------------------------------------------------------------- apply


def _wait(host, seconds: float, probe) -> bool:
    deadline = time.monotonic() + seconds
    while True:
        if probe():
            return True
        if time.monotonic() >= deadline:
            return False
        host.sleep(0.5)


def _verify_hosts(manifest: dict) -> list[str]:
    dial = manifest["dial"]
    return list(dial.get("verify_hosts") or [dial["host"]])


def _old_host(manifest: dict) -> str:
    dial = manifest["dial"]
    return dial.get("old_host") or dial["host"]


def _is_serve_manifest(manifest: dict) -> bool:
    old = manifest.get("old_backend") or {}
    return old.get("mode") == "serve" if "mode" in old else backend_mode(old.get("argv") or []) == "serve"


def gateway_serving(host, manifest: dict) -> Optional[str]:
    """None once the gateway answers on every new address exactly as rule 5 requires; else why not."""
    port = manifest["dial"]["new_port"]
    statuses = []
    for dial in _verify_hosts(manifest):
        status = host.gateway_status(dial, port)  # the gateway's /api/status: the plan's probe has no state
        if status is None:
            return f"no HTTP 200 on {format_address(dial, port)}/api/status"
        if status.get("gateway_state") not in ("running", "degraded"):
            return f"{format_address(dial, port)}/api/status says gateway_state={status.get('gateway_state')!r}"
        statuses.append(status)
    status = statuses[0]
    # /api/status answers even when the bundle is missing or broken; dashboard moves verify the page too.
    if not _is_serve_manifest(manifest) and (problem := host.webapp_page_problem(_verify_hosts(manifest)[0], port)) is not None:
        return problem
    pid = host.gateway_pid()
    if pid is None or not host.pid_listens_on(pid, port):
        return f"the listener on port {port} is not the gateway's (gateway pid {pid})"
    before = manifest.get("auth_before")
    if before and before["auth_required"] and not manifest.get("keep_webapp_address"):  # same address only
        if not status.get("auth_required"):
            return "sign-in was required before and is not now"
        if before["providers"] is None:  # refused by the apply's preflight; a record from elsewhere is unknown
            return "the sign-in providers the old backend listed are unknown, so they cannot be compared"
        missing = set(before["providers"]) - set(provider_names(status.get("auth_providers")))
        if missing:
            return f"sign-in provider(s) {', '.join(sorted(missing))} are no longer listed"
    return None


def _wait_port_free(host, manifest: dict) -> None:
    dial, port = _old_host(manifest), manifest["dial"]["old_port"]
    if not _wait(host, 30, lambda: not host.port_in_use(dial, port)):
        raise StepFailed(f"port {port} is still held after the old backend stopped")


def _replaced(host, before_pid: Optional[int]) -> bool:
    pid = host.gateway_pid()
    return pid is not None and pid != before_pid


def _await_replacement(host, before_pid: Optional[int]) -> None:
    """Wait for ``start_gateway``'s restart to reach a REPLACEMENT process before the verify clock runs.

    ``gateway_verb("restart")`` only *requests* the restart: a supervised gateway drains in-band and its
    API keeps answering ``503 gateway_draining`` until it exits, so verification used to spend its whole
    budget watching the very process it is replacing (376 s once, held open by the caller's own turn).
    Advisory — verify stays the arbiter, so a hand-off that never lands only costs time.
    """
    if _replaced(host, before_pid):
        return
    if not _wait(host, RESTART_HANDOFF_SECONDS, lambda: _replaced(host, before_pid)):
        who = f"gateway PID {before_pid}" if before_pid is not None else "gateway"
        print(f"⚠ {who} did not hand over within {RESTART_HANDOFF_SECONDS:.0f}s "
              "— verifying anyway")


def _ensure_gateway_service(host, gw_before: dict) -> None:
    if not gw_before["installed"]:
        host.install_gateway()
    elif not gw_before["enabled"]:
        host.gateway_verb("enable")


class ChangedDuringRun(StepFailed):
    """A file changed between the backup and the migration's write: the apply stops, the edit is kept."""

    def __init__(self, message: str, *, nothing_written: bool):
        super().__init__(message)
        self.nothing_written = nothing_written


def _written(run: Run, write, values, key: str, name: str, *, nothing_yet: bool) -> Optional[str]:
    """sha256 of the exact bytes *write* published, which it writes only over the bytes backed up. The
    record says "writing" (which no digest equals) until then, so a run killed between the rename and the
    next save is never taken for one that did not write the file."""
    from hermes_cli.gateway_migrate_backends_host import FileChangedSinceBackup
    m, before = run.data, _backup_digest(run.data, key)
    m["files_after_apply"][name] = "writing"
    run.save()
    try:
        data = write(values, expect=before)
    except FileChangedSinceBackup as exc:
        m["files_after_apply"][name] = before  # refused before its write: the file is the user's
        raise ChangedDuringRun(str(exc), nothing_written=nothing_yet) from exc
    return hashlib.sha256(data).hexdigest() if data is not None else _file_digest(Path(run.host.home) / name)


def _apply_steps(run: Run, plan: BackendPlan, *, force_interrupt: bool) -> float:
    """Every change, in contract order. Returns the time the old backend stopped answering."""
    host, m = run.host, run.data
    run.step("manifest", "done")
    run.step("webapp_bundle")
    if not plan.is_serve and plan.bundle_missing:
        print("→ Building the Webapp bundle (hermes webapp --build-only)...")
        host.build_bundle()
        if (reason := host.bundle_missing()) is not None:
            raise StepFailed(f"the Webapp bundle is still missing after the build: {reason}")
    run.step("webapp_bundle", "done")
    run.step("write_config")
    # Each file's fingerprint as this run writes it (a file it does not write keeps its backup's): a
    # rollback or --restore writes a file back only while it still matches, so later edits are kept.
    written = m["files_after_apply"] = {name: _backup_digest(m, key) for key, name in _RESTORED_FILES}
    if writes := env_writes(plan):
        written[".env"] = _written(run, host.set_env, writes, "env", ".env", nothing_yet=True)
        run.save()
        print(f"  ✓ .env: {', '.join(sorted(writes))} (mode 600; values not shown)")
    written["config.yaml"] = _written(run, host.set_config, plan.config_writes(), "config", "config.yaml",
                                      nothing_yet=not writes)
    run.config_as_written = _bytes_if(Path(host.home) / "config.yaml", written["config.yaml"])
    run.save()
    print(f"  ✓ config.yaml: {', '.join(plan.config_writes())}")
    run.step("write_config", "done")
    run.step("gateway_service")
    environment = _replace_legacy_units(run, plan)
    _ensure_gateway_service(host, m["gateway"])
    _carry_legacy_environment(run, environment)
    print("  ✓ the gateway is installed and enabled as a user service")
    run.step("gateway_service", "done")
    rec = m["old_backend"]
    if (changed := _changed_since_check(host, rec)) is not None:
        raise StepFailed(f"the old backend changed since the check ({changed}), so the stop would reach a process "
                         f"the checks never saw. The old backend has not been stopped; run this command again.")
    gs = host.gateway_state()
    system = _system_gateway(host.stray_gateway(gs["running_pid"])) if gs["running_pid"] and not gs["active"] else None
    late = system or (None if force_interrupt else _late_activity(host, rec, plan.stray_gateway))
    if late is not None:
        raise StepFailed(f"{late} The old backend has not been stopped.")
    m["old_backend_stopped"] = None
    m["old_backend_disabled"] = False
    run.step("stop_old_backend")
    stopped_at = host.now()
    try:
        host.old_stop(rec)
    except Exception:
        m["old_backend_stopped"] = False
        run.save()
        raise
    m["old_backend_stopped"] = True
    m["old_backend_disabled"] = "disabling"
    run.save()
    host.old_disable(rec)
    m["old_backend_disabled"] = True
    run.save()
    if (dropin := host.old_unit_dropin_path(rec)) is not None:
        m["old_unit_dropin"] = dropin  # recorded first: rollback and restore remove it
        run.save()
        host.write_old_unit_dropin(dropin)
    if rec.get("was_active"):
        _wait_port_free(host, m)
    print("  ✓ old backend stopped" + {"manual": "", "scheduled-task": f" and its task {rec.get('unit')} disabled",
                                         "startup-folder": f" and its Startup-folder entry moved to "
                                                           f"{Path(host.home) / BACKUP_DIR}"}.get(
        rec["supervisor"], " and disabled (unit file kept)"))
    if dropin is not None:
        print(f"  ✓ started by hand it exits once and stays down: {dropin}")
    _stop_stray_gateway(run, consent=force_interrupt)
    run.step("stop_old_backend", "done")
    run.step("start_gateway")
    was_active = m["gateway"]["active"]
    before_pid = (host.gateway_pid() or m["gateway"].get("running_pid")) if was_active else None
    host.gateway_verb("restart" if was_active else "start")
    if was_active:
        _await_replacement(host, before_pid)
    run.step("start_gateway", "done")
    run.step("verify")
    why: list[Optional[str]] = [None]

    def ok() -> bool:
        why[0] = gateway_serving(host, m)
        return why[0] is None

    if not _wait(host, VERIFY_SECONDS, ok):
        raise StepFailed(f"verification failed after {VERIFY_SECONDS:.0f}s: {why[0]}")
    _note_gateway_write(run)
    run.step("verify", "done")
    return stopped_at


def _changed_since_check(host, rec: dict) -> Optional[str]:
    """How the old backend's process differs from the snapshot right before the stop (pid and start time,
    read as the plan read them), else None. The stop acts on the unit or job by name, so a replacement process
    started meanwhile would be stopped unchecked. Unknown counts as changed."""
    # A read that raises fails the step like this answer does: the run rolls back before the stop.
    if rec["supervisor"] in _BY_PID:
        now = (rec.get("pid"), rec.get("start_time")) if host.same_process(rec.get("pid"), rec.get("start_time")) \
            else (None, None)
    else:
        items = [i for i in host.backends() if i.unit == rec.get("unit") and i.scope == rec.get("scope")]
        pid = next((i.pid for i in items if i.running and i.pid), None)
        now = (pid, host.start_time(pid) if pid else None)
    was = (rec.get("pid") if rec.get("was_active") else None, rec.get("start_time") if rec.get("was_active") else None)
    if now == was and (now[0] is None or now[1] is not None):
        return None
    describe = lambda ident: f"pid {ident[0]}" if ident[0] else "not running"
    return f"it was {describe(was)} at the check and is {describe(now)} now"


def _turns_now(host, rec: dict) -> Optional[str]:
    """The preflight's turn decision taken again right before the stop, with its reader and its words (a turn
    can start, or the markers become unreadable, during the prompt or the Webapp build), else None."""
    from types import SimpleNamespace
    from hermes_cli.gateway_migrate_backends_plan import _turns_blocker, _turns_unknown
    pid, start = rec["pid"], rec.get("start_time")
    turns = host.running_turns(pid, start)
    now = SimpleNamespace(running_turns=turns, turns_unknown=_turns_unknown(host, pid, start) if turns is None else "",
                          blockers=[], forceable=[], takes_over=[])
    _turns_blocker(now, False)
    return now.blockers[0] if now.blockers else None


def _late_activity(host, rec: dict, seen: Optional[dict] = None) -> Optional[str]:
    """What started since the preflight that only consent may stop: a turn on the old backend, a chat on the idle
    gateway the plan saw (*seen*), or another gateway of this home outside its service that is not idle (a chat
    window with a turn, one started by hand), else None."""
    if rec.get("pid") and (late := _turns_now(host, rec)) is not None:
        return late
    gs = host.gateway_state()
    if not gs["running_pid"] or gs["active"]:
        return None
    stray = host.stray_gateway(gs["running_pid"])
    if idle_gateway(stray):
        return None
    if seen and seen["pid"] == stray["pid"]:
        return (f"{_chats_started(stray)} on this home's gateway after the check (pid {stray['pid']}); wait for it "
                f"to finish, or re-run with --force-interrupt.")
    return (f"A gateway for this home started outside its service after the check (pid {gs['running_pid']}); "
            f"re-run with --force-interrupt to let the move stop it.")


def _system_gateway(stray: dict) -> Optional[str]:
    """Why this home's gateway *stray* is left alone, consent or not: a systemd system unit runs it (its
    ``MainPID``), and this command changes no system unit. None otherwise."""
    if unit := stray.get("system_unit"):
        return (f"This home's gateway runs as the systemd system unit {unit} (pid {stray['pid']}), and this "
                f"command changes no system unit, so it was not stopped.")
    return None


def _chats_started(stray: dict) -> str:
    return "A chat whose state cannot be read started" if stray["chats"] is None else f"{running_on(stray)} started"


def _stop_stray_gateway(run: Run, *, consent: bool) -> None:
    """Stop this home's gateway running outside its service, once the old backend (whose chat may have started
    it) is down, so the gateway service can take its place: with *consent* whatever it is doing, without it only
    while it is still idle. Its work is read again here, because the old backend's stop and the wait for its
    port take time: a turn that began meanwhile keeps its gateway and the move is rolled back. Nothing to put
    back: a relaying backend or a chat window starts one again when needed; one started by hand is named by
    --restore. Only the process checked here is stopped: one that replaced it since is never touched."""
    host, m = run.host, run.data
    gs = host.gateway_state()
    if not gs["running_pid"] or gs["active"]:
        return
    stray = host.stray_gateway(gs["running_pid"])
    if (system := _system_gateway(stray)) is not None:
        raise StepFailed(system)
    if not consent and not idle_gateway(stray):
        what = (f"{_chats_started(stray)} on this home's gateway outside its service (pid {stray['pid']})"
                if stray["idle_exit"] else f"A gateway for this home started outside its service (pid {stray['pid']})")
        raise StepFailed(f"{what} while the old backend was being stopped, so that gateway was not stopped.")
    m["stopped_gateway"] = {"pid": gs["running_pid"]}
    run.save()
    if (pid := host.stop_stray_gateway(gs["running_pid"])) is not None:
        print(f"  ✓ stopped the gateway running outside its service (pid {pid})")


def _replace_legacy_units(run: Run, plan: BackendPlan) -> list[str]:
    """Remove each legacy ``hermes.service`` the plan replaces (stop, disable, delete), after recording its
    state and a private copy of its unit file for a rollback or --restore. Returns its ``Environment=`` /
    ``EnvironmentFile=`` lines (in memory only: values may be credentials) for the gateway service."""
    host, m = run.host, run.data
    if not plan.legacy_units:
        return []
    environment: list[str] = []
    m["legacy_units"] = []
    for unit in plan.legacy_units:
        environment += host.legacy_environment_lines(unit["unit"])
        backup = _backup(Path(unit["path"]).parent, Path(unit["path"]).name, f"legacy-{unit['unit']}",
                         home_dir=host.home)
        m["legacy_units"].append({**unit, "backup": backup})
    run.save()  # recorded before the removal: rollback and restore put each one back
    host.remove_legacy_units()
    print(f"  ✓ replaced {', '.join(u['unit'] for u in plan.legacy_units)} (a copy is kept for --restore)")
    return environment


def _carry_legacy_environment(run: Run, lines: list[str]) -> None:
    """Give the gateway service the replaced unit's own environment lines (a token set in the unit, an
    ``EnvironmentFile=``), in a 0600 drop-in recorded first so a rollback or --restore removes it."""
    if not lines:
        return
    host, m = run.host, run.data
    m["gateway_env_dropin"] = host.gateway_env_dropin_path(_LEGACY_ENV_DROPIN)
    run.save()
    host.write_gateway_env_dropin(m["gateway_env_dropin"], lines)
    print(f"  ✓ the gateway service keeps {len(lines)} environment line(s) of the replaced unit: "
          f"{m['gateway_env_dropin']} (mode 600; values not shown)")


def _put_back_legacy(host, m: dict, attempt) -> None:
    """Undo :func:`_carry_legacy_environment` and :func:`_replace_legacy_units`: the drop-in goes, then each
    replaced unit comes back with its enablement and state (the migrated gateway is stopped by then)."""
    if m.get("gateway_env_dropin"):
        attempt("removed the gateway service's copy of the replaced unit's environment",
                lambda: host.remove_gateway_env_dropin(m["gateway_env_dropin"]))
    for unit in m.get("legacy_units") or []:
        attempt(f"put back {unit['unit']}", lambda unit=unit: host.restore_legacy_unit(unit))


def _legacy_manual_steps(m: dict) -> list[str]:
    steps = [f"rm -f {m['gateway_env_dropin']} && systemctl --user daemon-reload"] if m.get("gateway_env_dropin") else []
    for unit in m.get("legacy_units") or []:
        now = " --now" if unit.get("active") else ""
        enable = f" && systemctl --user enable{now} {unit['unit']}" if unit.get("enabled") == "enabled" else (
            f" && systemctl --user start {unit['unit']}" if now else "")
        steps.append(f"cp {unit['backup']} {unit['path']} && systemctl --user daemon-reload{enable}")
    return steps


def apply(host, plan: BackendPlan, *, detached: bool = False, force_interrupt: bool = False) -> int:
    m = new_manifest(plan, host)
    if (missing := _snapshot_problem(m)) is not None:
        # Read back before anything changes: a hand-started backend is retired only when it can be
        # started again exactly as it ran.
        for path in (p for p in m["backups"].values() if isinstance(p, str)):
            with contextlib.suppress(OSError):
                Path(path).unlink(missing_ok=True)
        if (cwd := m["old_backend"].get("cwd")) and not _can_enter(cwd):
            print(f"✗ Nothing changed: {missing} (pid {plan.rec.get('pid')}), so the migration could not start it "
                  f"again (it is always started again in its working directory). Start the old backend from a "
                  f"directory that exists, then run this again.")
        else:
            print(f"✗ Nothing changed: {missing} (pid {plan.rec.get('pid')}), so a rollback could not start it "
                  f"again as it ran. Check that this user can read the environment and working directory of pid "
                  f"{plan.rec.get('pid')} (or start it with an absolute `hermes` command), then re-run.")
        if detached:
            record_refusal(host, mode="apply", reason=missing, exit_code=EXIT_BLOCKED)
        return EXIT_BLOCKED
    run = Run(host, m)
    run.save()  # rule 4: the manifest exists before the first change
    print(f"  ✓ recorded the current state in {manifest_path(host.home)}")
    try:
        stopped_at = _apply_steps(run, plan, force_interrupt=force_interrupt)
    except (Exception, SystemExit) as exc:  # every failure after the manifest is undone
        failed = run.data["step"]
        logger.warning("backend migration step %s failed; rolling back", failed, exc_info=True)
        run.step(failed, "failed", f"{failed} failed: {exc}")
        print(f"  ✗ {failed} failed: {exc}")
        if _entered(run.data, "start_gateway"):
            _note_gateway_write(run)  # this run started the gateway: its first-start write is part of the move
        print("  ↩ Rolling back...")
        code = rollback(host, run, reason=f"{failed} failed: {exc}")
        if isinstance(exc, ChangedDuringRun) and exc.nothing_written and code == EXIT_ROLLED_BACK:
            print(f"✗ Nothing changed: {exc}. Run the migration again once the file is as you want it.")
            return EXIT_BLOCKED  # refused before its first file write; only the record was written
        return code
    outage = host.now() - stopped_at
    linger = host.linger()
    run.data["linger_after"] = linger
    run.data["outage_seconds"] = round(outage, 2)
    run.finish("done", f"migrated: the gateway serves {run.data['new_address']}")
    gap = (f"old backend retired; {run.data['old_address']} no longer answers" if plan.keep_webapp
           else f"old address unavailable for {outage:.1f}s")
    print(f"\n✓ Migrated: the gateway's Webapp now serves {run.data['new_address']} ({gap}).")
    print({"launchd": _LAUNCHD_NOTE, "windows": _WINDOWS_NOTE}.get(run.data["gateway"].get("kind") or "")
          or _linger_note(linger))
    from hermes_cli.gateway_migrate_backends_plan import hermes_command
    print("  Sign in again once in each browser/app (new cookies). Undo with: "
          f"{hermes_command(host.home, powershell=os.name == 'nt')} gateway migrate --backends --restore")
    return EXIT_OK


_LAUNCHD_NOTE = "  The gateway is a launchd agent of this user: like the old backend, it starts when you log in."
_WINDOWS_NOTE = "  The gateway starts when you sign in to Windows, like the old backend did."


def _linger_note(linger: Optional[bool]) -> str:
    if linger is True:
        return "  Lingering is on: the gateway starts at boot without anyone logging in."
    if linger is False:
        import getpass
        return ("  ⚠ Lingering is OFF: the gateway (like the old backend) starts only when you log in. To serve "
                f"after a reboot without a login run: sudo loginctl enable-linger {getpass.getuser()}")
    return "  Lingering state unknown on this host."


# --------------------------------------------------------------------------- rollback / restore


def _restore_file(home: Path, name: str, backup: Optional[str], mode: Optional[int] = None) -> None:
    """Put ``home/name`` back from *backup* (absent before: removed). The copy is private from its
    creation; the file's recorded mode is set again afterwards."""
    target = Path(home) / name
    if backup is None:
        target.unlink(missing_ok=True)
        return
    write_private_file(target, Path(backup).read_bytes())
    if mode is not None and mode != 0o600:
        os.chmod(target, mode)


#: The files a rollback or --restore puts back from its backups. Their digests as the apply wrote them
#: are recorded, so neither overwrites edits made since.
_RESTORED_FILES = (("config", "config.yaml"), ("env", ".env"))


def _file_digest(path: Path) -> Optional[str]:
    """sha256 of *path* (None: absent; "unreadable" when it cannot be read)."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).exists() else None
    except OSError:
        return "unreadable"


def _file_digests(home: Path) -> dict:
    return {name: _file_digest(Path(home) / name) for _key, name in _RESTORED_FILES}


def _backup_digest(m: dict, key: str) -> Optional[str]:
    backup = (m.get("backups") or {}).get(key)
    return _file_digest(Path(backup)) if isinstance(backup, str) else None


def _put_back(home: Path, m: dict, key: str, name: str) -> None:
    """Write ``home/name`` back from its backup, checked immediately before the write: only while it is
    exactly as this migration wrote it and the backup can be read. Otherwise nothing is written (the
    caller keeps the old backend down and prints the manual steps). ``.env`` is checked and written under
    the ``.env`` write lock Hermes' own writers take, as the apply's write is."""
    from hermes_cli.config import _env_write_lock
    with _env_write_lock(Path(home) / name) if name == ".env" else contextlib.nullcontext():
        _put_back_checked(home, m, key, name)


def _put_back_checked(home: Path, m: dict, key: str, name: str) -> None:
    target, backups = Path(home) / name, m["backups"]
    now, backup = _file_digest(target), backups.get(key)
    if backup is not None and _backup_digest(m, key) in (None, "unreadable"):
        raise StepFailed(f"the backup of {name} ({backup}) is missing or cannot be read, so {target} was not "
                         f"written back; it was left as it is")
    if now != "unreadable" and now == _backup_digest(m, key):
        return  # already as before the migration (an earlier, interrupted rollback put it back)
    recorded = m.get("files_after_apply")
    if isinstance(recorded, dict) and recorded.get(name, False) == _backup_digest(m, key) and \
            now not in _accepted_digests(m, name) - {recorded.get(name)}:
        # The migration never changed it (its record still holds the backup's digest), and neither did the
        # gateway it started: nothing to undo.
        return
    if isinstance(recorded, dict) and recorded.get(name) == "writing":
        raise StepFailed(f"the migration stopped while writing {target}, so it may hold the migration's changes; "
                         f"it was not written back")
    if now == "unreadable" or not isinstance(recorded, dict) or name not in recorded or \
            (now != recorded[name] and now not in _accepted_digests(m, name)):
        raise StepFailed(f"{target} changed since the migration wrote it, so it was not written back and your "
                         f"edits were kept; merge them with {backup or 'nothing (it did not exist before)'} by hand")
    _restore_file(home, name, backup, backups.get(f"{key}_mode"))


def _accepted_digests(m: dict, name: str) -> set:
    """The digests of *name* a rollback or ``--restore`` may write the backup over: as the move wrote it,
    and for config.yaml also as the gateway the move started rewrote it (recorded by the move's own run,
    :func:`note_gateway_config_write`). Nothing is replayed here: a later change is the user's."""
    accepted = {(m.get("files_after_apply") or {}).get(name)}
    if name == "config.yaml" and isinstance(gateway := m.get("gateway_config_write"), str):
        accepted.add(gateway)
    return accepted - {None, "writing", "unreadable"}


def _bytes_if(path: Path, digest: Optional[str]) -> Optional[bytes]:
    """*path*'s bytes when they still hash to *digest* (nobody else wrote it since), else None."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    return data if hashlib.sha256(data).hexdigest() == digest else None


def _replayed_multiplex_write(data: bytes) -> Optional[str]:
    """sha256 of *data* after the gateway's ``gateway.multiplex_profiles: true`` write, else None.

    The gateway's own writer (``gateway_migrate.set_multiplex_flag``) on a copy in a fresh temporary
    directory, published with ``atomic_config_replace`` instead of ``_write_user_config`` (no Hermes-home
    skeleton or metrics side effects): nothing is created in any Hermes home. A copy that cannot be read,
    parsed or written proves nothing (None)."""
    try:
        with tempfile.TemporaryDirectory(prefix="hermes-multiplex-replay-") as scratch:
            copy = Path(scratch) / "config.yaml"
            copy.write_bytes(data)
            set_multiplex_flag(copy, True, atomic_config_replace)
            return hashlib.sha256(copy.read_bytes()).hexdigest()  # config-reader: ok — a private scratch copy, no Hermes home's config
    except (OSError, RuntimeError, ValueError, TypeError):  # a refused read or write, an unwritable copy
        logger.debug("could not replay the gateway's multiplex write", exc_info=True)
        return None


def note_gateway_config_write(home: Path, m: dict, as_written: Optional[bytes]) -> bool:
    """Record the gateway's own first-start write of config.yaml as part of this move. Called only by the
    move's own run, right after the gateway it started: with a second profile that gateway settles
    ``gateway.multiplex_profiles`` and writes ``true`` (``persist_resolved_default``) after the move recorded
    the file. The change is the gateway's only when replaying that write on *as_written* (the file as this
    run wrote it) gives the current bytes exactly; then the new digest is recorded beside the move's own
    (``gateway_config_write``). True when recorded (the caller saves the manifest)."""
    recorded = (m.get("files_after_apply") or {}).get("config.yaml")
    if as_written is None or not isinstance(recorded, str) or hashlib.sha256(as_written).hexdigest() != recorded:
        return False
    now = _file_digest(Path(home) / "config.yaml")
    if now in (None, "unreadable", recorded) or _replayed_multiplex_write(as_written) != now:
        return False
    m["gateway_config_write"] = now
    return True


def _note_gateway_write(run: Run) -> None:
    if note_gateway_config_write(run.host.home, run.data, run.config_as_written):
        run.save()


def _restore_files_problem(home: Path, m: dict) -> Optional[str]:
    """Why a restore would lose data or could not put a file back, else None: every recorded backup must
    be readable, and config.yaml/.env must be exactly as the apply left them (a manifest that has no
    record of that is unknown: refused)."""
    backups = m.get("backups") or {}
    for key, name in _RESTORED_FILES:
        if isinstance(path := backups.get(key), str):
            try:
                Path(path).read_bytes()
            except OSError as exc:
                return f"the backup of {name} ({path}) cannot be read: {exc.strerror or exc}"
    recorded = m.get("files_after_apply")
    if not isinstance(recorded, dict) or any(name not in recorded for _k, name in _RESTORED_FILES):
        return ("this migration did not record config.yaml and .env as it left them, so a restore cannot "
                "tell whether they were edited since")
    now = _file_digests(home)
    changed = [name for _k, name in _RESTORED_FILES
               if now[name] == "unreadable" or (now[name] != recorded[name] and now[name] not in _accepted_digests(m, name))]
    if changed:
        return f"{' and '.join(str(Path(home) / n) for n in changed)} changed since the migration"
    return None


def _webapp_before(host) -> Optional[dict]:
    block = host.read_config().get("webapp")
    return block if isinstance(block, dict) else None


def _launcher_argv(m: dict) -> Optional[list]:
    path = (m.get("backups") or {}).get("launcher_argv")
    if not path:
        return None
    with contextlib.suppress(OSError, ValueError):
        argv = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return argv if isinstance(argv, list) and argv else None
    return None


def _launcher_env(m: dict) -> Optional[dict]:
    path = (m.get("backups") or {}).get("launcher_env")
    if not path:
        return None
    with contextlib.suppress(OSError, ValueError):
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return None


def _relative_path(word: str) -> bool:
    return not os.path.isabs(word) and ("/" in word or os.sep in word)


def _launch_needs_cwd(argv: list) -> Optional[str]:
    """What in *argv* depends on the working directory it was started in, else None: a relative launcher
    path, or after a Python interpreter ``-m`` (module mode imports from it) or a relative script. A word
    after a non-Python launcher (``hermes -m MODEL``) is that program's own option; after ``-c`` the words
    are the inline code's arguments (code that itself uses the working directory is not detected)."""
    from hermes_cli.gateway_migrate_backends_plan import _PYTHON_EXE, _SHORT_C_CLUSTER
    if _relative_path(str(argv[0])):
        return "was started by a relative path"
    if not _PYTHON_EXE.match(Path(str(argv[0])).name):
        return None
    words = iter(map(str, argv[1:]))
    for word in words:
        if word == "-m":
            return "runs `python -m ...`"
        if word == "-c" or _SHORT_C_CLUSTER.match(word):  # inline source (the installed launcher): no script path
            return None
        if word in ("-W", "-X", "--check-hash-based-pycs"):  # the next word is this option's value
            next(words, None)
        elif not word.startswith("-"):
            return None if os.path.isabs(word) else "runs a Python script by a relative path"
    return None


def _can_enter(path: str) -> bool:
    """Whether *path* is a directory this user can enter now. The kernel still names a deleted working
    directory (``/proc`` appends `` (deleted)``; macOS keeps the old name) and one made mode 000."""
    return not path.endswith(" (deleted)") and os.path.isdir(path) and os.access(path, os.X_OK)


def _snapshot_problem(m: dict) -> Optional[str]:
    """Why a hand-started old backend cannot be started again as it ran (its recorded raw command line
    and environment, read back from their private files), else None. Never replaced by a guess: the
    caller's environment would lose the old backend's sign-in settings."""
    if (m.get("old_backend") or {}).get("supervisor") not in _RESPAWNED:
        return None
    if (argv := _launcher_argv(m)) is None:
        return "the old backend's recorded command line is missing or unreadable"
    if not (cwd := (m.get("old_backend") or {}).get("cwd")) and (needs := _launch_needs_cwd(argv)) is not None:
        # Started again elsewhere it would not be found (or not import): refused before it is stopped.
        return f"the old backend {needs} and its working directory could not be read"
    if cwd and not _can_enter(cwd):  # the relaunch always starts in the recorded working directory
        return f"the old backend's working directory {cwd} no longer exists or cannot be entered"
    if not isinstance(_launcher_env(m), dict):
        return "the old backend's recorded environment is missing or unreadable"
    return None


def _discard_launcher_snapshot(m: dict) -> None:
    """Remove the copies of a hand-started backend's command line and environment (they may carry
    credentials) once nothing can need them again: after a verified rollback or restore."""
    for key in ("launcher_argv", "launcher_env"):
        if path := (m.get("backups") or {}).get(key):
            with contextlib.suppress(OSError):
                Path(path).unlink(missing_ok=True)
            m["backups"][key] = None


def _store_symlinked(home: Path) -> Optional[str]:
    """Why no run may use this home's migration record now (``backend_migration/`` or ``backend_migration.json``
    is a symbolic link: the backups of ``.env`` and the launcher copies would be written to, and read from,
    wherever it points, outside the guards the Files routes keep on the real folder), else None."""
    if links := [n for n in (BACKUP_DIR, MANIFEST_NAME) if (Path(home) / n).is_symlink()]:
        return (f"{', '.join(links)} in {home} is a symbolic link; the migration keeps its backups of .env and "
                f"config.yaml there, and through the link they would land outside this home. Put a real folder "
                f"(or file) with the same contents in place of the link, then run this again")
    return None


def _symlinked(home: Path) -> Optional[str]:
    """Why ``config.yaml`` / ``.env`` may not be touched now (a symbolic link: restoring would replace the
    link with a copy, and a mode change would reach its shared target), or the migration record is a link
    (:func:`_store_symlinked`), else None."""
    if (store := _store_symlinked(home)) is not None:
        return store
    if links := [n for n in ("config.yaml", ".env") if (Path(home) / n).is_symlink()]:
        return (f"{', '.join(links)} in {home} is a symbolic link now; restoring would replace it with a "
                f"copy. Put the file back in place of the link, then run this again")
    return None


def _respawn_dies_here(host) -> Optional[str]:
    """Why a hand-started backend may not be started again by this run, else None: a ``--detach`` run's
    transient unit stops every process it started when the run ends."""
    from hermes_cli.gateway_migrate_backends_host import DETACHED_UNIT_PREFIX
    from hermes_cli.gateway_migrate_backends_plan import hermes_command
    if not (unit := host.own_unit() or "").startswith(DETACHED_UNIT_PREFIX):
        return None
    return (f"this background run is in {unit}, which stops what it starts when the run ends; start it again "
            f"from a terminal, without --detach: {hermes_command(host.home, powershell=os.name == 'nt')} "
            f"gateway migrate --backends --restore")


def _entered(m: dict, step: str) -> bool:
    """Whether the apply run may have started *step*'s changes (its journal; no journal: assume so)."""
    entered = m.get("entered")
    return True if entered is None else step in entered


def _undo(run: Run, errors: list[str]) -> None:
    """Put the host back to the manifest's record, undoing only the apply steps that were entered.

    The old backend is started again only once the migrated gateway is proven off its address: when
    stopping that gateway or restoring the files failed, or the gateway still listens there, the old
    backend stays down and the run ends incomplete (exit 5) instead of leaving two session owners."""
    host, m = run.host, run.data
    gw_before = m["gateway"]
    phase = _phases(run)
    safe = [True]  # may the old backend be started again?

    def attempt(what: str, fn, *, guards: bool = False) -> bool:
        try:
            fn()
            print(f"  ✓ {what}")
            return True
        except (Exception, SystemExit) as exc:  # keep undoing; every failure is reported and logged
            logger.warning("backend migration rollback: %s failed", what, exc_info=True)
            errors.append(f"{what}: {exc}")
            print(f"  ✗ {what}: {exc}")
            if guards:
                safe[0] = False
            return False

    phase("stop_gateway")
    if _entered(m, "start_gateway") and host.gateway_state()["active"]:
        attempt("stopped the gateway", lambda: host.gateway_verb("stop"), guards=True)
    phase("restore_files")
    if _entered(m, "write_config"):
        outcome = m["files_put_back"] = {}  # per file, for the manual steps (and --status)
        for key, name in _RESTORED_FILES:
            outcome[name] = "kept"  # until _put_back returns: what it refused stays as the user left it
            if attempt(f"restored {name}", lambda key=key, name=name: _put_back(host.home, m, key, name),
                       guards=True):
                outcome[name] = "restored"
    phase("restore_gateway_service")
    if _entered(m, "gateway_service"):
        if not gw_before["installed"]:
            if host.gateway_state()["installed"]:
                attempt("removed the gateway service (it was not installed before)", host.uninstall_gateway)
        elif not gw_before["enabled"] and host.gateway_state()["enabled"]:
            attempt("disabled the gateway service again", lambda: host.gateway_verb("disable"))
        if m.get("linger") is False and host.linger() is True:
            attempt("turned lingering off again", lambda: host.set_linger(False))
        if safe[0]:  # a replaced hermes.service comes back only once the gateway service is proven stopped
            _put_back_legacy(host, m, attempt)
    if _entered(m, "start_gateway") and gw_before["active"] and safe[0]:
        # It runs the restored config again: not on the old backend's address.
        attempt("started the gateway again (it was running before)", lambda: host.gateway_verb("start"))
    phase("start_old_backend")
    if not _entered(m, "stop_old_backend"):
        return  # never stopped, never disabled: nothing of it to undo
    if m.get("old_unit_dropin"):
        attempt("removed the restart guard of the old unit",
                lambda: host.remove_old_unit_dropin(m["old_unit_dropin"]))
    if safe[0] and (busy := _migrated_listener_up(host, m)) is not None:
        safe[0] = False
        errors.append(busy)
        print(f"  ✗ {busy}")
    if not safe[0]:
        errors.append("did not start the old backend again: the migrated gateway may still own its address")
        print("  ✗ the old backend was not started again (it would run beside the migrated gateway)")
        return
    _undo_old_backend(run, attempt, errors)


def _has_disabled_plist(rec: dict) -> bool:
    """Whether a launchd job's parked ``.disabled`` plist still sits on disk un-restored."""
    unit_path = (rec.get("unit_path") or "").strip() if rec.get("supervisor") == "launchd" else ""
    return bool(unit_path and os.path.lexists(f"{unit_path}.disabled"))


def _manually_recovered(host, m: dict) -> bool:
    """Whether a ``state == 'failed'`` manifest's old backend is already back up and answering by hand.

    Requires every proof that manual recovery succeeded: the manifest is in ``failed`` state, the old
    backend was active before (so :func:`old_backend_answers` verifies active status, HTTP ``/api/health``
    200, and non-gateway ownership rather than returning None trivially), no ``.disabled`` launchd plist
    remains on disk un-restored, and :func:`old_backend_answers` returns None.
    """
    rec = m["old_backend"]
    if m.get("state") != "failed" or not rec.get("was_active"):
        return False
    if _has_disabled_plist(rec):
        return False
    return old_backend_answers(host, m) is None


def _is_privileged_service(rec: dict) -> bool:
    """Whether *rec* is a system-scope service whose re-enable requires elevated privileges."""
    sup = rec.get("supervisor")
    if sup == "systemd":
        return rec.get("scope") != "user"
    if sup == "launchd":
        return is_system_launchd(rec.get("scope"), rec.get("unit_path"))
    return False


def _reenable_old_backend(run: Run, attempt, *, recovered: bool = False) -> None:
    """Re-enable the old backend if it was recorded disabled, and record the success.

    A failure goes through *attempt* into the rollback errors (the manifest stays ``failed`` for retry). Only on a
    privileged system-scope service *recovered* by hand is it logged and tolerated, leaving the record as it is.
    """
    host, m, rec = run.host, run.data, run.data["old_backend"]
    if not m.get("old_backend_enabled") or m.get("old_backend_disabled") is False:
        return
    if tolerated := recovered and _is_privileged_service(rec):
        try:
            host.old_enable(rec)
        except Exception as exc:
            logger.warning("backend migration rollback: re-enable skipped after manual recovery", exc_info=True)
            print(f"  ⚠ could not re-enable the old backend ({exc}), but it is already answering on {m['old_address']}")
            return
    elif not attempt("re-enabled the old backend", lambda: host.old_enable(rec)):
        return
    _record_undone(run, "old_backend_disabled")
    if tolerated:
        print("  ✓ re-enabled the old backend")


def _record_undone(run: Run, key: str) -> None:
    run.data[key] = False
    run.save()


def _reconcile_manual_recovery(run: Run, attempt) -> None:
    """Reconcile a ``state == 'failed'`` manifest whose old backend is already answering by hand.

    Still re-enables one recorded disabled; never calls ``old_start`` (fails on system daemons, duplicates a backend).
    """
    m, rec = run.data, run.data["old_backend"]
    _reenable_old_backend(run, attempt, recovered=True)
    if rec.get("was_active") or rec.get("was_loaded"):
        _record_undone(run, "old_backend_stopped")
        print(f"  ✓ old backend is already answering on {m['old_address']} (manual recovery verified)")


def _undo_old_backend(run: Run, attempt, errors: list[str]) -> None:
    """Restore or reconcile the old backend once the gateway is proven off its port."""
    host, m = run.host, run.data
    rec = m["old_backend"]
    if _manually_recovered(host, m):
        _reconcile_manual_recovery(run, attempt)
        return
    if rec["supervisor"] in _RESPAWNED and rec.get("was_active") and (why := _respawn_dies_here(host)) is not None:
        errors.append(f"did not start the old backend again: {why}")
        print(f"  ✗ the old backend was not started again: {why}")
        return
    if (rec.get("was_active") or rec.get("was_loaded")) and (missing := _snapshot_problem(m)) is not None:
        errors.append(f"did not start the old backend again: {missing}")
        print(f"  ✗ the old backend was not started again: {missing}")
        return
    _restore_old_backend(run, attempt)


def _restore_old_backend(run: Run, attempt) -> None:
    """Re-enable and start the old backend during rollback/restore, recording progress for manual steps."""
    host, rec = run.host, run.data["old_backend"]
    _reenable_old_backend(run, attempt)
    if rec.get("was_active") or rec.get("was_loaded"):  # a loaded launchd job was unloaded by the stop step
        if attempt("started the old backend", lambda: _start_old(host, run)):
            _record_undone(run, "old_backend_stopped")


def _migrated_listener_up(host, m: dict) -> Optional[str]:
    """Why the old backend may not start yet, else None: only a proven absence of the gateway's listener
    on the old port counts (waits for it briefly). A probe that cannot tell is not proof."""
    port = m["dial"]["old_port"]
    seen: list[Optional[bool]] = [None]
    dials = list(dict.fromkeys([_old_host(m), *_verify_hosts(m), "127.0.0.1"]))

    def gone() -> bool:
        seen[0] = host.gateway_listens(port)
        if seen[0] is None and not any(host.port_in_use(h, port) for h in dials):
            seen[0] = False  # the gateway's identity is unknown, but nothing at all listens on the port
        return seen[0] is False

    if _wait(host, ROLLBACK_VERIFY_SECONDS / 2, gone):
        return None
    if seen[0] is None:
        return (f"cannot tell whether the gateway still listens on port {port} (something listens there and "
                f"its identity cannot be read). If you started the old backend again by hand, stop it, then "
                f"run this command again")
    return f"the gateway still listens on port {port}"


def _phases(run: Run):
    """Step marker for a ``--restore`` run (its steps are the undo phases); a no-op for a rollback."""
    previous: list[str] = []

    def phase(name: str) -> None:
        if run.data.get("kind") != "restore":
            return
        if previous:
            run.step(previous[-1], "done")
        previous.append(name)
        run.step(name)
    return phase


def _start_old(host, run: Run) -> None:
    m = run.data
    rec = m["old_backend"]
    if rec["supervisor"] in _RESPAWNED:
        again = m.get("old_backend_respawned") or {}
        if (host.same_process(rec.get("pid"), rec.get("start_time"))
                or host.same_process(again.get("pid"), again.get("start_time"))):
            return  # the recorded process, or the one an earlier rollback started, still runs
        if (live := host.live_manual_backend(m["dial"]["old_port"])) is not None:
            # An earlier, interrupted rollback already started one: never a second.
            m["old_backend_respawned"] = live
            run.save()
            return
    pid = host.old_start(rec, _launcher_env(m), _launcher_argv(m))
    if pid is not None:
        m["old_backend_respawned"] = {"pid": pid, "start_time": host.start_time(pid)}
        run.save()  # recorded at once: a rollback interrupted after this sees it


def old_backend_answers(host, m: dict) -> Optional[str]:
    """None once the old backend answers on its address again; else why not."""
    rec = m["old_backend"]
    if not rec.get("was_active"):
        return None  # it was not running before: its enablement is what was restored
    if host.old_unit_active(rec) is False:
        return f"{rec['unit']} is not active"
    dial, port = _old_host(m), m["dial"]["old_port"]
    status = host.http_status(dial, port)
    if status is None:
        return f"no HTTP 200 on {format_address(dial, port)}/api/health"
    if status.get("health") == "missing":  # 401/403/404: something answers, but not a backend's health proof
        return (f"{format_address(dial, port)}/api/health answered without a health result (401, 403 or 404), "
                f"so it is not proven to be the old backend")
    gw_pid = host.gateway_pid()
    if gw_pid is not None and host.pid_listens_on(gw_pid, port):
        return f"port {port} is answered by the gateway, not the old backend"
    return None


def _verify_old(host, m: dict) -> Optional[str]:
    why: list[Optional[str]] = [None]

    def ok() -> bool:
        why[0] = old_backend_answers(host, m)
        return why[0] is None

    return None if _wait(host, ROLLBACK_VERIFY_SECONDS, ok) else why[0]


def _old_never_stopped(m: dict) -> bool:
    """Whether the journal shows the apply never reached the old backend's stop (and so never disabled it)."""
    return m.get("kind") == "apply" and not _entered(m, "stop_old_backend")


def _plist_already_restored(unit_path: str) -> bool:
    """Whether *unit_path* is already back in place with no ``.disabled`` sibling on disk."""
    return bool(unit_path) and Path(unit_path).exists() and not os.path.lexists(f"{unit_path}.disabled")


def _launchd_stop_progress(m: dict, unit_path: str) -> tuple[Optional[bool], bool, bool]:
    """``(stopped, disabled, renamed)`` for a launchd manual rollback step.

    ``stopped`` is ``True`` when the job was unloaded (bootout), ``False`` when explicitly recorded
    as not stopped, and ``None`` when unknown (in-progress/interrupted ``old_stop``, or a legacy
    manifest where ``stop_old_backend`` failed).
    For manifests written before those fields existed, ambiguous ``stop_old_backend`` progress treats
    the job as possibly disabled so recovery includes ``launchctl enable``; ``mv`` is omitted when
    the original plist is already back on disk and ``<unit_path>.disabled`` is absent.
    """
    stop_state = next((s.get("state") for s in m.get("steps") or [] if s.get("name") == "stop_old_backend"), None)
    completed = m.get("kind") == "restore" or m.get("state") == "done" or stop_state == "done"
    stop_entered = completed or stop_state not in (None, "pending") or _entered(m, "stop_old_backend")
    if "old_backend_stopped" in m:
        raw_stopped = m["old_backend_stopped"]
        stopped: Optional[bool] = None if raw_stopped is None else bool(raw_stopped)
    else:
        stopped = True if completed else None
    has_disabled_file = bool(unit_path and os.path.lexists(f"{unit_path}.disabled"))
    if "old_backend_disabled" in m:
        raw_disabled = m["old_backend_disabled"]
        disabled = bool(raw_disabled)
        if raw_disabled is True:
            renamed = bool(unit_path) and not _plist_already_restored(unit_path)
        elif raw_disabled == "disabling":
            renamed = has_disabled_file
        else:
            renamed = False
    else:
        disabled = stop_entered or has_disabled_file
        renamed = has_disabled_file or (bool(unit_path) and completed and not _plist_already_restored(unit_path))
    return stopped, disabled, renamed


def _launchd_missing_plist_step(prefix: list[str], scope: str, unit: str) -> str:
    """Manual recovery guidance when ``unit_path`` is unknown and the job may have been booted out."""
    bootstrap = f"{shlex.join([*prefix, 'launchctl', 'bootstrap', scope])} <plist-path>"
    target = f" for {unit}" if unit else ""
    return f"locate the original plist{target} and run: {bootstrap}"


def _launchd_manual_rollback_step(m: dict, rec: dict) -> str:
    """Privilege- and stage-aware manual recovery command for a launchd old backend."""
    unit_path = (rec.get("unit_path") or "").strip()
    scope = (rec.get("scope") or "").strip()
    unit = (rec.get("unit") or "").strip()
    is_system = is_system_launchd(scope, unit_path)
    prefix = ["sudo"] if is_system else []
    if not scope and is_system:
        scope = "system"
    stopped, disabled, renamed = _launchd_stop_progress(m, unit_path)
    parts: list[str] = []
    if renamed and unit_path:
        parts.append(shlex.join([*prefix, "mv", f"{unit_path}.disabled", unit_path]))
    if disabled and scope and unit:
        parts.append(shlex.join([*prefix, "launchctl", "enable", f"{scope}/{unit}"]))
    if scope:
        if unit_path:
            bootstrap = shlex.join([*prefix, "launchctl", "bootstrap", scope, unit_path])
            if stopped is True or not unit:
                parts.append(bootstrap)
            else:
                parts.append(f"{shlex.join([*prefix, 'launchctl', 'kickstart', f'{scope}/{unit}'])} || {bootstrap}")
        elif stopped is False and unit:
            parts.append(shlex.join([*prefix, "launchctl", "kickstart", f"{scope}/{unit}"]))
        else:
            parts.append(_launchd_missing_plist_step(prefix, scope, unit))
    return "; ".join(parts) or (
        f"start the old launchd backend again so it serves {m.get('old_address') or 'its address'} again"
    )


def _manual_close_step(m: dict, hermes: str, raw_home: Optional[str]) -> str:
    """Final manual-recovery step telling the operator how to verify recovery and close the manifest."""
    record = str(manifest_path(Path(raw_home))) if raw_home else MANIFEST_NAME
    addr = m.get("old_address") or "its address"
    rec = m["old_backend"]
    when = (f"once the old backend is answering on {addr} again"
            if not _old_never_stopped(m) and rec.get("was_active", True)
            else "once those steps are done")
    if m.get("state") == "done":
        return f"# {when}, move {record} aside to close the migration record"
    if not _old_never_stopped(m) and rec.get("was_active", True):
        # The steps above start the old backend again, and `--restore` would first finish this rollback,
        # which never starts the old backend beside a listener it cannot identify: it would refuse.
        return f"# {when}, move {record} aside to close the failed migration record"
    return (f"# {when}, run `{hermes} gateway migrate --backends --restore` to verify recovery and close the "
            f"failed migration record (or move {record} aside)")


def _manual_rollback_steps(m: dict, *, home: Optional[Path] = None) -> list[str]:
    """The numbered-by-the-caller steps that finish a rollback by hand, from the recorded state. Every
    ``hermes`` command names this run's profile (``hermes -p NAME``), so it acts on this home."""
    from hermes_cli.gateway_migrate_backends_plan import hermes_command
    rec = m["old_backend"]
    raw_home = m.get("home") or (str(home) if home is not None else None)
    home_text = raw_home or "the Hermes home"
    hermes = hermes_command(raw_home, powershell=os.name == 'nt')
    steps = [f"{hermes} gateway stop", *(_file_step(m, home_text, key, name) for key, name in _RESTORED_FILES)]
    if not m["gateway"]["installed"]:
        steps.append(f"{hermes} gateway uninstall")
    elif m["gateway"]["active"]:
        steps.append(f"{hermes} gateway start")
    steps += _legacy_manual_steps(m)
    if m.get("old_unit_dropin"):
        steps.append(f"rm -f {m['old_unit_dropin']} && systemctl --user daemon-reload")
    if not _old_never_stopped(m):  # otherwise it ran all along: nothing of it to enable, start or bootstrap again
        if rec["supervisor"] == "systemd":
            systemctl = "systemctl --user" if rec["scope"] == "user" else "systemctl"
            enable = {"enabled": f"{systemctl} enable {rec['unit']}",
                      "enabled-runtime": f"{systemctl} enable --runtime {rec['unit']}"}.get(rec.get("unit_file_state") or "")
            steps += [line for line in (enable, f"{systemctl} start {rec['unit']}" if rec.get("was_active") else None)
                      if line]
        elif rec["supervisor"] == "launchd":
            steps.append(_launchd_manual_rollback_step(m, rec))
        elif os.name == "nt" or rec["supervisor"] in ("scheduled-task", "startup-folder"):
            from hermes_cli.gateway_migrate_backends_windows import rollback_steps
            steps += rollback_steps({**m, "home": raw_home})
        else:  # its command line may carry a credential (env NAME=value, a token argument): never printed
            pid = f" (it was pid {rec['pid']})" if rec.get("pid") else ""
            steps.append(f"start the old backend again the way you started it before{pid}, so it serves "
                         f"{m.get('old_address') or 'its address'} again")
    steps.append(_manual_close_step(m, hermes, raw_home))
    return steps


def _file_step(m: dict, home: str, key: str, name: str) -> str:
    """The manual step for one restored file: nothing destructive over a file a rollback put back or kept
    for its edits, and no copy of a backup that is gone."""
    b, target = m["backups"], (f"{home}\\{name}" if os.name == "nt" else f"{home}/{name}")
    backup, done = b.get(key), (m.get("files_put_back") or {}).get(name)
    if done == "restored":
        return f"{target} was restored from its backup (nothing to do for it)"
    if backup and _backup_digest(m, key) in (None, "unreadable"):  # before "kept": a lost backup is no edit
        return (f"the backup {backup} of {name} is missing or cannot be read: recover it, or put {target} back "
                f"as it was before the migration by hand, before you start the old backend")
    if done == "kept" and (m.get("files_after_apply") or {}).get(name) == "writing":
        return (f"the migration stopped while writing {target}, so it may hold the migration's changes: compare it "
                f"with {backup or 'nothing (it did not exist before the migration)'} and put back by hand what "
                f"the migration changed, before you start the old backend")
    if done == "kept":
        source = backup or "nothing (it did not exist before the migration)"
        return (f"keep {target} as it is (it was edited after the migration wrote it): merge the lines you need "
                f"from {source} into it by hand before you start the old backend")
    if os.name == "nt":  # Command Prompt and PowerShell both run these (PowerShell's copy
        # refuses /Y and overwrites without it); Windows has no file modes to put back
        return f'del "{target}"' if not backup else f'copy "{backup}" "{target}"'
    if not backup:
        return f"rm {target}"
    return f"cp {backup} {target}" + (f" && chmod {b.get('env_mode') or 0o600:o} {target}" if key == "env" else "")


def _remove_staged_leftovers(home: Path) -> None:
    """Remove the staged copies (and their writer's lock files) a run killed mid-write left in the backup
    folder: such a copy may hold the migration's new password."""
    for path in (Path(home) / BACKUP_DIR).glob("*.migrate*"):
        with contextlib.suppress(OSError):
            path.unlink()


def rollback(host, run: Run, *, reason: str, final_state: str = "rolled_back") -> int:
    """Compensate in reverse and verify the old backend answers. 4 when verified, 5 otherwise."""
    m = run.data
    m.setdefault("home", str(host.home))
    _remove_staged_leftovers(host.home)
    errors: list[str] = []
    _undo(run, errors)
    if m.get("kind") == "restore":
        run.step("start_old_backend", "done")
        run.step("verify_old_backend")
    why = _verify_old(host, m)
    if errors or why:
        detail = "; ".join(errors + ([f"old backend not verified: {why}"] if why else []))
        if _old_never_stopped(m):
            detail += "; the old backend was not stopped" + ("" if why else " and is still running")
        run.finish("failed", f"{reason}; rollback incomplete: {detail}")
        print(f"\n✗ Rollback incomplete ({detail}). Do this by hand:")
        print("\n".join(f"  {n}. {s}" for n, s in enumerate(_manual_rollback_steps(m), 1)))
        return EXIT_ROLLBACK_INCOMPLETE
    for s in m["steps"]:
        if m.get("kind") == "restore":
            s["state"] = "done"
        elif s["name"] not in ("preflight", "manifest") and s["state"] in ("done", "running", "failed"):
            s["state"] = "undone"
    done = "restored" if final_state == "restored" else "rolled back"
    run.finish(final_state, f"{reason}; {done}, old backend verified on {m['old_address']}")
    # Only once the final state is saved (kept above on an incomplete rollback: the next one needs it).
    _discard_launcher_snapshot(m)
    run.save()
    print(f"\n↩ {done.capitalize()}: the old backend answers on {m['old_address']} again ({reason}).")
    return EXIT_ROLLED_BACK if final_state == "rolled_back" else EXIT_OK


def _detached_respawn_refused(host, m: Optional[dict]) -> Optional[str]:
    """Why ``--restore --detach`` refuses before starting the background run, else None: under systemd the
    run is a transient unit, and a hand-started backend it started again would be stopped with it."""
    from hermes_cli.gateway_migrate_backends_plan import hermes_command
    rec = (m or {}).get("old_backend") or {}
    if rec.get("supervisor") != "manual" or not rec.get("was_active") or host.gateway_kind() != "systemd":
        return None
    return (f"the old backend was started by hand, and a background run is a transient systemd unit that stops "
            f"what it starts when the run ends; run it from a terminal, without --detach: "
            f"{hermes_command(host.home, powershell=os.name == 'nt')} gateway migrate --backends --restore")


def _windows_caller_refused(host) -> Optional[str]:
    """Why this Windows run may not start the old backend or the gateway again (drive_kind refuses the move
    from it for the same reason), else None."""
    if host.os_family() != "win32":
        return None
    from hermes_cli.gateway_migrate_backends_windows import caller_refusal
    why = caller_refusal(host.windows_caller())
    return why.rstrip(".") if why else None


def _restore_refused(host, m: dict, detached: bool) -> Optional[int]:
    """The exit code of a --restore that must change nothing (prints why and the manual steps), else None."""
    rec = m.get("old_backend") or {}
    if (why := _windows_caller_refused(host)) is not None:
        print(f"✗ Nothing changed: {why}.")
        if detached:
            record_refusal(host, mode="restore", reason=why, exit_code=EXIT_BLOCKED)
        return EXIT_BLOCKED
    if rec.get("supervisor") == "manual" and rec.get("was_active") and (why := _respawn_dies_here(host)):
        reason = f"a restore would start the hand-started old backend, but {why}"
        print(f"✗ Nothing changed: {reason}.")
        if detached:
            record_refusal(host, mode="restore", reason=reason, exit_code=EXIT_BLOCKED)
        return EXIT_BLOCKED
    if (reason := _symlinked(host.home)) is not None:
        print(f"✗ Nothing changed: {reason}.")
        if detached:
            record_refusal(host, mode="restore", reason=reason, exit_code=EXIT_BLOCKED)
        return EXIT_BLOCKED
    if (problem := _restore_files_problem(host.home, m)) is not None:
        # Checked before any service is touched: putting the backups back would lose those edits.
        m.setdefault("home", str(host.home))
        reason = (f"{problem}; a restore would overwrite it, so nothing was written: your edits were kept and the "
                  f"gateway keeps serving")
        print(f"✗ Nothing changed: {reason}.")
        print("  To restore by hand, keeping your edits: merge them into the backup copies named below (or "
              "re-apply them after), then run these steps:")
        print("\n".join(f"  {n}. {s}" for n, s in enumerate(_manual_rollback_steps(m), 1)))
        if detached:
            record_refusal(host, mode="restore", reason=reason, exit_code=EXIT_BLOCKED,
                           manual_steps=_manual_rollback_steps(m))
        return EXIT_BLOCKED
    if (missing := _snapshot_problem(m)) is not None:
        # Checked before the gateway is stopped: without it the old backend could not be started as it ran.
        m.setdefault("home", str(host.home))
        reason = f"{missing}, so it cannot be started again as it ran; the gateway keeps serving"
        print(f"✗ Nothing changed: {reason}. To restore by hand:")
        print("\n".join(f"  {n}. {s}" for n, s in enumerate(_manual_rollback_steps(m), 1)))
        if detached:
            record_refusal(host, mode="restore", reason=reason, exit_code=EXIT_ROLLBACK_INCOMPLETE,
                           old_address=m.get("old_address", ""), new_address=m.get("new_address", ""),
                           manual_steps=_manual_rollback_steps(m))
        return EXIT_ROLLBACK_INCOMPLETE
    return None


def restore(host, *, yes: bool, detached: bool = False) -> int:
    m = read_manifest(host.home)
    if m is None or m.get("state") != "done":
        state = "no migration recorded" if m is None else f"the last run is {m.get('state')!r}, not 'done'"
        print(f"✗ Nothing to restore: {state} ({manifest_path(host.home)}).")
        if detached:
            record_refusal(host, mode="restore", reason=f"nothing to restore: {state}", exit_code=EXIT_BLOCKED)
        return EXIT_BLOCKED
    if (refused := _restore_refused(host, m, detached)) is not None:
        return refused
    clear_refusal(host.home)
    if not _confirm(f"Restore {m['old_address']} to the old backend?", yes):
        print("Aborted; nothing changed.")
        return EXIT_OK
    if (refused := _restore_refused(host, m, detached)) is not None:
        return refused  # checked again: the files or backups may have changed while the prompt was open
    from gateway.status import get_process_start_time
    # The restore is its own run: UIs tell it from the earlier migration by started_at.
    m.update(kind="restore", state="running", step=RESTORE_STEPS[0], pid=os.getpid(),
             pid_start_time=get_process_start_time(os.getpid()), finished_at=None,
             applied_started_at=m.get("started_at"), applied_finished_at=m.get("finished_at"),
             started_at=host.now(),
             steps=[{"name": n, "state": "pending"} for n in RESTORE_STEPS])
    run = Run(host, m)
    run.save()
    print(f"↩ Restoring the old backend recorded in {manifest_path(host.home)}...")
    code = rollback(host, run, reason="restore requested", final_state="restored")
    if code == EXIT_OK:
        print("✓ Restored.")
    return code


def recover_interrupted(host, m: dict) -> int:
    """Rule 7: an earlier run died mid-way. Roll back (never continue) and report."""
    print(f"↻ An earlier backend migration was interrupted at step '{m.get('step')}' "
          f"(pid {m.get('pid')} is gone; manifest {manifest_path(host.home)}). Rolling it back first...")
    clear_refusal(host.home)
    run = Run(host, m)
    code = rollback(host, run, reason=f"interrupted at {m.get('step')}")
    return EXIT_ROLLBACK_INCOMPLETE if code == EXIT_ROLLBACK_INCOMPLETE else EXIT_ROLLED_BACK


def _in_progress(host, m: dict) -> bool:
    return m.get("state") == "running" and host.same_process(m.get("pid"), m.get("pid_start_time"))


# --------------------------------------------------------------------------- status


def manual_steps_for(m: dict, *, home: Optional[Path] = None) -> list[str]:
    """The numbered-by-the-caller manual steps of a ``failed`` run (rollback incomplete), else []."""
    if m.get("state") != "failed":
        return []
    try:
        return list(_manual_rollback_steps(m, home=home))
    except (KeyError, TypeError, AttributeError):  # a damaged manifest: the message still says why
        return []


def status_payload_from(host, m: dict) -> dict:
    """Rule 13's shape for manifest *m*, plus ``manual_steps``. *host* None skips the liveness check."""
    message = m.get("message") or ""
    if m.get("state") == "running" and host is not None and not _in_progress(host, m):
        message = (message + "; " if message else "") + "interrupted: the next run rolls it back"
    return {"state": m.get("state", "none"), "step": m.get("step", ""),
            "steps": [{"name": s["name"], "state": s["state"]} for s in m.get("steps", [])],
            "message": message, "old_address": m.get("old_address", ""), "new_address": m.get("new_address", ""),
            "started_at": float(m.get("started_at") or 0.0), "finished_at": m.get("finished_at"),
            "manual_steps": manual_steps_for(m, home=getattr(host, "home", None))}


def status_payload(host) -> dict:
    if (problem := unreadable_manifest(host.home)) is not None:
        return {"state": "failed", "step": "", "steps": [], "message": f"{problem}; nothing can be undone automatically",
                "old_address": "", "new_address": "", "started_at": 0.0, "finished_at": None, "manual_steps": []}
    m = read_manifest(host.home)
    refusal = read_refusal(host.home)
    if refusal is not None and (refused := refusal_status(refusal, m)) is not None:
        return refused
    if m is None:
        return {"state": "none", "step": "", "steps": [], "message": "", "old_address": "", "new_address": "",
                "started_at": 0.0, "finished_at": None, "manual_steps": []}
    return status_payload_from(host, m)


def print_status(host, as_json: bool) -> int:
    payload = status_payload(host)
    if as_json:
        print(json.dumps(payload, indent=2))
        return EXIT_OK
    print(f"Backend migration: {payload['state']}" + (f" (step {payload['step']})" if payload["step"] else ""))
    for key in ("old_address", "new_address", "message"):
        if payload[key]:
            print(f"  {key.replace('_', ' ')}: {payload[key]}")
    for s in payload["steps"]:
        print(f"  - {s['name']}: {s['state']}")
    if payload["manual_steps"]:
        print("  Do this by hand:")
        print("\n".join(f"    {n}. {s}" for n, s in enumerate(payload["manual_steps"], 1)))
    return EXIT_OK


# --------------------------------------------------------------------------- CLI


def _confirm(question: str, yes: bool) -> bool:
    if yes or not sys.stdin.isatty():
        return True
    from hermes_cli.setup import prompt_yes_no
    return prompt_yes_no(question, True)


def _usage_error(args) -> Optional[str]:
    modes = [m for m in ("apply", "restore", "status") if getattr(args, m, False)]
    if len(modes) > 1:
        return "--apply, --restore and --status are mutually exclusive."
    if getattr(args, "multiplex", False):
        return "--backends cannot be combined with --multiplex."
    if getattr(args, "dry_run", False) and modes and modes != ["apply"]:
        return "--dry-run goes with --apply only."
    apply_only = ("address", "keep_webapp_address", "force_interrupt", "expect")
    if not getattr(args, "apply", False) and any(getattr(args, f, None) for f in apply_only):
        return "--address, --keep-webapp-address, --force-interrupt and --expect go with --apply."
    if getattr(args, "detach", False) and not (getattr(args, "apply", False) or getattr(args, "restore", False)):
        return "--detach goes with --apply or --restore."
    if getattr(args, "address", None) and parse_address(args.address) is None:
        return f"--address must be HOST:PORT, got {args.address!r}."
    if getattr(args, "detach", False) and getattr(args, "dry_run", False):
        return "--detach cannot be combined with --dry-run."
    return None


def _plan_exit(plan: BackendPlan, *, dry_run: bool, as_json: bool) -> Optional[int]:
    """Print the plan; the exit code when the run ends here (dry run, nothing to do, blocked)."""
    if as_json:
        view = plan.to_dict()
        print(json.dumps({"applied": False, "dry_run": dry_run, "steps": view["steps"], "plan": view,
                          "expect_token": plan_token(plan)}, indent=2))
    else:
        print("\n".join(format_plan(plan, dry_run=dry_run)))
    if plan.nothing_to_do:
        return EXIT_OK
    if dry_run or plan.exit_code() != EXIT_OK:
        return plan.exit_code()
    return None


def _unfinished_dry_run(host, m: dict, as_json: bool) -> int:
    from hermes_cli.gateway_migrate_backends_plan import hermes_command
    message = (f"An earlier run is unfinished (state {m.get('state')}, step {m.get('step')}); "
               f"{hermes_command(host.home, powershell=os.name == 'nt')} gateway migrate --backends --apply rolls it back first. Nothing changed.")
    if as_json:
        print(json.dumps({"applied": False, "dry_run": True, "unfinished_run": True, "message": message,
                          "run": status_payload_from(None, m), "plan": None, "steps": []}, indent=2))
    else:
        print(f"↻ {message}")
    return EXIT_BLOCKED


def _refuse_detached(host, plan: BackendPlan, code: int) -> None:
    """A detached run that will not start leaves its reason for ``--status`` (no manifest exists)."""
    if plan.unsupported:
        reason = " ".join(text for _item, text, _steps in plan.unsupported)
        steps = [s for _item, _text, ss in plan.unsupported for s in ss]
    else:
        reason, steps = " ".join(plan.blockers) or "refused", []
    old = format_address(plan.old_host, plan.old_port) if plan.rec and plan.old_host is not None else ""
    new = format_address(plan.new_host, plan.new_port) if plan.rec and plan.new_host is not None else ""
    record_refusal(host, mode="apply", reason=reason, exit_code=code, old_address=old, new_address=new,
                   manual_steps=steps)


#: ``--apply --expect TOKEN``: the backend found now is not the one the caller confirmed (nothing changed).
EXIT_PLAN_CHANGED = 8


def plan_token(plan: BackendPlan) -> Optional[str]:
    """Opaque token for the backend a plan would move: its old and new address, supervisor and unit (the
    pid and start time only for a backend without a unit, so a managed unit's restart does not change it).
    The dry run's JSON carries it as ``expect_token``; ``--apply --expect TOKEN`` (the dashboard's routes)
    refuses to start when the plan found under the run lock has another. None: nothing to move."""
    import hashlib
    rec = plan.rec
    if not rec or plan.old_host is None or plan.new_host is None:
        return None  # nothing to move, or its address is unknown (the plan is blocked)
    managed = rec.get("supervisor") != "manual" and bool(rec.get("unit"))  # a hand-started process has no unit
    identity = {"old": format_address(plan.old_host, plan.old_port), "new": format_address(plan.new_host, plan.new_port),
                "supervisor": rec.get("supervisor"), "unit": rec.get("unit") if managed else None,
                "scope": rec.get("scope") if managed else None, "pid": None if managed else rec.get("pid"),
                "start_time": None if managed else rec.get("start_time")}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:32]


def _plan_changed(host, plan: BackendPlan, expected: str, *, as_json: bool, detached: bool) -> int:
    actual = plan_token(plan)
    message = ("The old backend found now is not the one the plan was confirmed for (it was replaced or "
               "changed since); nothing changed. Look at the plan again.")
    if as_json:
        print(json.dumps({"applied": False, "plan_changed": True, "expected": expected, "expect_token": actual,
                          "message": message, "plan": plan.to_dict()}, indent=2))
    else:
        print(f"✗ {message}")
    if detached:
        record_refusal(host, mode="apply", reason="the plan changed since it was confirmed",
                       exit_code=EXIT_PLAN_CHANGED)
    return EXIT_PLAN_CHANGED


def _non_file_config_backend() -> Optional[str]:
    """Why the selected config backend cannot be migrated (its settings live outside config.yaml), else None.
    Read from this process's environment, so a ``--detach`` parent checks it too: its background run does not
    inherit ``HERMES_CONFIG_BACKEND``."""
    from hermes_cli.config_backend import _FILE_BACKEND, BACKEND_ENV, get_config_backend
    if (backend := get_config_backend()) is _FILE_BACKEND:
        return None
    return (f"{BACKEND_ENV}={backend.name} keeps the settings outside config.yaml, but the migration backs up, rolls "
            f"back and restores only config.yaml, so it needs the file config backend. Move this home by hand with "
            f"the steps in the docs. Nothing changed.")


def _gateway_service_blockers(host, plan: BackendPlan) -> None:
    """Refusals about the gateway service itself (another home's unit, a legacy ``hermes.service``): they
    hold for any plan, a manual-only one too."""
    from hermes_cli.gateway_migrate_backends_plan import hermes_command
    if (other := host.foreign_gateway_home()) is not None:
        unit = (plan.gateway or {}).get("unit") or "the gateway service"
        plan.blockers.append(f"{unit} belongs to another Hermes home (it runs HERMES_HOME={other}): the move "
                             f"would restart, stop or remove that home's gateway. Run the migration from that "
                             f"home, or remove its service there first, then run this again. Nothing changed.")
    # An automatic move replaces the legacy units it can (plan._legacy, which blocks on the others).
    if host.legacy_gateway_units() and not (plan.rec and (plan.legacy_units or any("legacy" in b for b in plan.blockers))):
        plan.blockers.append("A legacy Hermes gateway unit (hermes.service) is installed: installing the gateway "
                             "would stop, disable and delete it, and a rollback or --restore could not bring it "
                             f"back. Run `{hermes_command(host.home, powershell=os.name == 'nt')} gateway "
                             "migrate-legacy` first, then run this again. Nothing changed.")


def _owner_blockers(host, plan: BackendPlan, *, force_interrupt: bool = False) -> None:
    """Refusals the apply path adds to the plan before anything changes (shown by the dry run too)."""
    from hermes_cli.gateway_migrate_backends_plan import _NEVER_TOUCHED, _for_this_home
    rec, item = plan.rec, plan.item
    if (non_file := _non_file_config_backend()) is not None:
        plan.blockers.append(non_file)
    if (managed := _managed_webapp_override(host, plan)) is not None:
        plan.blockers.append(managed)
    auth = plan.auth_before
    if auth and auth["auth_required"] and auth["providers"] is None and not plan.keep_webapp:
        # The post-move check compares the gateway's sign-in providers with this list: unknown is no proof.
        plan.blockers.append(f"The old backend requires sign-in but its sign-in providers could not be read "
                             f"({format_address(plan.old_probe_host, plan.old_port)}/api/auth/providers did not "
                             f"answer), so the move could not check that the gateway offers the same ones. Check "
                             f"that the old backend answers there, then run this again. Nothing changed.")
    _gateway_service_blockers(host, plan)
    if plan.running_turns is None and not force_interrupt and not plan.blockers:
        # None is "cannot be read", never 0: stopping the old backend could cut off a reply being written.
        _forceable(plan, "The old backend's running turns cannot be read, so this command cannot prove no reply is "
                         "being written in it. Confirm it is idle, then re-run with --force-interrupt. Nothing changed.",
                   "Cuts off any reply being written on the old backend (its chat activity cannot be read).", False)
    others = [i for i in host.backends()
              if i.supervisor not in _NEVER_TOUCHED and _for_this_home(i, host)
              # a launchd job is listed only while it is loaded: idle or not, launchd may start it
              and (i.running or (i.state or "") in _BOOT_STATES or i.supervisor == "launchd")
              and not (i.pid == item.pid and i.unit == item.unit and i.supervisor == item.supervisor)]
    for other in others:
        what = f"{other.supervisor} {other.unit or ''}".strip() + (f" (pid {other.pid})" if other.pid else "")
        plan.blockers.append(f"Another old backend also serves this home: {what}. Moving one would leave it "
                             f"running beside the gateway as a second session owner; stop and disable it "
                             f"first (or move it instead with --address), then run this again.")
    if rec["supervisor"] in _BY_PID and rec.get("pid") and rec.get("start_time") is None:
        plan.blockers.append(f"The start time of the hand-started backend (pid {rec['pid']}) cannot be read, so "
                             f"this command cannot prove it would stop that process and no other. Stop it by "
                             f"hand, then run this again.")
    if rec["supervisor"] == "systemd" and (rec.get("unit_file_state") or "") not in host.RESTORABLE_UNIT_STATES:
        plan.blockers.append(f"{rec['unit']} is {rec.get('unit_file_state') or 'in an unknown state'} (systemctl "
                             f"is-enabled); a rollback could not put that back exactly, so nothing is changed. "
                             f"Move it by hand with the steps in the docs.")
    if rec["supervisor"] == "scheduled-task" and rec.get("unit_file_state") not in ("enabled", "disabled"):
        plan.blockers.append(f"Whether the task {rec['unit']} is enabled cannot be read (schtasks /Query failed); a "
                             f"rollback could not put that back exactly, so nothing is changed. Run this again, "
                             f"or move it by hand with the steps in the docs.")
    guard = host.old_unit_dropin_path(rec)
    parked = f"{rec['unit_path']}.disabled" if rec["supervisor"] == "launchd" and rec.get("unit_path") else None
    if rec["supervisor"] == "startup-folder" and rec.get("unit_path"):  # checked before the stop, not after it
        from hermes_cli.gateway_migrate_backends_windows import startup_backup
        parked = str(startup_backup(host.home, rec["unit_path"]))
    for target in (guard, parked):
        if target and os.path.lexists(target):
            plan.blockers.append(f"{target} already exists; move it aside before migrating this backend.")
    for name in ("config.yaml", ".env"):
        if (Path(host.home) / name).is_symlink():
            plan.blockers.append(f"{Path(host.home) / name} is a symbolic link: the migration would change the "
                                 f"file it points to, which may be shared. Replace the link with a copy of the "
                                 f"file (or move this home off the shared file), then run this again.")
    if (store := _store_symlinked(host.home)) is not None:
        plan.blockers.append(f"{store}.")
    unit = (plan.gateway or {}).get("unit")
    if unit and host.own_unit() in (unit, f"{unit}.service"):
        plan.blockers.append(f"This command runs inside {host.own_unit()}, which the migration restarts and a "
                             f"rollback stops. Run it from a terminal, or with --detach.")
    for legacy in plan.legacy_units:  # replacing it stops it, and this run with it (an agent's terminal)
        if host.own_unit() == legacy["unit"]:
            plan.blockers.append(f"This command runs inside {legacy['unit']}, which the move stops and replaces, so "
                                 f"it would end the run. Run it from a terminal that is not part of that unit, or "
                                 f"re-run with --detach.")


def _managed_webapp_override(host, plan: BackendPlan) -> Optional[str]:
    """Why the managed overlay would undo the move's ``webapp.*`` writes (the gateway applies it after the
    user config), else None: the old backend would be stopped and the move rolled back every time."""
    from hermes_cli import managed_scope
    if plan.new_host is None or not isinstance(managed_scope.load_managed_config().get("webapp"), dict):
        return None  # no target (the plan already refuses), or no managed webapp setting
    if not (writes := plan.config_writes()):
        return None
    after = host.migrated_webapp_settings(writes)
    got = {"webapp.enabled": after.enabled, "webapp.host": after.host, "webapp.port": after.port,
           "webapp.public_url": after.public_url}
    if not (overridden := [key for key, value in writes.items() if got.get(key) != value]):
        return None
    path = Path(managed_scope.get_managed_dir() or "") / "config.yaml"
    would = (f"serve {format_address(after.host, after.port)}" if after.enabled
             else "stay off" + (f" ({after.reason})" if after.reason else ""))
    return (f"The managed config {path} sets {', '.join(overridden)}, which the gateway applies after this "
            f"home's config.yaml: after the move its Webapp would {would} instead of serving "
            f"{format_address(plan.new_host, plan.new_port)}, so the old backend would be stopped for nothing. "
            f"Have the administrator change that setting, then run this again. Nothing changed.")


#: Unit-file states that start a unit at boot: such a unit is a session owner even when it is down now.
_BOOT_STATES = frozenset({"enabled", "enabled-runtime", "linked", "linked-runtime"})


def _in_gateway_unit(host, m: Optional[dict]) -> Optional[str]:
    unit = ((m or {}).get("gateway") or {}).get("unit")
    own = host.own_unit()
    return own if unit and own in (unit, f"{unit}.service") else None


def _refuse_recovery_here(host, m: dict, args, *, as_json: bool, detached: bool) -> Optional[int]:
    """The rollback of an unfinished run is a change too: refuse it where it must not run (exit with
    instructions, nothing changed); None when it may go ahead."""
    from hermes_cli.gateway_migrate_backends_plan import hermes_command
    restore = f"{hermes_command(host.home, powershell=os.name == 'nt')} gateway migrate --backends --restore"
    if (linked := _symlinked(host.home)) is not None:
        reason = f"an earlier run is unfinished and its rollback restores these files, but {linked}"
        code = EXIT_BLOCKED
    elif (caller := _windows_caller_refused(host)) is not None:
        reason = f"an earlier run is unfinished and its rollback starts the old backend again. {caller}"
        code = EXIT_BLOCKED
    elif (inside := _in_gateway_unit(host, m)) is not None:
        reason = (f"an earlier run is unfinished and its rollback stops the gateway, but this run is inside "
                  f"{inside}; roll it back from a terminal with: {restore}")
        code = EXIT_BLOCKED
    elif getattr(args, "expect", None):
        reason = (f"an earlier run is unfinished (step {m.get('step')}), so the confirmed plan no longer "
                  f"applies; roll it back first with: {restore}")
        code = EXIT_PLAN_CHANGED
    else:
        return None
    if as_json:
        print(json.dumps({"applied": False, "unfinished_run": True, "plan_changed": code == EXIT_PLAN_CHANGED,
                          "message": f"Nothing changed: {reason}."}))
    else:
        print(f"✗ Nothing changed: {reason}.")
    if detached:
        record_refusal(host, mode="apply", reason=reason, exit_code=code)
    return code


def _already_migrated(host, m: dict, *, as_json: bool, dry_run: bool) -> int:
    """A finished migration is the record of this home: a second ``--apply`` never plans over it (the
    retired unit may still be found, a ``static`` one stays listed) and never replaces its backups."""
    from hermes_cli.gateway_migrate_backends_plan import hermes_command
    message = (f"Nothing to migrate: already migrated ({m.get('new_address')} is served by the gateway; the old "
               f"backend {(m.get('old_backend') or {}).get('unit') or ''} is retired). To move it back: "
               f"{hermes_command(host.home, powershell=os.name == 'nt')} gateway migrate --backends --restore")
    if as_json:
        print(json.dumps({"applied": False, "dry_run": dry_run, "nothing_to_do": True, "already_migrated": True,
                          "message": message, "plan": None, "steps": [], "expect_token": None}, indent=2))
    else:
        print(f"✓ {' '.join(message.split())}")
    return EXIT_OK


def _unsupported_here(host, args, *, as_json: bool, detached: bool = False) -> Optional[int]:
    """Exit 6 with the manual steps, before ``--detach`` starts anything, when this host's backend can
    only be moved by hand (Windows, a system unit, Nix, ...): the background run could only refuse, and
    its refusal record would outlive a move done by hand. Read-only, like a dry run; leaves no record.
    A confirmed plan's ``--expect`` token is checked first (exit 8), as a foreground run does."""
    address = parse_address(args.address) if getattr(args, "address", None) else None
    plan = build_plan(host, address=address, keep_webapp=bool(getattr(args, "keep_webapp_address", False)),
                      force_interrupt=bool(getattr(args, "force_interrupt", False)))
    if not plan.unsupported:
        return None
    if (expected := getattr(args, "expect", None)) and plan_token(plan) != expected:
        return _plan_changed(host, plan, expected, as_json=as_json, detached=detached)
    return _plan_exit(plan, dry_run=False, as_json=as_json)


def cmd_apply(host, args) -> int:
    detached = bool(getattr(args, "detached_run", False))
    as_json = bool(getattr(args, "json", False))
    if (problem := unreadable_manifest(host.home)) is not None:
        if detached:
            record_refusal(host, mode="apply", reason=problem, exit_code=EXIT_BLOCKED)
        return _refuse_unreadable(host.home, problem, as_json)
    m = read_manifest(host.home)
    if m is not None and m.get("state") in ("running", "failed"):
        if _in_progress(host, m):
            print(f"✗ A backend migration is running (pid {m.get('pid')}); see --status.")
            if detached:
                record_refusal(host, mode="apply", reason=f"another run is live (pid {m.get('pid')})",
                               exit_code=EXIT_BLOCKED)
            return EXIT_BLOCKED
        if getattr(args, "dry_run", False):
            return _unfinished_dry_run(host, m, as_json)
        if not getattr(args, "detach", False):  # detached: the background run rolls it back
            if (code := _refuse_recovery_here(host, m, args, as_json=as_json, detached=detached)) is not None:
                return code
            return recover_interrupted(host, m)
    if m is not None and m.get("state") == "done" and not getattr(args, "detach", False):
        return _already_migrated(host, m, as_json=as_json, dry_run=bool(getattr(args, "dry_run", False)))
    if getattr(args, "detach", False):
        unfinished = m is not None and m.get("state") in ("running", "failed")  # the background run recovers it
        if not unfinished and (code := _unsupported_here(host, args, as_json=as_json, detached=detached)) is not None:
            return code
        if not unfinished and (non_file := _non_file_config_backend()) is not None:
            print(json.dumps({"detached": False, "mode": "apply", "outcome": "refused", "message": non_file})
                  if as_json else f"✗ {non_file}")
            return EXIT_BLOCKED  # before any background run: it would not inherit this process's backend choice
        return detach(host, args)
    address = parse_address(args.address) if getattr(args, "address", None) else None
    # A background run checks its own cgroup like any other run (build_plan reads /proc/self/cgroup):
    # being started by --detach proves nothing about where it ended up.
    plan = build_plan(host, address=address, keep_webapp=bool(getattr(args, "keep_webapp_address", False)),
                      force_interrupt=bool(getattr(args, "force_interrupt", False)))
    if plan.rec and not plan.unsupported:
        _owner_blockers(host, plan, force_interrupt=bool(getattr(args, "force_interrupt", False)))
    dry_run = bool(getattr(args, "dry_run", False))
    if (expected := getattr(args, "expect", None)) and plan_token(plan) != expected:
        return _plan_changed(host, plan, expected, as_json=as_json, detached=detached)
    if (code := _plan_exit(plan, dry_run=dry_run, as_json=as_json)) is not None:
        if detached and code != EXIT_OK:
            _refuse_detached(host, plan, code)
        return code
    if plan.running_turns is None and getattr(args, "force_interrupt", False) and not as_json:
        # Forced past unknown activity: said before the prompt, never read as idle (JSON has running_turns null).
        print("⚠ The old backend's turn activity could not be read; with --force-interrupt the move goes ahead "
              "and any turn running on it is interrupted.")
    if not _confirm("Migrate this home to the gateway now?", bool(getattr(args, "yes", False))):
        print("Aborted; nothing changed.")
        return EXIT_OK
    print()
    return apply(host, plan, detached=detached, force_interrupt=bool(getattr(args, "force_interrupt", False)))


def cmd_restore(host, args) -> int:
    """``--restore [--detach]``: undo a finished migration (an unfinished run is rolled back instead)."""
    detached = bool(getattr(args, "detached_run", False))
    if (problem := unreadable_manifest(host.home)) is not None:
        if detached:
            record_refusal(host, mode="restore", reason=problem, exit_code=EXIT_BLOCKED)
        return _refuse_unreadable(host.home, problem, bool(getattr(args, "json", False)))
    m = read_manifest(host.home)
    if m is not None and _in_progress(host, m):
        print(f"✗ A backend migration is running (pid {m.get('pid')}); see --status.")
        if detached:
            record_refusal(host, mode="restore", reason=f"another run is live (pid {m.get('pid')})",
                           exit_code=EXIT_BLOCKED)
        return EXIT_BLOCKED
    if getattr(args, "detach", False):
        if (why := _detached_respawn_refused(host, m)) is not None:  # the background run would refuse too
            if getattr(args, "json", False):
                print(json.dumps({"detached": False, "mode": "restore", "outcome": "refused",
                                  "message": f"Nothing changed: {why}."}))
            else:
                print(f"✗ Nothing changed: {why}.")
            return EXIT_BLOCKED
        return detach(host, args, mode="restore")
    if (inside := _in_gateway_unit(host, m)) is not None:
        reason = f"this run is inside {inside}, which the restore stops; run it from a terminal or with --detach"
        print(f"✗ Not restoring: {reason}.")
        if detached:
            record_refusal(host, mode="restore", reason=reason, exit_code=EXIT_BLOCKED)
        return EXIT_BLOCKED
    if m is not None and m.get("state") in ("running", "failed"):
        if (linked := _symlinked(host.home) or _windows_caller_refused(host)) is not None:
            print(f"✗ Nothing changed: {linked}.")
            if detached:
                record_refusal(host, mode="restore", reason=linked, exit_code=EXIT_BLOCKED)
            return EXIT_BLOCKED
        return recover_interrupted(host, m)
    return restore(host, yes=bool(getattr(args, "yes", False)), detached=detached)


def cmd_backends(args) -> None:
    """Dispatch for every ``--backends`` mode beyond the read-only report."""
    from hermes_cli.gateway_migrate_backends_host import SystemHost
    from hermes_constants import get_hermes_home
    if (err := _usage_error(args)) is not None:
        print(f"✗ {err}", file=sys.stderr)
        sys.exit(EXIT_USAGE)
    host = SystemHost(get_hermes_home())
    if getattr(args, "status", False):
        sys.exit(print_status(host, bool(getattr(args, "json", False))))
    from hermes_cli.profiles_run_elsewhere import run_elsewhere_refusal
    if (elsewhere := run_elsewhere_refusal(host.home)) is not None:
        sys.exit(_refuse_runs_elsewhere(elsewhere, args))
    if not getattr(args, "dry_run", False):
        if (store := _store_symlinked(host.home)) is not None:  # before the run lock is made in the folder
            sys.exit(_refuse_store_symlinked(store, args))
        from hermes_cli.gateway_migrate_backends_lock import prune_stale_acks
        prune_stale_acks(host.home)
    if (getattr(args, "restore", False) and not getattr(args, "detach", False)
            and not getattr(args, "detached_run", False) and not manifest_path(host.home).exists()):
        sys.exit(restore(host, yes=True))  # nothing to restore: refused without creating the run lock
    if (refused := _take_run_lock(host, args)) is not None:
        sys.exit(refused)
    if getattr(args, "restore", False):
        sys.exit(cmd_restore(host, args))
    sys.exit(cmd_apply(host, args))


def _refuse_runs_elsewhere(elsewhere: str, args) -> int:
    """Exit 3 for a profile a plugin runs elsewhere, in every form of ``--apply`` and ``--restore``, before
    the home's record is read or its run lock is made. No move, undo or rollback is run or started for it:
    each would write the files, or start the backend, of a home another backend runs."""
    mode = "restore" if getattr(args, "restore", False) else "apply"
    message = f"{elsewhere} Nothing changed."
    if getattr(args, "json", False):
        print(json.dumps({"applied": False, "detached": False, "mode": mode, "outcome": "refused",
                          "error": "profile_runs_elsewhere", "message": message}))
    else:
        print(f"✗ {message}")
    return EXIT_BLOCKED


def _refuse_store_symlinked(reason: str, args) -> int:
    """Exit 3 before anything is read from or written to a linked migration record (no refusal record either:
    it would be written through the link)."""
    mode = "restore" if getattr(args, "restore", False) else "apply"
    message = f"Nothing changed: {reason}."
    if getattr(args, "json", False):
        print(json.dumps({"applied": False, "detached": False, "mode": mode, "outcome": "refused",
                          "error": "store_symlinked", "message": message}))
    else:
        print(f"✗ {message}")
    return EXIT_BLOCKED


def _take_run_lock(host, args) -> Optional[int]:
    """Hold this home's run lock before any run that may change it reads its state (see the lock module).

    ``--dry-run`` and a ``--detach`` caller take none (the background run takes it and reports back)."""
    from hermes_cli import gateway_migrate_backends_lock as run_lock
    if getattr(args, "dry_run", False) or getattr(args, "detach", False):
        return None
    locked = run_lock.acquire(host.home)
    if (token := getattr(args, "detached_ack", None)):
        run_lock.write_ack(host.home, token, locked=locked)
    if locked:
        return None
    # No refusal record here: the run holding the lock owns --status.
    run_lock.print_busy(host.home, as_json=bool(getattr(args, "json", False)),
                        mode="restore" if getattr(args, "restore", False) else "apply")
    return EXIT_BLOCKED


__all__ = ["EXIT_UNSUPPORTED", "cmd_backends", "manual_steps", "status_payload"]
