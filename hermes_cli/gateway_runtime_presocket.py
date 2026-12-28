"""Gateways older than the control socket (releases up to v2026.8.19) and the LaunchAgent that keeps one up.

Such a gateway holds its home's runtime lock and answers nothing. That reads as a start in progress, so every
client waited out its deadline for a socket that never comes. ``gateway_runtime`` asks here whether a silent
owner is one of these, and ``gateway_runtime_replace`` whether it may be stopped.

A module of its own: a gateway that keeps running through an in-place update imports ``gateway_runtime`` anew
beside the older ``gateway_runtime_replace`` and ``gateway_runtime_service`` it already holds, so a name added
to those is missing there. What :func:`presocket_owner` takes from others, they have had since v1.0.0.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

# The releases that open the control socket but put no ``pidns`` in their lock record: v2026.8.27 to v0.23.1.
_SOCKET_WITHOUT_PIDNS = (0, 20, 6), (0, 23, 2)


def _predates_socket(record: dict, status: dict) -> bool:
    """Whether the gateway that wrote its lock *record* is too old to have a control socket.

    Every release writes that record whole: without ``hermes_home`` before v2026.7.30, with ``pidns`` since
    v0.23.2. In between only *status* can tell, and a gateway keeps the fields it does not know there: after
    a newer one ran on this home, ``session_store`` proves nothing. ``code_version`` does, because each
    release in between that has the socket writes its own.
    """
    if "hermes_home" not in record or "pidns" in record:
        return "pidns" not in record
    version = re.match(r"v?(\d+)\.(\d+)\.(\d+)", str(status.get("code_version") or ""))
    if version is None:
        return "session_store" not in status
    first, end = _SOCKET_WITHOUT_PIDNS
    return not first <= tuple(map(int, version.groups())) < end


def _updated_on_disk(record: dict) -> bool:
    """Whether the checkout the gateway was started from has been updated in place since, so that starting it
    again brings a release with a control socket. False when *record* does not name that checkout."""
    entry = Path(str((record.get("argv") or [""])[0]))
    return entry.name == "main.py" and (entry.parent.parent / "gateway" / "control_socket.py").exists()


def presocket_owner(home: Path) -> dict | None:
    """The ``identify`` facts of a gateway older than the control socket that holds *home*'s runtime lock,
    else None.

    Its own records tell it from a start in progress: it finished booting, which a gateway with a socket does
    only after opening it, and its release has none (:func:`_predates_socket`; a current gateway still booting
    over the record of one that died also reads as ``running``).
    """
    from gateway.status import (
        _pid_from_record, _read_gateway_lock_record, _read_pid_record, get_process_start_time, get_running_pid,
        read_runtime_status,
    )
    status = read_runtime_status(home / "gateway_state.json") or {}
    if status.get("gateway_state") not in {"running", "degraded"}:
        return None
    pid = get_running_pid(home / "gateway.pid", cleanup_stale=False)
    if pid is None or pid != _pid_from_record(status):
        return None  # a leftover record: another gateway, still booting, holds the lock
    record = _read_gateway_lock_record(home / "gateway.lock") or _read_pid_record(home / "gateway.pid")
    if not record or not _predates_socket(record, status):
        return None
    return {"kind": status.get("kind"), "pid": pid, "start_time": get_process_start_time(pid),
            "hermes_home": str(home), "presocket": True, "updated": _updated_on_disk(record)}


def presocket_refusal(home: Path, owner: dict, *, deadline: float) -> str | None:
    """Why *owner* (:func:`presocket_owner`) keeps running: a ``gateway_runtime_replace.REFUSAL_DETAIL`` code,
    or None when stopping it leaves *home* to a gateway of this version. Raises ``RuntimeStartError`` when its
    installed service would refuse this version."""
    from hermes_cli.gateway_runtime_multiplex import implied_host_root
    from hermes_cli.gateway_runtime_service import RuntimeStartError, discover_existing_gateway_service
    if implied_host_root(home) is not None:
        # The root's gateway settles whom it serves when it starts, so it would not take this agent over.
        return "owner_not_folded"
    try:
        service = discover_existing_gateway_service(home, deadline=deadline)
        older = service is not None and service.older
    except RuntimeStartError as exc:
        # Also what an older installer's unit or task gets that this version does not recognise as its own.
        if exc.reason != "service_identity_unverified" or owner["updated"]:
            raise
        older = True
    return "owner_service_older" if older and not owner["updated"] else None


class OlderLaunchdJob(ValueError):
    """The job is the one installers before v2026.8.31 wrote for this home: ``gateway run --replace`` with
    no ``HERMES_SUPERVISED_CHILD``. It runs at login and brings back the older gateway, so it is neither
    started nor a reason to refuse this home (like ``LogonOnlyTask`` on Windows)."""

    check = "the job is an older installer's"


def _launchd_label(home: Path) -> str:
    from hermes_cli.gateway_runtime_service import service_suffix
    suffix = service_suffix(home)
    return f"ai.hermes.gateway{'-' + suffix if suffix else ''}"


def older_launchd_job(home: Path, *, deadline: float) -> tuple[str, int | None] | None:
    """The launchd target of *home*'s loaded job and the process it runs, when it is an :class:`OlderLaunchdJob`.
    Judged by what launchd loaded: the plist on disk may be gone or newer."""
    if sys.platform != "darwin":
        return None
    import pwd
    from hermes_cli.gateway_launchd_runtime import _budget, _launchctl
    from hermes_cli.gateway_runtime_service_identity import verify_launchd_loaded
    uid = os.getuid()  # windows-footgun: ok — macOS only
    for domain in ("gui", "user"):
        target = f"{domain}/{uid}/{_launchd_label(home)}"
        shown = _launchctl("print", target, timeout=_budget(deadline, 10))
        if shown is None or shown.returncode:
            continue
        try:
            verify_launchd_loaded(shown.stdout, home, uid=uid, username=pwd.getpwuid(uid).pw_name)
        except OlderLaunchdJob:
            pid = re.search(r"^\tpid = (\d+)$", shown.stdout, re.MULTILINE)
            return target, int(pid[1]) if pid else None
        except ValueError:
            continue  # any other job is discovery's to judge
    return None


def unload_launchd_job(job: tuple[str, int | None] | None, owner: int | None = None, *, deadline: float) -> bool:
    """Boot out the :func:`older_launchd_job`, if any, as ``hermes gateway stop`` does. Its KeepAlive brings
    the older gateway back (since v2026.6.5 after a clean exit too), and ``--replace`` makes that one kill the
    gateway started in its place. The plist stays. True when launchd has thereby signalled *owner*: the job's
    process, or its child behind the stderr-timestamp wrapper, in the process group that process leads."""
    if job is None:
        return False
    from hermes_cli.gateway_launchd_runtime import _budget, _launchctl
    target, leader = job
    of_job = owner is not None and os.getpgid(owner) == leader
    done = _launchctl("bootout", target, timeout=_budget(deadline, 10))
    return of_job and done is not None and done.returncode in {0, 36}  # 36: its process is still exiting


def unload_login_job(home: Path, *, deadline: float) -> None:
    """Unload the :func:`older_launchd_job` that *home*'s LaunchAgent brought up at login, before a gateway is
    started here: the older one may still be booting, with no lock yet, and would replace the new one. A home
    without that plist is not asked about."""
    if sys.platform != "darwin":
        return
    import pwd
    account_home = Path(pwd.getpwuid(os.getuid()).pw_dir)  # windows-footgun: ok — macOS only
    if (account_home / "Library/LaunchAgents" / f"{_launchd_label(home)}.plist").exists():
        unload_launchd_job(older_launchd_job(home, deadline=deadline), deadline=deadline)
