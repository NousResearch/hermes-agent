"""Gateways older than the control socket (releases up to v2026.8.19) and the LaunchAgent that keeps one up.

Such a gateway holds its home's runtime lock and answers nothing. That reads as a start in progress, so every
client waited out its deadline for a socket that never comes. ``gateway_runtime`` asks here whether a silent
owner is one of these, and ``gateway_runtime_replace`` what the user can do about it.

A module of its own: a gateway that keeps running through an in-place update imports ``gateway_runtime`` anew
beside the older ``gateway_runtime_replace`` it already holds, so a name added to that one is missing there.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path


def presocket_owner(home: Path) -> dict | None:
    """The ``identify`` facts of a gateway older than the control socket that holds *home*'s runtime lock, else None.

    Its own records tell it from a start in progress: the live lock holder says it finished booting, which a
    gateway with a socket says only after opening it, and its lock record has no ``pidns``, which every release
    since v0.23.2 writes (a current gateway booting over a dead one's status also reads as ``running``).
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
    if not record or "pidns" in record:
        return None
    # Its checkout may have been updated in place since: starting it again then brings a current release.
    entry = Path(str((record.get("argv") or [""])[0]))
    updated = entry.name == "main.py" and (entry.parent.parent / "gateway" / "control_socket.py").exists()
    return {"kind": status.get("kind"), "pid": pid, "start_time": get_process_start_time(pid),
            "hermes_home": str(home), "presocket": True, "updated": updated}


def presocket_refusal(home: Path, owner: dict, *, deadline: float) -> str:
    """The ``gateway_runtime_replace.REFUSAL_DETAIL`` code that names what makes way for a gateway of this version.
    *owner* (:func:`presocket_owner`) is never stopped here: what it runs cannot be seen from outside."""
    from hermes_cli.gateway_runtime_multiplex import implied_host_root
    from hermes_cli.gateway_runtime_service import RuntimeStartError, discover_existing_gateway_service
    if implied_host_root(home) is not None:
        return "owner_not_folded"  # the root's gateway settles whom it serves when it starts
    try:
        service = discover_existing_gateway_service(home, deadline=deadline)
        older = (service is not None and service.older) or older_launchd_job(home, deadline=deadline) is not None
    except RuntimeStartError as exc:
        older = exc.reason == "service_identity_unverified"  # one that this version does not recognise
    except TimeoutError:
        older = False
    return "owner_service_older" if older and not owner["updated"] else "owner_presocket"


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
    process, or its child behind the stderr-timestamp wrapper, in the process group that process leads. Raises
    ``RuntimeStartError`` when launchd still has the job: it would kill a gateway started now."""
    if job is None:
        return False
    from hermes_cli.gateway_launchd_runtime import _budget, _launchctl
    target, leader = job
    of_job = owner is not None and os.getpgid(owner) == leader
    done = _launchctl("bootout", target, timeout=_budget(deadline, 10))
    if done is not None and done.returncode in {0, 36}:  # 36: its process is still exiting
        return of_job
    shown = _launchctl("print", target, timeout=_budget(deadline, 10))
    if shown is None or shown.returncode == 0:
        from hermes_cli.gateway_runtime_replace import REFUSAL_DETAIL
        from hermes_cli.gateway_runtime_service import RuntimeStartError
        raise RuntimeStartError("runtime_protocol", "incompatible", detail=REFUSAL_DETAIL.get("owner_service_older"))
    return False


def unload_login_job(home: Path, *, deadline: float) -> None:
    """Unload the :func:`older_launchd_job` that *home*'s LaunchAgent brought up at login, before a gateway is
    started here: the older one may still be booting, with no lock yet, and would replace the new one."""
    unload_launchd_job(older_launchd_job(home, deadline=deadline), deadline=deadline)
