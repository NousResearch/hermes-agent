"""Same-user control of a single acceptor generation. No service restart fallback."""

import asyncio
from contextlib import suppress
import json
import os
from pathlib import Path
import tempfile

_OWNER_MARKER = ".webapp-isolated-owner.json"


def _read_owner_marker(path: Path) -> dict | None:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    with suppress(OSError, ValueError, TypeError):
        fd = os.open(path, flags)
        with os.fdopen(fd, "r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    return None


def mark_isolated_owner(home: Path) -> tuple[Path, int, int]:
    """Persist this gateway incarnation's isolated mode so offline updates stay fail-closed."""
    from gateway.status import get_process_start_time

    pid = os.getpid()
    ct = get_process_start_time(pid)
    if ct is None:
        raise RuntimeError("Cannot read process start time for isolated listener marker")
    home.mkdir(parents=True, exist_ok=True)
    path = home / _OWNER_MARKER
    fd, tmp = tempfile.mkstemp(prefix=f"{_OWNER_MARKER}.", suffix=".tmp", dir=home)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"pid": pid, "ct": ct}, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp)
        raise
    return path, pid, ct


def clear_isolated_owner(marker: tuple[Path, int, int] | None) -> None:
    if marker is None:
        return
    path, pid, ct = marker
    data = _read_owner_marker(path)
    if data is not None and data.get("pid") == pid and data.get("ct") == ct:
        with suppress(OSError):
            path.unlink()


def has_isolated_owner_marker(home: Path, pid: int) -> bool:
    from gateway.status import get_process_start_time

    data = _read_owner_marker(home / _OWNER_MARKER)
    if data is None or data.get("pid") != pid:
        return False
    ct = data.get("ct")
    actual = get_process_start_time(pid)
    return ct is not None and actual is not None and ct == actual


def listener_identity(runner) -> dict:
    acceptor = getattr(getattr(runner, "session_api", None), "acceptor", None)
    return {"listener_pid": acceptor.pid} if acceptor is not None else {}


def replace_listener_verb(runner, loop):
    async def replace(params):
        descriptor = runner.session_runtime_descriptor
        if (not descriptor.get("instance_id") or params.get("instance_id") != descriptor["instance_id"]
                or descriptor.get("state") != "ready" or getattr(runner, "_draining", False)
                or getattr(runner, "_restart_requested", False)):
            raise RuntimeError("Gateway changed or is not accepting a listener replacement")
        expected = params.get("listener_pid")
        if type(expected) is not int or expected <= 0 or runner.session_api.acceptor is None:
            raise RuntimeError("No running isolated listener")
        pid = await runner.session_api.acceptor.replace(expected)
        return {"pid": os.getpid(), "instance_id": descriptor["instance_id"], "listener_pid": pid}

    def handler(params, _peer):
        # The control executor cannot run a second event loop over the live owner's sockets.
        return asyncio.run_coroutine_threadsafe(replace(params), loop).result(timeout=8)

    return handler
