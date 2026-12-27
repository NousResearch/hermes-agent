"""Processes and ports a rig owns: spawn with a record, stop root-first, never touch others.

Every process the rig starts runs in its own session (so its pid is its process-group id) and
carries ``DESKTOP_RIG_RUN=<run id>`` in its environment. ``stop`` only signals pids that are
either a recorded root whose start time still matches, or a live process whose environment
carries this run's tag: nothing is ever found by argv substring, and the user's own gateway
(which has no tag) is out of reach by construction.
"""

from __future__ import annotations

import os
import random
import signal
import socket
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

RUN_TAG_VAR = "DESKTOP_RIG_RUN"


@dataclass(frozen=True)
class ProcRecord:
    name: str
    pid: int
    start_ticks: int
    log: str

    def as_dict(self) -> dict:
        return asdict(self)


def start_ticks(pid: int) -> int | None:
    """Kernel start time of *pid* (``/proc/<pid>/stat`` field 22), or None once it is gone."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8-sig")
    except OSError:
        return None
    fields = stat.rsplit(")", 1)[1].split()
    if fields[0] == "Z":
        return None
    return int(fields[19])


def is_alive(record: ProcRecord) -> bool:
    """The recorded process, not a later one that reused its pid."""
    return start_ticks(record.pid) == record.start_ticks


def spawn(name: str, argv: list[str], *, env: dict, cwd: Path, log: Path) -> ProcRecord:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab") as out:
        proc = subprocess.Popen(argv, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=out,
                                stderr=subprocess.STDOUT, start_new_session=True)
    ticks = start_ticks(proc.pid)
    if ticks is None:
        raise RuntimeError(f"{name} exited at once; see {log}")
    return ProcRecord(name, proc.pid, ticks, str(log))


def tagged_pids(run_id: str) -> list[int]:
    """Live pids whose environment carries this run's tag (children the rig did not spawn
    directly, e.g. the backend an Electron leg starts in its own session)."""
    needle = f"{RUN_TAG_VAR}={run_id}".encode() + b"\0"
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            environ = (entry / "environ").read_bytes()
        except OSError:
            continue
        if needle in environ and start_ticks(int(entry.name)) is not None:
            found.append(int(entry.name))
    return found


def _signal(pid: int, sig: int) -> None:
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        pass


def _wait_gone(pids: list[int], timeout: float) -> list[int]:
    deadline = time.monotonic() + timeout
    live = pids
    while live and time.monotonic() < deadline:
        time.sleep(0.1)
        live = [pid for pid in live if start_ticks(pid) is not None]
    return live


def stop_root_first(record: ProcRecord, run_id: str, grace: float = 8.0) -> None:
    """SIGTERM the root alone and let it reap its own tree, then sweep tagged survivors.

    Chromium's browser process treats the death of its zygote/GPU children as fatal
    ("GPU process isn't usable. Goodbye.", a SIGTRAP core dump), so a children-first
    sweep turns an ordinary shutdown into a crash; this is the order PR #105394 gave the
    desktop hang-repro harness.
    """
    if is_alive(record):
        _signal(record.pid, signal.SIGTERM)
        if _wait_gone([record.pid], grace):
            _signal(record.pid, signal.SIGKILL)  # windows-footgun: ok - Linux-only tool (/proc)
            _wait_gone([record.pid], 3.0)
    # Only now the group members the root failed to reap: they are orphans, so signalling
    # them cannot read as a crashed child to a live browser.
    strays = [pid for pid in tagged_pids(run_id) if _pgid(pid) == record.pid]
    for pid in strays:
        _signal(pid, signal.SIGTERM)
    for pid in _wait_gone(strays, 3.0):
        _signal(pid, signal.SIGKILL)  # windows-footgun: ok - Linux-only tool (/proc)


def _pgid(pid: int) -> int | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8-sig")
    except OSError:
        return None
    return int(stat.rsplit(")", 1)[1].split()[2])


def sweep_tagged(run_id: str, grace: float = 5.0) -> list[int]:
    """Stop every process still tagged with this run: TERM, wait, then KILL. Returns the pids."""
    pids = tagged_pids(run_id)
    for pid in pids:
        _signal(pid, signal.SIGTERM)
    for pid in _wait_gone(pids, grace):
        _signal(pid, signal.SIGKILL)  # windows-footgun: ok - Linux-only tool (/proc)
    _wait_gone(pids, 3.0)
    return pids


def port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        # What a server binding this port would see: TIME_WAIT leftovers do not block a listener
        # that sets SO_REUSEADDR (uvicorn, Vite and Chromium all do); a live listener still does.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def allocate_ports(count: int, taken: set[int], *, low: int = 20000, high: int = 45000) -> list[int]:
    """*count* distinct loopback ports that bind right now and are not in *taken*
    (ports other live rigs recorded but may not have bound yet)."""
    chosen: list[int] = []
    port = random.randrange(low, high)
    for _ in range(high - low):
        port = low if port >= high else port + 1
        if port in taken or port in chosen or not port_is_free(port):
            continue
        chosen.append(port)
        if len(chosen) == count:
            return chosen
    raise RuntimeError(f"no {count} free loopback ports in {low}-{high}")


def wait_ports_free(ports: list[int], timeout: float = 15.0) -> list[int]:
    deadline = time.monotonic() + timeout
    busy = ports
    while busy and time.monotonic() < deadline:
        busy = [port for port in busy if not port_is_free(port)]
        if busy:
            time.sleep(0.2)
    return busy
