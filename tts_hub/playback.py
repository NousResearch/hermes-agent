"""One audio at a time across processes: OS file lock for queueing, state file for control.

The lock is held while ffplay runs; a second speaker waits (sequential playback). ``stop``
kills the recorded child (image-name verified, never argv-guessed); urgent speakers stop the
current audio first, then acquire the just-freed lock. Locks die with the owning process, so
a crashed speaker never wedges playback.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

STATE_FILENAME = "playback_state.json"
LOCK_FILENAME = "playback.lock"
_PLAYBACK_POLL_SECONDS = 0.05


class LockTimeout(RuntimeError):
    pass


class PlaybackLock:
    """Cross-process exclusive lock. Windows: msvcrt region lock; POSIX: fcntl."""

    def __init__(self, home_dir: Path) -> None:
        self.path = Path(home_dir) / LOCK_FILENAME
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = None

    def acquire(self, timeout: float = 300.0) -> bool:
        self._handle = open(self.path, "a+b")
        deadline = time.monotonic() + timeout
        while True:
            try:
                self._lock_region()
                return True
            except OSError:
                if time.monotonic() >= deadline:
                    self._handle.close()
                    self._handle = None
                    return False
                time.sleep(_PLAYBACK_POLL_SECONDS)

    def release(self) -> None:
        if self._handle is None:
            return
        try:
            self._unlock_region()
        finally:
            self._handle.close()
            self._handle = None

    def _lock_region(self) -> None:
        if os.name == "nt":
            import msvcrt

            self._handle.seek(0)
            msvcrt.locking(self._handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock_region(self) -> None:
        if os.name == "nt":
            import msvcrt

            self._handle.seek(0)
            try:
                msvcrt.locking(self._handle.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        else:
            import fcntl

            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)


@dataclasses.dataclass(frozen=True)
class PlaybackState:
    owner_pid: int
    child_pid: int
    audio_path: str
    urgent: bool
    started_unix: float

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def write_state(home_dir: Path, state: PlaybackState) -> None:
    path = Path(home_dir) / STATE_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state.to_dict(), ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_state(home_dir: Path) -> Optional[PlaybackState]:
    path = Path(home_dir) / STATE_FILENAME
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return PlaybackState(**raw)
    except (json.JSONDecodeError, TypeError, KeyError):
        return None


def clear_state(home_dir: Path) -> None:
    (Path(home_dir) / STATE_FILENAME).unlink(missing_ok=True)


def find_media_tool(tool: str) -> Optional[str]:
    """ffplay/ffmpeg from Hermes' bundled ffmpeg dir first, then PATH."""
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", ""))
        / "hermes/tools/ffmpeg-9.0.1-win32-x64/bin",
        Path(os.environ.get("ProgramFiles", "")) / "ffmpeg/bin",
    ]
    for directory in candidates:
        exe = directory / f"{tool}.exe"
        if exe.is_file():
            return str(exe)
    from shutil import which

    return which(tool)


def process_image_name(pid: int) -> Optional[str]:
    """Image file name of a pid, or None when gone — identity check before kill/suspend."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return None
        try:
            buf = ctypes.create_unicode_buffer(1024)
            size = wintypes.DWORD(len(buf))
            if not psapi.GetModuleFileNameExW(handle, None, buf, size):
                return None
            return Path(buf.value).name.lower()
        finally:
            kernel32.CloseHandle(handle)
    try:
        with open(f"/proc/{pid}/comm", encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return None


def _child_matches(state: PlaybackState, expected: str) -> bool:
    name = process_image_name(state.child_pid)
    return bool(name) and name.lower() in (expected, f"{expected}.exe")


def stop_current(home_dir: Path) -> bool:
    """Kill the recorded player (ffplay) if it is alive. Returns True when something stopped."""
    state = read_state(home_dir)
    if state is None or not _child_matches(state, "ffplay"):
        return False
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/PID", str(state.child_pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=10,
        )
    else:
        import signal

        try:
            os.kill(state.child_pid, signal.SIGKILL)
        except ProcessLookupError:
            return False
    return True


def _suspend_or_resume(pid: int, suspend: bool) -> bool:
    if os.name == "nt":
        import ctypes

        ntdll = ctypes.WinDLL("ntdll")
        method = ntdll.NtSuspendProcess if suspend else ntdll.NtResumeProcess
        PROCESS_SUSPEND_RESUME = 0x0800
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(PROCESS_SUSPEND_RESUME, False, pid)
        if not handle:
            return False
        try:
            return method(handle) == 0
        finally:
            kernel32.CloseHandle(handle)
    import signal

    try:
        os.kill(pid, signal.SIGSTOP if suspend else signal.SIGCONT)
        return True
    except ProcessLookupError:
        return False


def pause_current(home_dir: Path) -> bool:
    state = read_state(home_dir)
    return bool(
        state
        and _child_matches(state, "ffplay")
        and _suspend_or_resume(state.child_pid, True)
    )


def resume_current(home_dir: Path) -> bool:
    state = read_state(home_dir)
    return bool(
        state
        and _child_matches(state, "ffplay")
        and _suspend_or_resume(state.child_pid, False)
    )


def play_audio(
    audio_path: Path,
    *,
    home_dir: Path,
    volume_db: float,
    ffplay_path: str,
    urgent: bool = False,
    owner_pid: Optional[int] = None,
) -> None:
    """Play one file under the global lock. Urgent speakers stop the current audio first."""
    lock = PlaybackLock(home_dir)
    if urgent:
        stop_current(home_dir)
    if not lock.acquire(timeout=600.0):
        raise LockTimeout("playback lock busy")
    try:
        player = ffplay_path or find_media_tool("ffplay")
        if not player:
            raise RuntimeError(
                "ffplay not found; set tts-hub config playback.ffplay_path"
            )
        child = subprocess.Popen(
            [
                player,
                "-nodisp",
                "-autoexit",
                "-loglevel",
                "quiet",
                "-af",
                f"volume={volume_db}dB",
                str(audio_path),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        write_state(
            home_dir,
            PlaybackState(
                owner_pid=owner_pid or os.getpid(),
                child_pid=child.pid,
                audio_path=str(audio_path),
                urgent=urgent,
                started_unix=time.time(),
            ),
        )
        # playback runs until the audio ends; the wait is unbounded by design and interrupted
        # externally via stop_current()/urgent, which kill the child.
        child.wait()  # health: allow HX006 -- audio length is unknown up front; stop/urgent interrupt externally
    finally:
        clear_state(home_dir)
        lock.release()
