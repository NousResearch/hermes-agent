"""Playback serialization: one audio at a time across processes, state file integrity."""

import subprocess
import sys
import time
from pathlib import Path

from tts_hub.playback import PlaybackLock, PlaybackState, read_state, write_state


class TestPlaybackLock:
    def test_acquire_release_reacquire(self, hub_home):
        lock = PlaybackLock(hub_home)
        lock.acquire(timeout=2.0)
        lock.release()
        lock2 = PlaybackLock(hub_home)
        assert lock2.acquire(timeout=2.0)
        lock2.release()

    def test_timeout_when_held_elsewhere(self, hub_home):
        holder = PlaybackLock(hub_home)
        holder.acquire(timeout=2.0)
        try:
            waiter = PlaybackLock(hub_home)
            assert waiter.acquire(timeout=0.3) is False
        finally:
            holder.release()

    def test_lock_released_when_owner_process_dies(self, hub_home):
        """A crashed owner must not wedge playback forever: OS releases the file lock."""
        repo = Path(__file__).resolve().parents[2]
        p = subprocess.Popen(
            [
                sys.executable,
                "-c",
                f"import sys; sys.path.insert(0, r'{repo}'); "
                "from tts_hub.playback import PlaybackLock; "
                f"l = PlaybackLock(r'{hub_home}'); l.acquire(timeout=2); print('held', flush=True); "
                "import os; os._exit(9)",
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        assert p.stdout.readline().strip() == "held"
        # acquire() polls internally; it succeeds the moment the dead owner's lock is freed
        waiter = PlaybackLock(hub_home)
        assert waiter.acquire(timeout=5.0), "lock must be free after owner death"
        waiter.release()


class TestStateFile:
    def test_roundtrip(self, hub_home):
        st = PlaybackState(
            owner_pid=1,
            child_pid=2,
            audio_path="x.mp3",
            urgent=False,
            started_unix=time.time(),
        )
        write_state(hub_home, st)
        assert read_state(hub_home).owner_pid == 1
        assert read_state(hub_home).child_pid == 2

    def test_missing_state(self, hub_home):
        assert read_state(hub_home) is None
