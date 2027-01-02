"""Swarm runs on disk: one folder per run under ``<hermes home>/swarm``.

``run.json`` is what was asked (script, arguments, folder); ``state.json`` how it stands; ``journal.jsonl`` the
record of its steps; ``results/`` one file per step; ``output.txt`` what the script printed; ``summary.md`` the
short report. The worker process holds ``lock`` while it lives, so a crash is seen as a run that says ``running``
with nobody holding its lock.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from hermes_constants import get_hermes_home, profile_cli_selector

LIVE = frozenset({"starting", "running"})
START_TIMEOUT_S = 60.0


class RunNotFound(LookupError):
    """No run has this id."""


@dataclass(frozen=True)
class Run:
    folder: Path

    @property
    def id(self) -> str:
        return self.folder.name

    @property
    def results(self) -> Path:
        return self.folder / "results"

    def _read(self, name: str) -> dict[str, Any]:
        return json.loads((self.folder / name).read_text(encoding="utf-8-sig"))

    def _write(self, name: str, value: dict[str, Any]) -> None:
        from utils.files import atomic_json_write
        atomic_json_write(self.folder / name, value)

    @property
    def request(self) -> dict[str, Any]:
        return self._read("run.json")

    def state(self) -> dict[str, Any]:
        """``state.json``, with a live state nobody holds the lock for read as ``crashed``."""
        recorded = self._read("state.json")
        # A starting worker is left alone: probing the lock could make it fail to take it.
        if _should_hold_lock(recorded) and (lock := self.lock()) is not None:
            os.close(lock)
            recorded = self._read("state.json")  # it may have ended between the two reads
            if _should_hold_lock(recorded):
                recorded["state"] = "crashed"
        return recorded

    def set_state(self, state: str, **fields: Any) -> None:
        self._write("state.json", {"state": state, "at": time.time(), **fields})

    def lock(self) -> Optional[int]:
        """The run's lock as an open descriptor, or None while its worker holds it. The OS frees it on death."""
        from pm.filesystem import lock_fd
        descriptor = os.open(self.folder / "lock", os.O_RDWR | os.O_CREAT, 0o600)
        if lock_fd(descriptor, wait=False):
            return descriptor
        os.close(descriptor)
        return None

    @property
    def stop_file(self) -> Path:
        return self.folder / "stop"


def _should_hold_lock(recorded: dict[str, Any]) -> bool:
    return recorded["state"] == "running" or (
        recorded["state"] == "starting" and time.time() - recorded["at"] > START_TIMEOUT_S)


def command(*words: str) -> str:
    """A ``hermes swarm`` command to show the user. It names this profile when a bare one could reach another."""
    return " ".join([f"hermes {profile_cli_selector()}swarm", *words])


def _root() -> Path:
    return get_hermes_home() / "swarm"


def create(script: Path, args: list[str], cwd: str) -> Run:
    from agent.swarm.host import approval_limits, starting_platform
    name = re.sub(r"[^\w-]+", "-", script.stem).strip("-")[:30] or "swarm"
    folder = _root() / f"{name}-{secrets.token_hex(3)}"
    folder.mkdir(parents=True, mode=0o700)
    run = Run(folder)
    run.results.mkdir()
    run._write("run.json", {"script": str(script), "args": args, "cwd": cwd, "created": time.time(),
                            "platform": starting_platform(os.environ),
                            "approval_limits": approval_limits(os.environ)})
    run.set_state("starting")
    return run


def find(run_id: str) -> Run:
    folder = _root() / run_id
    if not re.fullmatch(r"[\w-]+", run_id) or not (folder / "run.json").is_file():
        raise RunNotFound(run_id)
    return Run(folder)


def newest(limit: int = 20) -> list[Run]:
    folders = [f for f in _root().glob("*") if (f / "state.json").is_file()] if _root().is_dir() else []
    return [Run(f) for f in sorted(folders, key=lambda f: f.stat().st_ctime, reverse=True)[:limit]]


def clear_results(run: Run) -> None:
    """Every attempt writes the folder afresh: replayed steps put their files back."""
    shutil.rmtree(run.results, ignore_errors=True)
    run.results.mkdir(exist_ok=True)
