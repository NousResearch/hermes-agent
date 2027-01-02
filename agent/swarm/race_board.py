"""The scoreboard of a score race: one JSON file, rewritten after every event, readable by anyone.

The same record feeds the live terminal output, ``hermes swarm race --board`` and the short note each
new agent gets about what was tried.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from hermes_cli._subprocess_compat import pid_exists_stdlib, process_start_time_stdlib
from hermes_constants import get_hermes_home
from utils.files import atomic_json_write

WORKING = "working"
NEW_BEST = "new best"
NOT_BETTER = "not better"
NOT_CONFIRMED = "not confirmed"
NO_SCORE = "no score"
CRASHED = "crashed"
REJECTED = "rejected"
UNCHANGED = "no change"
CUT_OFF = "cut off"

_NOTE_CHARS = 160
_TOLD_ATTEMPTS = 30


@dataclass
class Attempt:
    n: int
    lane: int
    round: int
    base: int  # the attempt it started from; 0 is the user's starting commit
    branch: str = ""
    status: str = WORKING
    readings: list[float] = field(default_factory=list)
    note: str = ""  # what the agent says it tried; never used to decide anything
    reason: str = ""  # why Hermes did not keep it
    commit: str = ""
    child_id: str = ""


@dataclass
class Board:
    id: str
    goal: str
    command: str
    direction: str
    lanes: int
    rounds: int
    patience: int
    target: float | None
    repo: str
    start_commit: str
    protected: list[str]
    best_branch: str
    start_readings: list[float] = field(default_factory=list)
    best: int = 0
    attempts: list[Attempt] = field(default_factory=list)
    stopped: str = ""
    pid: int = field(default_factory=os.getpid)
    pid_started: int | None = field(default_factory=lambda: process_start_time_stdlib(os.getpid()))
    updated: float = 0.0

    def __post_init__(self) -> None:
        self._write = threading.Lock()

    def save(self) -> None:
        with self._write:
            self.updated = time.time()
            path = board_path(self.id)
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json_write(path, asdict(self))

    @classmethod
    def load(cls, race_id: str = "") -> Board:
        """The named race, or the newest one. Raises ``FileNotFoundError`` when there is none."""
        if race_id:
            path = board_path(Path(race_id).name)
        else:
            path = max(boards_dir().glob("*.json"), key=lambda p: p.stat().st_mtime, default=board_path("none"))
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        data["attempts"] = [Attempt(**row) for row in data["attempts"]]
        return cls(**data)

    def attempt(self, n: int) -> Attempt:
        return self.attempts[n - 1]

    @property
    def best_readings(self) -> list[float]:
        return self.attempt(self.best).readings if self.best else self.start_readings

    @property
    def alive(self) -> bool:
        return (not self.stopped and pid_exists_stdlib(self.pid)
                and process_start_time_stdlib(self.pid) == self.pid_started)

    def render(self) -> str:
        """The whole scoreboard as plain text."""
        done = sum(1 for a in self.attempts if a.status != WORKING)
        state = f"Stopped: {self.stopped}" if self.stopped else (
            "Running" if self.alive else "Stopped: the process running it is gone")
        lines = [
            f"Race {self.id}: {self.goal}",
            f"Score: {self.command} ({DIRECTION_TEXT[self.direction]})",
            f"{state}. {done} of {self.lanes * self.rounds} attempts done.",
            f"Start: {show(self.start_readings)}",
            (f"Best:  {show(self.best_readings)} from attempt #{self.best}, branch {self.best_branch}"
             if self.best else "Best:  nothing beat the starting point yet"),
        ]
        if self.attempts:
            rows = [("#", "lane", "from", "result", "score", "branch", "what was tried")]
            rows += [(str(a.n), str(a.lane), f"#{a.base}" if a.base else "start", a.status, show(a.readings),
                      a.branch or "-", told(a)) for a in self.attempts]
            widths = [max(len(row[i]) for row in rows) for i in range(6)]
            lines += ["", *("  ".join([*(cell.ljust(w) for cell, w in zip(row[:6], widths, strict=True)), row[6]]).rstrip()
                            for row in rows)]
        return "\n".join(lines)

    def history(self) -> str:
        """The record a fresh agent gets: one line per finished attempt, newest last."""
        finished = [a for a in self.attempts if a.status != WORKING]
        lines = [f"- #{a.n} ({a.status}, score {show(a.readings)}): {told(a)}" for a in finished[-_TOLD_ATTEMPTS:]]
        if len(finished) > _TOLD_ATTEMPTS:
            lines.insert(0, f"- ({len(finished) - _TOLD_ATTEMPTS} older attempts left out)")
        return "\n".join(lines)


DIRECTION_TEXT = {"higher": "higher is better", "lower": "lower is better", "pass": "must pass"}


def boards_dir() -> Path:
    return get_hermes_home() / "swarm" / "races"


def board_path(race_id: str) -> Path:
    return boards_dir() / f"{race_id}.json"


def show(readings: Sequence[float]) -> str:
    return " then ".join(f"{value:.6g}" for value in readings) or "-"


def told(attempt: Attempt) -> str:
    return " | ".join(part for part in (attempt.note, attempt.reason) if part) or "-"


def one_line(text: str) -> str:
    """The agent's own summary: its ``TRIED:`` line, else its last line; one line, cut short."""
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    marked = [line.partition("TRIED:")[2].strip(" *") for line in lines if "TRIED:" in line]
    note = (marked or lines or [""])[-1]
    return note if len(note) <= _NOTE_CHARS else note[:_NOTE_CHARS - 1] + "…"
