"""The judge of a score race: Hermes runs the user's score command and reads the number.

No model is involved and nothing an agent says counts. One command runs at a time.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from agent.swarm.race_tree import Commit, RaceError, Repo
from hermes_cli._subprocess_compat import bounded_probe_run
from terminal_backends.local import build_subprocess_env

HIGHER, LOWER, PASS = "higher", "lower", "pass"
# A number standing on its own, or with a unit after it ("12.5ms", "97%"). Not the 99 of "p99".
_NUMBER = re.compile(r"(?<![\w.,+-])[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?(?![\d,.]*\d)")
_NO_COMMAND = (126, 127)


class ScoreFileChanged(RaceError):
    """A score file outside the repository changed, so later scores mean something else. Ends the race."""


def read_number(output: str) -> float | None:
    """The one number on the last non-empty line; None when there is none, or more than one."""
    lines = [line for line in output.splitlines() if line.strip()]
    found = _NUMBER.findall(lines[-1]) if lines else []
    value = float(found[0]) if len(found) == 1 else math.nan
    return value if math.isfinite(value) else None


@dataclass(frozen=True)
class Reading:
    value: float | None
    problem: str = ""  # why there is no number, or what a failed check printed last


@dataclass
class Judge:
    """Scores commits of one repository, in a clean checkout each time."""

    repo: Repo
    command: str
    direction: str
    timeout: float
    protected: Sequence[str] = ()
    outside: Sequence[str] = ()  # score files outside the repository: no checkout protects them
    target: float | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _digests: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._digests = {path: _digest(path) for path in self.outside}
        if self.direction == PASS:
            self.target = 1.0

    def beats(self, value: float, readings: Sequence[float]) -> bool:
        """Better than every one of *readings*: overlapping noise is not an improvement."""
        return all(value < old if self.direction == LOWER else value > old for old in readings)

    def reaches_target(self, readings: Sequence[float]) -> bool:
        if self.target is None:
            return False
        return all(value <= self.target if self.direction == LOWER else value >= self.target for value in readings)

    def read(self, commit: Commit, name: str) -> Reading:
        with self._lock:
            for path, digest in self._digests.items():
                if _digest(path) != digest:
                    raise ScoreFileChanged(f"the score file {path} was changed during the race, so scores no longer compare")
            with self.repo.clean_copy(commit, name) as workdir:
                return self._run(workdir)

    def _run(self, workdir: str) -> Reading:
        import pm.shell

        bash = pm.shell.bash()
        if not bash:
            raise RaceError("no shell found to run the score command")
        done = bounded_probe_run([bash, "-c", self.command], cwd=workdir, env=build_subprocess_env(),
                                 timeout=self.timeout, owned=True, raise_on_spawn_failure=True)
        if done is None:
            return Reading(0.0 if self.direction == PASS else None, f"no result within {self.timeout:g} s")
        last = _last_line(done.stderr) or _last_line(done.stdout)
        if done.returncode in _NO_COMMAND:
            return Reading(None, f"the score command could not be run: {last}")
        if self.direction == PASS:
            return Reading(1.0) if done.returncode == 0 else Reading(0.0, last or f"exit code {done.returncode}")
        if done.returncode != 0:
            return Reading(None, f"exit code {done.returncode}: {last}")
        value = read_number(done.stdout)
        if value is None:
            return Reading(None, f"the last line must hold exactly one number, got: {_last_line(done.stdout)!r}")
        return Reading(value)


def _last_line(text: str | None) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1][:200] if lines else ""


def _digest(path: str) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return "missing"
