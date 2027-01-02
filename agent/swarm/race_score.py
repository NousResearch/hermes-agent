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

from agent.i18n import t
from agent.swarm.race_tree import Commit, RaceError, Repo
from hermes_cli._subprocess_compat import bounded_probe_run

HIGHER, LOWER, PASS = "higher", "lower", "pass"
# A number standing on its own, or with a unit after it ("12.5ms", "97%"). Not the 99 of "p99".
_NUMBER = re.compile(r"(?<![\w.,+-])[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?(?![\d,.]*\d)")
_NO_COMMAND = (126, 127)


class ScoreFileChanged(RaceError):
    """A score file outside the repository changed, so later scores mean something else. Ends the race."""


class ScoreCut(Exception):
    """The race was stopped before this reading was complete."""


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
    _stopped: threading.Event = field(default_factory=threading.Event)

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

    def stop(self) -> None:
        """End the running score and everything it started; this and every later :meth:`read` raises ScoreCut."""
        self._stopped.set()

    def read(self, commit: Commit, name: str) -> Reading:
        with self._lock:
            if self._stopped.is_set():
                raise ScoreCut
            for path, digest in self._digests.items():
                if _digest(path) != digest:
                    raise ScoreFileChanged(t("swarm_race.ended.score_file_changed", path=path))
            with self.repo.clean_copy(commit, name) as workdir:
                return self._run(workdir)

    def _run(self, workdir: str) -> Reading:
        from terminal_backends.local import _find_bash, build_subprocess_env

        done = bounded_probe_run([_find_bash(), "-c", self.command], cwd=workdir, env=build_subprocess_env(),
                                 timeout=self.timeout, owned=True, raise_on_spawn_failure=True, cancel=self._stopped)
        if self._stopped.is_set():
            raise ScoreCut
        if done is None:
            late = t("swarm_race.why.timeout", seconds=f"{self.timeout:g}")
            return Reading(0.0 if self.direction == PASS else None, late)
        last = _last_line(done.stderr) or _last_line(done.stdout)
        if done.returncode in _NO_COMMAND:
            return Reading(None, t("swarm_race.why.no_command", output=last))
        if done.returncode != 0:
            failed = t("swarm_race.why.exit_code", code=done.returncode, output=last)
            return Reading(0.0 if self.direction == PASS else None, failed)
        if self.direction == PASS:
            return Reading(1.0)
        value = read_number(done.stdout)
        if value is None:
            return Reading(None, t("swarm_race.why.no_number", output=repr(_last_line(done.stdout))))
        return Reading(value)


def _last_line(text: str | None) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1][:200] if lines else ""


def _digest(path: str) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return "missing"
