"""Quality gates for a session goal: the gate record, its frozen-path digests, and the runner.

A gate is a deterministic shell command that must pass before a goal can be declared done. A
failing gate short-circuits the judge — its bounded output becomes the continuation prompt, so the
agent repairs against evidence rather than a verdict.

``/goal gate add --freeze <path>`` records a digest of the path at add time, because the agent could
otherwise edit the very test the gate runs. The digest covers names, types, file contents and
symlink targets, so an added, removed, retyped or edited entry anywhere changes it.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import stat
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from session_rules.automation import DEFAULT_GATE_MAX_RETRIES, DEFAULT_GATE_TIMEOUT_SECONDS

# Bounded tail of a failed gate's combined stdout/stderr fed back to the agent.
_GATE_OUTPUT_TAIL_CHARS = 3000
# ``/goal gate add --freeze <path>``: the cache directories a check regenerates on every run are the
# only entries left out of the digest (their contents are never read by a frozen gate, which gets a
# private bytecode prefix); everything else, stray ``.pyc`` files included, is hashed. A tree holding
# a repository (``.git``) is refused at add time: its hooks and config run code yet change on every
# commit. The entry cap keeps one hash pass bounded at every turn boundary.
_FREEZE_SKIP_DIRS = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
_FREEZE_MAX_FILES = 10_000


@dataclass
class GoalGate:
    """A deterministic shell command that must pass before a goal can be done.

    Gates run at turn boundary BEFORE the LLM judge; a failing gate short-circuits judging and its
    bounded output becomes the continuation prompt.
    """
    command: str
    timeout_seconds: int = DEFAULT_GATE_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_GATE_MAX_RETRIES
    attempts: int = 0
    last_exit_code: Optional[int] = None
    last_output_tail: str = ""
    # Path (relative to the gate workspace) -> digest taken when the gate was added. The agent can
    # make any test pass by editing the test; a frozen path that no longer matches fails the gate.
    frozen: dict[str, str] = field(default_factory=dict)

    def failure_prompt(self, goal: str) -> str:
        from hermes_cli.goals.manager import CONTINUATION_PROMPT_GATE_FAILED_TEMPLATE
        return CONTINUATION_PROMPT_GATE_FAILED_TEMPLATE.format(
            goal=goal, command=self.command, exit_code=self.last_exit_code, attempt=self.attempts,
            max_retries=self.max_retries, output=self.last_output_tail or "(no output)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> GoalGate:
        if not isinstance(data, dict):
            return cls(command="")
        frozen = data.get("frozen")
        return cls(
            command=str(data.get("command") or ""),
            timeout_seconds=int(data.get("timeout_seconds") or DEFAULT_GATE_TIMEOUT_SECONDS),
            max_retries=int(data.get("max_retries") or DEFAULT_GATE_MAX_RETRIES),
            attempts=int(data.get("attempts") or 0),
            last_exit_code=(int(data["last_exit_code"]) if data.get("last_exit_code") is not None else None),
            last_output_tail=str(data.get("last_output_tail") or ""),
            frozen={str(k): str(v) for k, v in frozen.items()} if isinstance(frozen, dict) else {},
        )

    def changed_frozen_paths(self, cwd: Optional[str]) -> list[str]:
        """Frozen paths whose content differs from the add-time digest (a vanished one included)."""
        changed = []
        for path, digest in self.frozen.items():
            try:
                now = freeze_digest(path, cwd)
            except (OSError, ValueError):
                now = None
            if now != digest:
                changed.append(path)
        return changed


def _file_sha256(path: Path) -> str:
    # Non-blocking open + fstat: an entry swapped for a FIFO after the type scan must not hang the
    # hash pass; anything but a regular file reads as changed.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError(f"{path} is no longer a regular file")
    h = hashlib.sha256()
    with os.fdopen(fd, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _freeze_entries(root: Path, path: str, adding: bool):
    """``(kind, relative path, value)`` for every entry under ``root``, read with ``lstat`` so
    nothing is followed and only regular files are opened (a FIFO would block the hash pass).
    A symlink records its target text; at add time one is refused, because what it points to
    lies outside the snapshot and could be rewritten without changing it."""
    stack, count = [root], 0
    while stack:
        current = stack.pop()
        with os.scandir(current) as it:
            entries = sorted(it, key=lambda e: e.name)
        for entry in entries:
            rel = Path(entry.path).relative_to(root).as_posix()
            count += 1
            if count > _FREEZE_MAX_FILES:
                raise ValueError(f"{path} holds more than {_FREEZE_MAX_FILES} entries; freeze a narrower path")
            if adding and entry.name == ".git":
                raise ValueError(f"{path} contains a repository ({rel}); freeze the test files, not the repo")
            if entry.is_symlink():
                if adding:
                    raise ValueError(f"{path} contains a symlink ({rel}); freeze the path it points to instead")
                yield "link", rel, os.readlink(entry.path)
            elif entry.is_dir(follow_symlinks=False):
                if entry.name not in _FREEZE_SKIP_DIRS:
                    yield "dir", rel, ""
                    stack.append(Path(entry.path))
            elif entry.is_file(follow_symlinks=False):
                yield "file", rel, _file_sha256(Path(entry.path))
            else:
                yield "special", rel, ""


def freeze_digest(path: str, cwd: Optional[str], *, adding: bool = False) -> str:
    """SHA-256 of a file, or of every entry under a directory (names, types, file contents,
    symlink targets), so an added, removed, retyped or edited entry anywhere changes the digest.
    Raises ``FileNotFoundError`` for a missing path, ``ValueError`` past ``_FREEZE_MAX_FILES``
    entries or, when ``adding``, for a symlink or repository inside the tree."""
    root = (Path(cwd or ".") / Path(path).expanduser()).resolve()
    if root.is_file():
        return _file_sha256(root)
    if not root.is_dir():
        raise FileNotFoundError(f"no such file or directory: {path}")
    h = hashlib.sha256()
    for kind, rel, value in _freeze_entries(root, path, adding):
        h.update(f"{kind}\0{rel}\0{value}\n".encode())
    return h.hexdigest()


def gate_workspace() -> tuple[Optional[str], Optional[str]]:
    """``(cwd, refusal)`` for this check's gates. A multi-session backend's process directory is not
    the session's project, so gates run in the scoped session workspace (#125369). A declared
    workspace that is not a directory on this host (deleted, remote, container) is a refusal: a
    relative gate run anywhere else would check a different project and could pass a failing goal,
    and no agent turn can fix it, so the caller pauses instead of retrying.
    No declared workspace keeps the classic resolution (TERMINAL_CWD, else the launch directory)."""
    from agent.runtime_cwd import resolve_agent_cwd, scoped_session_cwd

    declared = scoped_session_cwd()
    if declared:
        path = Path(declared).expanduser()
        if path.is_dir():
            return str(path), None
        return None, (f"the session workspace {declared} is not a directory on this host, "
                      "and running gates anywhere else would check a different project")
    try:
        return str(resolve_agent_cwd()), None
    except OSError:
        return None, None  # deleted launch directory: subprocess reports it per gate


@contextlib.contextmanager
def gate_env(gate: GoalGate):
    """``None`` (inherit) for a plain gate. A frozen gate gets a fresh private
    ``PYTHONPYCACHEPREFIX``: bytecode caches are outside the digest (the check writes them itself),
    so without it Python and pytest would load a ``__pycache__`` entry the agent planted beside the
    unchanged source instead of the source."""
    if not gate.frozen:
        yield None
        return
    from hermes_constants import get_scratch_dir
    from terminal_backends.local import build_subprocess_env

    with tempfile.TemporaryDirectory(prefix="goal-gate-pycache-", dir=get_scratch_dir(prune=False)) as cache:
        # Same env a plain gate inherits (secrets kept, home untouched), plus the private prefix.
        yield build_subprocess_env(scrub_secrets=False, inherit_profile_home=False,
                                   extra={"PYTHONPYCACHEPREFIX": cache})


def run_gate(gate: GoalGate, *, cwd: Optional[str] = None) -> tuple[bool, int, str]:
    """Run one gate through the shell. Returns ``(passed, exit_code, output_tail)``; a timeout kills
    the process and counts as exit code -1."""
    try:
        # Inside the try: a cache dir that cannot be made or removed (full disk, unwritable scratch)
        # is a failed gate the loop reports, not an exception that ends the goal check.
        with gate_env(gate) as env:
            # utf-8/replace: operator-configured output is arbitrary bytes; strict codepage decoding
            # of one unmappable byte (emoji/CJK on a non-UTF-8 Windows console) kills the reader
            # thread and the tail the agent needs arrives empty.
            proc = subprocess.run(  # noqa: S602 -- goal gates are user-authored shell commands
                gate.command, shell=True, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=max(1, int(gate.timeout_seconds)), cwd=cwd or None, env=env,
                check=False,
            )
        combined = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
        return proc.returncode == 0, proc.returncode, combined[-_GATE_OUTPUT_TAIL_CHARS:]
    except subprocess.TimeoutExpired as exc:
        out = "".join(c if isinstance(c, str) else c.decode("utf-8", "replace") for c in (exc.stdout, exc.stderr) if c)
        return False, -1, (out + f"\n[gate timed out after {gate.timeout_seconds}s]")[-_GATE_OUTPUT_TAIL_CHARS:]
    except Exception as exc:
        return False, -1, f"[gate could not run: {type(exc).__name__}: {exc}]"


__all__ = [
    "DEFAULT_GATE_MAX_RETRIES",
    "DEFAULT_GATE_TIMEOUT_SECONDS",
    "GoalGate",
    "freeze_digest",
    "gate_env",
    "gate_workspace",
    "run_gate",
]


def run_gates_in_order(gates, *, cwd, pause_decision, save, decision, goal, turns_used, max_turns):
    """Run one goal's gates in order; return a decision dict on the first failure, else None.

    Every eligible boundary re-executes a failed gate. A git HEAD+porcelain fingerprint used to
    replay the recorded failure when "nothing changed", but porcelain sees neither the contents
    of an untracked or already-modified file nor inputs outside the repo, so a repaired input
    was replayed as still-failing until retry exhaustion paused the goal (#110649). The retry cap
    below still bounds a genuinely stuck red suite.

    The caller supplies the three effects this needs — a pause decision, a save and a decision
    builder — so the gate runner stays independent of the manager that owns the goal row.
    """
    for gate in gates:
        changed = gate.changed_frozen_paths(cwd)
        if changed:
            passed, exit_code, tail = False, -1, (
                f"[gate not run: frozen path(s) changed since the gate was added: {', '.join(changed)}. "
                "Restore them exactly (for example `git checkout -- <path>`); this gate cannot pass "
                "while a file it freezes differs. Fix the code under test, not the check.]")
        else:
            passed, exit_code, tail = run_gate(gate, cwd=cwd)
            changed = gate.changed_frozen_paths(cwd) if passed else []
            if changed:
                passed, exit_code, tail = False, -1, (
                    f"[gate result discarded: frozen path(s) changed while it ran: {', '.join(changed)}. "
                    "Restore them exactly and stop anything that rewrites them.]")
        gate.last_exit_code = exit_code
        gate.last_output_tail = tail
        if passed:
            gate.attempts = 0
            continue

        gate.attempts += 1
        failure = f"frozen path(s) changed: {', '.join(changed)}" if changed else f"exit {exit_code}"
        if gate.attempts > gate.max_retries:
            return pause_decision(
                f"quality gate exhausted {gate.attempts - 1} retries: $ {gate.command}",
                "gate_failed", f"gate exhausted retries: $ {gate.command}",
                f"\u23f8 Goal paused \u2014 quality gate still failing after "
                f"{gate.max_retries} retries: $ {gate.command} "
                f"({failure}). Fix it manually or /goal gate remove it, "
                f"then /goal resume.",
            )

        save()
        prompt = gate.failure_prompt(goal)
        return decision(
            "active", True, prompt, "gate_failed",
            f"gate failed ({failure}): $ {gate.command}",
            f"\u2717 Quality gate failed ({failure}; {turns_used}/{max_turns} turns, "
            f"attempt {gate.attempts}/{gate.max_retries}): $ {gate.command}",
        )

    save()
    return None
