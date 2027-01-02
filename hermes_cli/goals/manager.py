"""Persistent session goals — the Ralph loop for Hermes.

A goal is a free-form objective that stays active across turns; after each turn an auxiliary-model
judge decides whether it is satisfied. The continuation prompt is a normal user message appended via
``run_conversation`` (no system-prompt mutation or toolset swap — prompt caching stays intact). Judge
failures are fail-OPEN (``continue``); the turn budget is the backstop.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
import stat
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from home_retirement import per_home
from hermes_cli._subprocess_compat import noninteractive_git_env
from hermes_cli.goals import rotation
from hermes_cli.goals.liveness import _pid_alive
from hermes_cli.goals.no_reply import NO_REPLY_PAUSE, failed_turn_pause
from hermes_cli.goals.progress import PROGRESS_RULES, _truncate, numbered_report, objective_changed_only, progress_prompt, reconcile, report_excerpt
from hermes_time import safe_strftime
from session_rules.automation import DEFAULT_MAX_TURNS, goal_round_key

logger = logging.getLogger(__name__)


DEFAULT_JUDGE_TIMEOUT = 30.0
# Judge output budget. Reasoning models burn hidden-reasoning tokens before the visible one-line
# JSON verdict; 200 (the original) reliably truncated it and tripped the auto-pause. 4096 covers
# every model live-tested; override via auxiliary.goal_judge.max_tokens.
DEFAULT_JUDGE_MAX_TOKENS = 4096
# Cap how much of the last response we send to the judge.
_JUDGE_RESPONSE_SNIPPET_CHARS = 4000
# Consecutive judge *parse* failures (empty / non-JSON) before the loop auto-pauses and points at
# the goal_judge config. API/transport errors do NOT count — those are tracked separately below.
# Guards against small models that cannot follow the strict JSON contract burning the whole budget.
DEFAULT_MAX_CONSECUTIVE_PARSE_FAILURES = 3
# Consecutive transport failures (401, timeout, DNS) before auto-pause: a broken API key returns
# 401 every call and must not spend every turn on an unreachable judge.
DEFAULT_MAX_CONSECUTIVE_TRANSPORT_FAILURES = 5

# Quality gates: deterministic shell commands that must pass before the judge may declare DONE. A
# failed gate short-circuits the judge — its output IS the continuation prompt, so the agent works
# on concrete evidence instead of a vibe check.
DEFAULT_GATE_TIMEOUT_SECONDS = 300
DEFAULT_GATE_MAX_RETRIES = 3
# Longest a pid/session wait barrier may hold the loop before judging resumes. Timed barriers
# (``waiting_until``) carry their own deadline and are exempt.
_MAX_BARRIER_WAIT_S = 30 * 60
# Bounded tail of a failed gate's combined stdout/stderr fed back to the agent.
_GATE_OUTPUT_TAIL_CHARS = 3000
# ``/goal gate add --freeze <path>``: the cache directories a check regenerates on every run are the
# only entries left out of the digest (their contents are never read by a frozen gate, which gets a
# private bytecode prefix); everything else, stray ``.pyc`` files included, is hashed. A tree holding
# a repository (``.git``) is refused at add time: its hooks and config run code yet change on every
# commit. The entry cap keeps one hash pass bounded at every turn boundary.
_FREEZE_SKIP_DIRS = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
_FREEZE_MAX_FILES = 10_000


_STEERING_PRIORITY = (
    "If the user interrupts, address their message before doing more goal work. "
    "Answer questions first; never infer permission to resume from a notification."
)

CONTINUATION_PROMPT_TEMPLATE = (
    "[Continuing toward your standing goal]\n"
    "Goal: {goal}\n\n"
    + _STEERING_PRIORITY + "\n\n"
    "Continue working toward this goal. Take the next concrete step. "
    "If you believe the goal is complete, state so explicitly and stop. "
    "If you are blocked and need input from the user, say so clearly and stop."
)

# With a completion contract: the block tells the agent what "done" means, how to prove it, what
# not to break, scope, and when to stop — so it targets the verification surface.
CONTINUATION_PROMPT_WITH_CONTRACT_TEMPLATE = (
    "[Continuing toward your standing goal]\n"
    "Goal: {goal}\n\n"
    + _STEERING_PRIORITY + "\n\n"
    "Completion contract:\n"
    "{contract_block}\n\n"
    "Continue working toward the outcome above. Take the next concrete step. "
    "Stay within the stated boundaries and do not violate the constraints. "
    "Before claiming the goal is done, satisfy the Verification criterion and "
    "show the concrete evidence (command output, file contents, test result). "
    "If you hit the stated stop condition or are otherwise blocked and need "
    "user input, say so clearly and stop."
)

# With /goal add criteria: surfaced verbatim to the agent and to the judge.
CONTINUATION_PROMPT_WITH_SUBGOALS_TEMPLATE = (
    "[Continuing toward your standing goal]\n"
    "Goal: {goal}\n\n"
    + _STEERING_PRIORITY + "\n\n"
    "Goal checklist (✓ previously reported, ○ outstanding; recheck if contradicted):\n"
    "{subgoals_block}\n\n"
    "Continue working toward the goal AND all additional criteria. Take "
    "the next concrete step. If you believe the goal and every "
    "additional criterion are complete, state so explicitly and stop. "
    "If you are blocked and need input from the user, say so clearly "
    "and stop."
)

# An idle blocker re-check: one short goal turn that verifies the blocker and does nothing else.
BLOCKER_VERIFY_PROMPT_TEMPLATE = (
    "[Checking the blocker on your paused goal]\n"
    "Goal: {goal}\n"
    "The goal paused waiting on this external condition: {blocker}\n\n"
    "This automated check is not a user reply. Never infer approval. Use read-only tools to confirm the "
    "sign-in or the state the goal needed. Take no other action toward the goal. Reply with what "
    "you found, and say plainly whether the blocker is cleared."
)

# Fed back when a quality gate fails: bounded output is the evidence to repair against (no judge).
CONTINUATION_PROMPT_GATE_FAILED_TEMPLATE = (
    "[Continuing toward your standing goal — a quality gate failed]\n"
    "Goal: {goal}\n\n"
    + _STEERING_PRIORITY + "\n\n"
    "The quality gate command below must pass before this goal can be "
    "declared done, and it just failed (attempt {attempt}/{max_retries}):\n"
    "  $ {command}\n"
    "Exit code: {exit_code}\n"
    "Output (tail):\n"
    "```\n"
    "{output}\n"
    "```\n\n"
    "Fix the underlying problem so this gate passes, then re-run it to "
    "confirm. Do not declare the goal complete while any gate fails. If the "
    "gate itself is wrong or cannot pass, say so clearly and stop."
)

# ---------------------------------------------------------------------
# Exploratory-goal heuristic (#34196)
# ---------------------------------------------------------------------
_EXPLORATORY_KEYWORDS: Tuple[str, ...] = (
    "review",
    "reflect",
    "reflection",
    "suggest",
    "suggestions",
    "explore",
    "brainstorm",
    "propose options",
    "propose some",
    "analyze",
    "analysis",
    "compare",
    "comparison",
    "summarize",
    "summary",
    "think about",
    "think through",
    "consider",
    "recommend",
    "recommendation",
    "observe",
    "reflect on ways",
    "ways you can help",
    "ways to help",
    "what could",
    "what would you suggest",
    "investigate",
    "audit",
    "evaluate",
)

_ILLUSTRATIVE_MARKERS: Tuple[str, ...] = (
    "for example",
    "e.g.",
    "such as",
    "examples include",
    "examples:",
    "maybe",
    "you could",
    "could be",
    "or maybe",
    "or perhaps",
    "like writing",
    "like preparing",
    "like creating",
)


def _classify_goal_shape(goal: str) -> str:
    """Classify a goal as 'exploratory', 'illustrative', or 'concrete'."""
    if not goal:
        return "concrete"
    text = goal.lower()
    is_exploratory = any(kw in text for kw in _EXPLORATORY_KEYWORDS)
    is_illustrative = any(marker in text for marker in _ILLUSTRATIVE_MARKERS)
    if is_exploratory:
        return "exploratory"
    if is_illustrative:
        return "illustrative"
    return "concrete"


_GOAL_SHAPE_HINTS: Dict[str, str] = {
    "exploratory": (
        "\n\nNote: This goal is EXPLORATORY (review/reflect/suggest/analyze). "
        "A substantive synthesis or recommendation list IS the deliverable. "
        "Do not require the agent to manufacture additional artifacts that "
        "the goal only mentioned as examples. Mark DONE when the response "
        "meaningfully addresses the stated scope."
    ),
    "illustrative": (
        "\n\nNote: This goal lists possible actions with 'for example' / "
        "'maybe' / 'you could' markers. Treat those as illustrative "
        "possibilities, NOT as required deliverables. The agent satisfies "
        "the goal by addressing the core request — it does not need to "
        "produce every listed example."
    ),
    "concrete": "",
}


_JUDGE_POLICY = (
    "You are a strict judge evaluating whether an autonomous agent has "
    "achieved a user's stated goal. You receive the goal text and the agent's "
    "most recent response. Decide one of six verdicts.\n\n"
    "DONE — the goal is fully satisfied:\n"
    "- The response explicitly confirms the goal was completed, OR\n"
    "- The response clearly shows the final deliverable was produced.\n"
    "DONE requires the deliverable to actually exist. If the response only "
    "explains why the goal cannot be reached, the verdict is BLOCKED or "
    "NEEDS_USER, not DONE.\n\n"
    "BLOCKED — the goal cannot be satisfied as stated: the response explains "
    "it is genuinely unachievable (impossible, out of scope, no valid path to "
    "the deliverable), or refuses to fabricate a deliverable that cannot exist.\n"
    "NEEDS_USER — the user must answer, decide, give permission or provide input. "
    "Use this for ANY approval or stop condition, mixed blockers, or an uncertain blocker type.\n"
    "NEEDS_EXTERNAL — the only blocker is a change the agent can independently "
    "verify with a read-only tool (e.g. a sign-in or missing file). Never use "
    "for a decision, permission or consent. Describe the check in the reason.\n"
    "When the block is an error the agent hit (an HTTP status, an API, "
    "sign-in or token failure), quote the error text verbatim in the reason "
    "and attribute it only to a provider, service or credential the response "
    "itself names. Never infer one the response does not name — an unnamed "
    "401 belongs to the model provider the agent was calling, not to some "
    "other service's token.\n\n"
    "WAIT — the goal is NOT done and the agent says it is rate-limited / "
    "backing off / must wait a fixed period before it can act again: return "
    "seconds in ``wait_for_seconds``. Never pick WAIT for running commands, "
    "builds or background jobs: the agent checks on those itself.\n\n"
    "CONTINUE — not done, and there is a concrete next step the agent can "
    "take right now. This is the default when in doubt.\n\n"
    "- The goal is EXPLORATORY (asks to review, reflect, suggest, explore, "
    "brainstorm, propose options, analyze, or compare) AND the response "
    "provides a substantive synthesis / analysis / recommendation that "
    "addresses the stated scope. For exploratory goals a high-quality "
    "synthesis IS the deliverable — do NOT keep continuing just to "
    "manufacture artifacts the goal merely listed as examples of help.\n\n"
    "Guardrails when judging CONTINUE:\n"
    "- Do NOT infer 'incomplete' from a file being untracked, unstaged, "
    "or uncommitted unless the goal explicitly required staging, "
    "committing, pushing, or a clean working tree.\n"
    "- Do NOT require a magic phrase like 'goal complete'. A clear final "
    "answer with the requested content satisfies the goal.\n"
    "- Treat goal items phrased as 'for example' / 'maybe' / 'you could' "
    "as illustrative possibilities, NOT required deliverables.\n"
    "- When the goal scope is narrow (one file, one section, one specific "
    "change) and the response confirms that exact scope is done, return "
    "DONE — do not expand scope to neighboring sections.\n\n"
)

JUDGE_SYSTEM_PROMPT = _JUDGE_POLICY + (
    "Reply ONLY with a single JSON object on one line. Shapes:\n"
    '{"verdict": "done", "reason": "<one sentence>"}\n'
    '{"verdict": "blocked", "reason": "<one sentence>"}\n'
    '{"verdict": "needs_user", "reason": "<one sentence: what the user must do>"}\n'
    '{"verdict": "needs_external", "reason": "<one independently observable condition>"}\n'
    '{"verdict": "continue", "reason": "<one sentence>"}\n'
    '{"verdict": "wait", "wait_for_seconds": <int>, "reason": "<one sentence>"}\n'
    "The legacy shape {\"done\": <true|false>, \"reason\": \"...\"} is still "
    "accepted (true=done, false=continue)."
)

JUDGE_USER_PROMPT_TEMPLATE = (
    "Goal:\n{goal}\n\n"
    "Agent's most recent response:\n{response}\n\n"
    "Current time: {current_time}\n\n"
    "Is the goal satisfied — done, blocked, needs_user, needs_external, continue, or wait?"
)

# With /goal add criteria: the judge must see ALL of them met, not just the original goal.
JUDGE_USER_PROMPT_WITH_SUBGOALS_TEMPLATE = (
    "Goal:\n{goal}\n\n"
    "Additional criteria and goal checklist (all must also be "
    "satisfied for the goal to be DONE):\n{subgoals_block}\n\n"
    "Agent's most recent response:\n{response}\n\n"
    "Current time: {current_time}\n\n"
    "Decision: For each numbered criterion above, find concrete "
    "evidence in the agent's response that the criterion is "
    "satisfied. Do not accept generic phrases like 'all requirements "
    "met' or 'implying it was done' — require specific evidence (a "
    "file contents excerpt, an output line, a command result). If "
    "ANY criterion lacks specific evidence in the response, the goal "
    "is NOT done — return CONTINUE.\n\n"
    "Is the goal AND every additional criterion satisfied?"
)

# With a contract: DONE strictly against the Verification criterion; a violated constraint refuses.
JUDGE_USER_PROMPT_WITH_CONTRACT_TEMPLATE = (
    "Goal:\n{goal}\n\n"
    "Completion contract (the authoritative definition of done):\n"
    "{contract_block}\n\n"
    "Agent's most recent response:\n{response}\n\n"
    "Current time: {current_time}\n\n"
    "Decision rules:\n"
    "- The goal is DONE only when the Verification criterion is satisfied AND "
    "the response shows concrete evidence of it (a command result, file "
    "contents excerpt, test/benchmark output) — not a claim like 'done' or "
    "'all tests pass' without evidence.\n"
    "- If any stated Constraint was violated, the goal is NOT done — CONTINUE.\n"
    "- If the response explains the work is genuinely unachievable, the goal "
    "is NOT done — return BLOCKED; if it hits the stated Stop condition or "
    "otherwise needs the user to act or answer, return NEEDS_USER (with the reason).\n"
    "- Otherwise the goal is NOT done — CONTINUE.\n\n"
    "Is the goal satisfied per its completion contract — done, blocked, needs_user, needs_external, continue, or wait?"
)

# /goal draft: turn a plain objective into a reviewable contract (after Codex's "draft the goal").
DRAFT_CONTRACT_SYSTEM_PROMPT = (
    "You turn a user's plain-language objective into a structured completion "
    "contract for an autonomous coding agent. The contract has five fields:\n"
    "- outcome: the single end state that must be true when done\n"
    "- verification: the specific test / command / artifact that PROVES the "
    "outcome (must be concrete and checkable)\n"
    "- constraints: what must NOT change or regress\n"
    "- boundaries: which files, dirs, tools, or systems are in scope\n"
    "- stop_when: the condition under which the agent should stop and ask "
    "for human input instead of pushing on\n\n"
    "Infer sensible, specific values from the objective and any project "
    "context implied by it. Prefer concrete verification (a named test "
    "command, a build, a benchmark) over vague phrases. Keep each field to "
    "one or two sentences. If a field genuinely cannot be inferred, use an "
    "empty string for it.\n\n"
    "Reply ONLY with a single JSON object on one line:\n"
    '{"outcome": "...", "verification": "...", "constraints": "...", '
    '"boundaries": "...", "stop_when": "..."}'
)


# ── Completion contract ───────────────────────────────────────────────

# The five contract fields, in display order (after OpenAI Codex's "strong goal" guidance: what
# "done" means, how to prove it, what must not regress, what is in bounds, when to stop and ask).
# A bare free-form goal stays fully supported — empty fields are omitted from every prompt.
_CONTRACT_FIELDS = ("outcome", "verification", "constraints", "boundaries", "stop_when")

_CONTRACT_LABELS = {
    "outcome": "Outcome", "verification": "Verification", "constraints": "Constraints",
    "boundaries": "Boundaries", "stop_when": "Stop when blocked",
}

# Inline-input aliases the user may type before a value (`verify: tests pass`, `done when: ...`).
_CONTRACT_ALIASES = {
    "outcome": "outcome", "goal": "outcome", "done": "outcome", "done when": "outcome",
    "verification": "verification", "verify": "verification", "verified by": "verification",
    "evidence": "verification", "proof": "verification",
    "constraints": "constraints", "constraint": "constraints", "preserve": "constraints",
    "must not": "constraints", "do not change": "constraints",
    "boundaries": "boundaries", "boundary": "boundaries", "scope": "boundaries",
    "allowed": "boundaries", "files": "boundaries",
    "stop when": "stop_when", "stop_when": "stop_when", "blocked": "stop_when",
    "stop if blocked": "stop_when", "give up when": "stop_when",
}


@dataclass
class GoalContract:
    """Optional structured completion contract; empty fields are omitted everywhere."""
    outcome: str = ""
    verification: str = ""
    constraints: str = ""
    boundaries: str = ""
    stop_when: str = ""

    def is_empty(self) -> bool:
        return not any(getattr(self, f).strip() for f in _CONTRACT_FIELDS)

    def to_dict(self) -> dict[str, str]:
        return {f: getattr(self, f) for f in _CONTRACT_FIELDS}

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> GoalContract:
        if not isinstance(data, dict):
            return cls()
        return cls(**{f: str(data.get(f) or "").strip() for f in _CONTRACT_FIELDS})

    def render_block(self) -> str:
        """Non-empty fields as a labelled block; empty contract → empty string."""
        return "\n".join(f"- {_CONTRACT_LABELS[f]}: {getattr(self, f).strip()}" for f in _CONTRACT_FIELDS if getattr(self, f).strip())


def parse_contract(text: str) -> tuple[str, GoalContract]:
    """Split user-typed goal text into a headline + contract from inline ``field: value`` lines.

    A headline without an explicit ``outcome:`` IS the outcome — it is not duplicated into the
    contract block (the goal text already carries it), so outcome stays empty in that case.
    """
    if not text:
        return "", GoalContract()
    headline_parts: list[str] = []
    fields: dict[str, list[str]] = {f: [] for f in _CONTRACT_FIELDS}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if ":" in line:
            prefix, _, value = line.partition(":")
            key = _CONTRACT_ALIASES.get(prefix.strip().lower())
            if key is not None and value.strip():
                fields[key].append(value.strip())
                continue
        headline_parts.append(line)
    contract = GoalContract(**{f: " ".join(v).strip() for f, v in fields.items()})
    return " ".join(headline_parts).strip(), contract


def _render_extra_criteria(subgoals: list[str]) -> str:
    return "\n".join(f"- Extra criterion {i}: {text}" for i, text in enumerate(subgoals, start=1))


# ── Quality gates ─────────────────────────────────────────────────────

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


def _gate_workspace() -> tuple[Optional[str], Optional[str]]:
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
def _gate_env(gate: GoalGate):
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
        with _gate_env(gate) as env:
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


# ── Goal state ────────────────────────────────────────────────────────

@dataclass
class GoalState:
    """Serializable goal state stored per session."""
    goal: str
    status: str = "active"          # active | paused | done | cleared
    turns_used: int = 0
    max_turns: int = DEFAULT_MAX_TURNS
    created_at: float = 0.0
    last_turn_at: float = 0.0
    last_verdict: Optional[str] = None        # "done" | "blocked" | "needs_user" | "continue" | "wait" | "skipped"
    last_reason: Optional[str] = None
    paused_reason: Optional[str] = None       # why we auto-paused (budget, etc.)
    consecutive_parse_failures: int = 0       # judge-output parse failures in a row
    # Tracked separately from parse failures: a broken API key returns 401 every call and must
    # auto-pause instead of burning the budget on an unreachable judge.
    consecutive_transport_failures: int = 0   # judge API/transport errors in a row
    # Manual criteria and verbatim goal excerpts, in stable display/removal order.
    subgoals: list[str] = field(default_factory=list)
    # Wait barrier (judge ``wait`` verdict or ``/goal wait``): parks the loop instead of re-poking the
    # agent into busy-work. pid → until exit; session → until that process_registry session's OWN
    # trigger fires (exit OR watch_patterns match — preferred for watchers that signal mid-run);
    # until → wall-clock deadline. While ANY is active evaluate_after_turn returns
    # should_continue=False without burning a turn; cleared lazily when satisfied or by unwait/pause/
    # resume/clear. Defaults empty so old state_meta rows load unchanged.
    waiting_on_pid: Optional[int] = None
    waiting_on_session: Optional[str] = None
    waiting_until: float = 0.0
    # Live delegation batches when a timed WAIT was set because of them; the barrier lifts as soon
    # as that count drops (a batch returned), not only when the timer runs out.
    waiting_on_delegations: int = 0
    waiting_reason: Optional[str] = None
    waiting_since: float = 0.0
    contract: GoalContract = field(default_factory=GoalContract)
    # /goal gate add <cmd>: ALL must pass before the judge may declare done.
    gates: list[GoalGate] = field(default_factory=list)
    # Needs-user pause: automatic blocker checks spent (MAX_BLOCKER_CHECKS, then a plain hold), when the
    # next idle verify turn is due, and whether the turn just queued is that verify turn.
    blocker_checks: int = 0
    next_blocker_check_at: float = 0.0
    blocker_verify_pending: bool = False
    # Captured when the blocker is saved, not when its turn or slow judge began.
    blocker_since: float = 0.0
    blocker_seq: int | None = None
    # Bumped by each fresh round (/goal resume|continue): a judge that read the previous round must not
    # save over it (``GoalManager._save``'s compare-and-set keys on it with created_at + goal).
    round: int = 0
    resumed_at: float = 0.0
    # A queued wake belongs to this round even after an in-place change of objective.
    edited_round_key: str = ""
    criteria_initialized: bool = False
    evidence: dict[str, list[str]] = field(default_factory=dict)

    def accepts_reply_at(self, submitted_at: float | None) -> bool:
        """Unsequenced input must have been submitted strictly after this blocker."""
        return bool(self.blocker_since and isinstance(submitted_at, (int, float)) and submitted_at > self.blocker_since)

    def display_subgoals(self) -> list[str]:
        if not self.evidence:
            return list(self.subgoals)
        return [("✓ " if self.evidence.get(text, [""])[0] == "done" else "○ ") + text for text in self.subgoals]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> GoalState:
        data = json.loads(raw)
        raw_subgoals = data.get("subgoals") or []
        ints = {k: int(data.get(k) or 0) for k in ("turns_used", "consecutive_parse_failures", "consecutive_transport_failures", "waiting_on_delegations", "blocker_checks", "round")}
        floats = {k: float(data.get(k) or 0.0) for k in ("created_at", "last_turn_at", "waiting_until", "waiting_since", "next_blocker_check_at")}
        return cls(
            goal=data.get("goal", ""),
            status=data.get("status", "active"),
            max_turns=int(data.get("max_turns") or DEFAULT_MAX_TURNS),
            last_verdict=data.get("last_verdict"),
            last_reason=data.get("last_reason"),
            paused_reason=data.get("paused_reason"),
            resumed_at=float(data.get("resumed_at") or 0),
            edited_round_key=str(data.get("edited_round_key") or ""),
            blocker_since=float(data.get("blocker_since") or 0),
            blocker_seq=data.get("blocker_seq"),
            criteria_initialized=bool(data.get("criteria_initialized")),
            evidence=data.get("evidence") or {},
            subgoals=[str(s).strip() for s in raw_subgoals if str(s).strip()] if isinstance(raw_subgoals, list) else [],
            waiting_on_pid=(int(data["waiting_on_pid"]) if data.get("waiting_on_pid") else None),
            waiting_on_session=(str(data["waiting_on_session"]) if data.get("waiting_on_session") else None),
            waiting_reason=data.get("waiting_reason"),
            blocker_verify_pending=bool(data.get("blocker_verify_pending")),
            contract=GoalContract.from_dict(data.get("contract")),
            gates=[
                GoalGate.from_dict(g) for g in (data.get("gates") or [])
                if isinstance(g, dict) and str(g.get("command") or "").strip()
            ],
            **ints, **floats,
        )

    def has_contract(self) -> bool:
        return self.contract is not None and not self.contract.is_empty()

    def render_subgoals_block(self) -> str:
        """Numbered ``- N. text`` block; empty when there are no subgoals."""
        return "\n".join(f"- {i}. {text}" for i, text in enumerate(self.display_subgoals(), start=1))

    def clear_wait(self) -> None:
        self.waiting_on_pid = None
        self.waiting_on_session = None
        self.waiting_until = 0.0
        self.waiting_on_delegations = 0
        self.waiting_reason = None
        self.waiting_since = 0.0


# ── Persistence (state_meta) ──────────────────────────────────────────

def _meta_key(session_id: str) -> str:
    return f"goal:{session_id}"


_DB_BOOTSTRAP_LOCK = threading.Lock()
_DB_CACHE: dict[str, Any] = per_home({}, _DB_BOOTSTRAP_LOCK, lambda db: _release_session_db(db))
_DB_BOOTSTRAP_INFLIGHT: dict[str, threading.Event] = {}

# How long a loop-thread caller waits for an ALREADY-RUNNING bootstrap before degrading to None.
# A normal store open is ~10-100ms so a mid-bootstrap call usually picks the cached handle up;
# a contended init (locked state.db mid-migration) exceeds it and degrades. Far under the
# watchdog's probe window.
_DB_BOOTSTRAP_LOOP_WAIT_S = 0.25

# The call that STARTS the bootstrap (cold cache) waits this long instead. A fresh state.db init
# (schema DDL, FTS tables, first hermes_cli.config import) measures ~300ms warm and more on slow
# CI — well past 0.25s, which used to drop the first /goal write ("Goal set" but nothing
# persisted). Only the kick call pays this one-time stall; later calls keep the short window.
_DB_BOOTSTRAP_INIT_WAIT_S = 1.5


def _bootstrap_session_db(home: str, done: threading.Event) -> None:
    """Open the store handle off-loop and populate the cache (worker thread)."""
    try:
        db = _acquire_session_db(home)
    except Exception as exc:  # pragma: no cover
        logger.debug("GoalManager: background store open raised (%s)", exc)
        db = None
    with _DB_BOOTSTRAP_LOCK:
        if db is not None and home not in _DB_CACHE:
            _DB_CACHE[home] = db
            db = None
        _DB_BOOTSTRAP_INFLIGHT.pop(home, None)
    if db is not None:  # lost the race; drop our reference
        _release_session_db(db)
    done.set()


def _get_session_db() -> Optional[Any]:
    """Cached store handle per HERMES_HOME (profile switches pick the right store); None on any failure.

    Never opens the store on an event-loop thread: a cache miss there kicks a one-shot background
    bootstrap and waits a bounded grace window (the kick call waits ``_DB_BOOTSTRAP_INIT_WAIT_S`` so a
    healthy cold init completes and the first write isn't dropped).
    """
    try:
        from hermes_constants import get_hermes_home

        home = str(get_hermes_home())
    except Exception as exc:  # pragma: no cover
        logger.debug("GoalManager: store bootstrap failed (%s)", exc)
        return None

    # ``hermes profile delete`` force-closes every store under the profile home before rmtree; a
    # cached handle opens the store again on its next touch, so a same-name recreate writes a live store.
    cached = _DB_CACHE.get(home)
    if cached is not None:
        return cached

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        on_loop_thread = False
    else:
        on_loop_thread = True

    if on_loop_thread:
        with _DB_BOOTSTRAP_LOCK:
            # Re-check under the lock: a bootstrap may have finished since the unlocked read.
            cached = _DB_CACHE.get(home)
            if cached is not None:
                return cached
            done = _DB_BOOTSTRAP_INFLIGHT.get(home)
            wait = _DB_BOOTSTRAP_LOOP_WAIT_S   # already running: brief grace window only
            if done is None:
                done = _DB_BOOTSTRAP_INFLIGHT[home] = threading.Event()
                threading.Thread(target=_bootstrap_session_db, args=(home, done), name="goals-sessiondb-bootstrap", daemon=True).start()
                wait = _DB_BOOTSTRAP_INIT_WAIT_S   # kick call pays the one-time init cost
        done.wait(wait)
        return _DB_CACHE.get(home)

    try:
        db = _acquire_session_db(home)
    except Exception as exc:  # pragma: no cover
        logger.debug("GoalManager: store open raised (%s)", exc)
        return None
    with _DB_BOOTSTRAP_LOCK:
        existing = _DB_CACHE.get(home)
        if existing is not None:
            # A concurrent bootstrap won the race; drop our reference so connections don't leak.
            _release_session_db(db)
            return existing
        _DB_CACHE[home] = db
    return db


def _acquire_session_db(home: str):
    """A handle on ``home``'s process-shared store, the one writer per profile every handle shares (a
    second writer beside the gateway's carries its own close-time checkpoint, the #90837 corruption
    shape). The store opens here, on the calling thread, so an unopenable store raises here."""
    from persistence_assembly import open_persistence, profile_scope
    return open_persistence(profile_scope(home=Path(home)), eager=True)


def _release_session_db(db) -> None:
    try:
        db.close()
    except Exception:
        pass


def _warn_dropped_write(manager: str, kind: str, session_id: str) -> None:
    """WARN on a dropped state write — the reply already told the user the state was set. One shared
    message keeps goal, loop and heartbeat logs greppable as one bug class."""
    logger.warning(
        "%s: %s for %s not persisted — session DB unavailable "
        "(bootstrap window exceeded, in-memory state still active)",
        manager, kind, session_id,
    )


def load_goal(session_id: str) -> Optional[GoalState]:
    """Load the goal for a session, or None if none exists."""
    if not session_id:
        return None
    db = _get_session_db()
    if db is None:
        return None
    try:
        raw = db.state_meta.get(_meta_key(session_id))
    except Exception as exc:
        logger.debug("GoalManager: get_meta failed: %s", exc)
        return None
    if not raw:
        return None
    try:
        return GoalState.from_json(raw)
    except Exception as exc:
        logger.warning("GoalManager: could not parse stored goal for %s: %s", session_id, exc)
        return None


def _write_goal(db, key: str, state: GoalState, new_blocker: bool, *, expected: str | None = None) -> bool:
    if new_blocker:
        def encode(seq: int) -> str:
            state.blocker_since, state.blocker_seq = time.time(), seq
            return state.to_json()
        return db.state_meta.set_at_admission_boundary(key, encode, expected=expected)
    if expected is not None:
        return db.state_meta.replace(key, expected, state.to_json())
    db.state_meta.set(key, state.to_json())
    return True


def save_goal(session_id: str, state: GoalState, *, new_blocker: bool = False) -> None:
    """Persist a goal to the session store. No-op if the store is unavailable."""
    if not session_id:
        return
    db = _get_session_db()
    if db is None:
        _warn_dropped_write("GoalManager", "goal", session_id)
        return
    try:
        _write_goal(db, _meta_key(session_id), state, new_blocker)
    except Exception as exc:
        logger.debug("GoalManager: set_meta failed: %s", exc)


def clear_goal(session_id: str) -> None:
    """Mark a goal cleared in the DB (preserved for audit, status=cleared)."""
    state = load_goal(session_id)
    if state is None:
        return
    state.status = "cleared"
    save_goal(session_id, state)


def migrate_goal_to_session(old_session_id: str, new_session_id: str, *, reason: str = "") -> bool:
    """Carry a persistent /goal from a parent session to its continuation. Best-effort, never raises
    (a failure here must not block compression). Returns True when a goal was migrated.

    Context compression rotates ``session_id`` to a fresh child session, but ``load_goal`` does a flat
    ``goal:<session_id>`` lookup with no parent-lineage walk — so an active goal silently dies at the
    compaction boundary (#33618). Copy the goal onto the new session and archive the old row as ``cleared``
    so exactly one active goal row exists per logical conversation (avoids the "two active goals" hazard of
    a pure copy).
    """
    if not old_session_id or not new_session_id or old_session_id == new_session_id:
        return False
    try:
        state = load_goal(old_session_id)
        if state is None or state.status == "cleared":
            return False
        # Don't clobber a goal already set on the child (e.g. a resumed lineage).
        if load_goal(new_session_id) is not None:
            return False
        save_goal(new_session_id, state)
        # Archive the parent's row so it isn't double-counted as active.
        clear_goal(old_session_id)
        logger.debug("GoalManager: migrated goal %s -> %s (%s)", old_session_id, new_session_id, reason or "rotation")
        return True
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("GoalManager: goal migration failed: %s", exc)
        return False


# ── Judge ─────────────────────────────────────────────────────────────

def _session_waiting(session_id: str) -> bool:
    """True while the registry's session, or the checkpoint's process (a worker's job), is live and its
    trigger hasn't fired. Fail-safe: any error yields False, so a stale barrier never wedges the loop."""
    if not session_id:
        return False
    try:
        from terminal_backends.process_registry import process_registry

        if session_id in getattr(process_registry, "_running", {}) or session_id in getattr(process_registry, "_finished", {}):
            return bool(process_registry.is_session_waiting(session_id))
    except Exception:  # health: allow BLE001 -- a registry that cannot answer proves no live wait
        return False
    try:
        from hermes_cli.goals.liveness import checkpoint_session_waiting

        return checkpoint_session_waiting(session_id)
    except Exception:  # health: allow BLE001 -- an unreadable checkpoint proves no live process
        return False


def _goal_judge_setting(key: str, default, cast):
    """Resolve ``auxiliary.goal_judge.<key>``; non-positive/garbage falls back to ``default``
    rather than crashing the loop. ``load_config()`` is cached on (mtime, size) so this is cheap."""
    try:
        from hermes_cli.config import load_config

        value = cast((load_config().get("auxiliary") or {}).get("goal_judge", {}).get(key, default))
        if value > 0:
            return value
    except Exception:
        pass
    return default


def _goal_judge_max_tokens() -> int:
    return _goal_judge_setting("max_tokens", DEFAULT_JUDGE_MAX_TOKENS, int)


def _goal_judge_timeout() -> float:
    return _goal_judge_setting("timeout", DEFAULT_JUDGE_TIMEOUT, float)


def _extract_json_object(raw: str) -> Optional[dict[str, Any]]:
    """Best-effort: strip code fences, parse the blob, else pull the first ``{...}`` out."""
    if not raw:
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        nl = text.find("\n")   # peel off leading json/JSON tag
        if nl != -1:
            text = text[nl + 1:]
    try:
        data = json.loads(text)
    except Exception:
        from agent.subagents.output_schema import first_json_object

        return first_json_object(text)
    return data if isinstance(data, dict) else None


def _parse_judge_response(raw: str) -> tuple[str, str, bool, Optional[dict[str, Any]]]:
    """Parse the judge's reply, fail-open. Returns ``(verdict, reason, parse_failed, wait_directive)``.

    ``parse_failed`` flags non-JSON output so callers can auto-pause after N in a row.
    ``wait_directive`` is ``{"session_id"}`` / ``{"pid"}`` / ``{"seconds"}`` for a ``wait``
    verdict; a wait with no target is downgraded to ``continue``. Accepts ``{"verdict": ...}`` and
    the legacy ``{"done": <bool>}`` shape.
    """
    if not raw:
        return "continue", "judge returned empty response", True, None
    data = _extract_json_object(raw)
    if data is None:
        return "continue", f"judge reply was not JSON: {_truncate(raw, 200)!r}", True, None

    reason = str(data.get("reason") or "").strip() or "no reason provided"
    verdict_raw = data.get("verdict")
    if isinstance(verdict_raw, str):
        verdict = verdict_raw.strip().lower().replace("-", "_").replace(" ", "_")
    else:
        done_val = data.get("done")
        done = done_val.strip().lower() in {"true", "yes", "1", "done"} if isinstance(done_val, str) else bool(done_val)
        verdict = "done" if done else "continue"
    if verdict not in {"done", "blocked", "needs_user", "needs_external", "continue", "wait"}:
        verdict = "continue"
    if verdict != "wait":
        return verdict, reason, False, None

    def _first_int(*keys: str) -> Optional[int]:
        for k in keys:
            try:
                iv = int(data[k]) if data.get(k) is not None else 0
            except (TypeError, ValueError):
                continue
            if iv > 0:
                return iv
        return None

    # Only a timed back-off: the judge never parks the goal on a process (a pid/session target is a
    # heuristic process wait; explicit ``/goal wait <pid|session>`` from the user is the only one).
    seconds = _first_int("wait_for_seconds", "seconds", "wait_seconds")
    if seconds is not None:
        return "wait", reason, False, {"seconds": seconds}
    return "continue", f"{reason} (wait verdict had no target — continuing)", False, None


def _call_goal_judge_llm(call_llm, system_prompt: str, user_prompt: str, timeout: Optional[float]) -> str:
    """Route through call_llm so auxiliary.goal_judge.* config (provider/model, extra_body,
    reasoning_effort, retries) all apply. Returns the raw reply text."""
    # See #35566.
    resp = call_llm(
        task="goal_judge",
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        temperature=0, max_tokens=_goal_judge_max_tokens(), timeout=timeout,
    )
    try:
        return resp.choices[0].message.content or ""
    except Exception:
        return ""


def judge_goal(
    goal: str,
    last_response: str,
    *,
    timeout: Optional[float] = None,
    subgoals: Optional[list[str]] = None,
    contract: Optional[GoalContract] = None,
    progress_state: Optional[GoalState] = None,
) -> tuple[str, str, bool, Optional[dict[str, Any]], bool]:
    """Ask the auxiliary model whether the goal is satisfied.

    Returns ``(verdict, reason, parse_failed, wait_directive, transport_failed)``; verdict is done /
    blocked / needs_user / needs_external / continue / wait / skipped. ``parse_failed`` means unusable output; transport
    errors set ``transport_failed`` instead and fail-open to ``continue``.
    """
    if not goal.strip():
        return "skipped", "empty goal", False, None, False
    if not last_response.strip():
        return "continue", "empty response (nothing to evaluate)", False, None, False
    if timeout is None:
        timeout = _goal_judge_timeout()   # the declared default is the config key, not the constant

    try:
        from agent.auxiliary_client import call_llm
        from agent.auxiliary_unavailable import AuxiliaryClientUnavailable
    except Exception as exc:
        logger.debug("goal judge: auxiliary client import failed: %s", exc)
        return "continue", "auxiliary client unavailable", False, None, False

    # Prompt priority: contract > subgoals > plain. With both, subgoals fold into the contract
    # block as extra criteria so the judge sees a single source of truth.
    clean_subgoals = [s.strip() for s in (subgoals or []) if s and s.strip()]
    common = dict(
        goal=_truncate(goal, 2000),
        response=report_excerpt(last_response, _JUDGE_RESPONSE_SNIPPET_CHARS),
        current_time=safe_strftime(datetime.now(tz=UTC).astimezone(), "%Y-%m-%d %H:%M:%S %Z"),
    )
    if progress_state is not None:
        common["response"] = numbered_report(common["response"])
    if contract is not None and not contract.is_empty():
        contract_block = contract.render_block()
        if clean_subgoals:
            contract_block = f"{contract_block}\n{_render_extra_criteria(clean_subgoals)}"
        prompt = JUDGE_USER_PROMPT_WITH_CONTRACT_TEMPLATE.format(contract_block=_truncate(contract_block, 2500), **common)
    elif clean_subgoals:
        subgoals_block = "\n".join(f"- {i}. {text}" for i, text in enumerate(clean_subgoals, start=1))
        prompt = JUDGE_USER_PROMPT_WITH_SUBGOALS_TEMPLATE.format(subgoals_block=_truncate(subgoals_block, 2000), **common)
    else:
        prompt = JUDGE_USER_PROMPT_TEMPLATE.format(**common)
        shape_hint = _GOAL_SHAPE_HINTS.get(_classify_goal_shape(goal), "")
        prompt = prompt + shape_hint

    try:
        system = JUDGE_SYSTEM_PROMPT
        if progress_state is not None:
            system = _JUDGE_POLICY + PROGRESS_RULES
            prompt += progress_prompt(progress_state)
        raw = _call_goal_judge_llm(call_llm, system, prompt, timeout)
    except AuxiliaryClientUnavailable as exc:
        # No client at all (e.g. a dead Nous refresh token): name the cause so the user is sent to
        # re-authenticate, not to context-length / model debugging (#42177). Still fails open.
        logger.info("goal judge: auxiliary client unavailable (%s) — falling through to continue", exc)
        return "continue", f"goal_judge auxiliary client unavailable: {exc}", False, None, True
    except Exception as exc:
        logger.info("goal judge: API call failed (%s) — falling through to continue", exc)
        return "continue", f"judge error: {type(exc).__name__}", False, None, True

    verdict, reason, parse_failed, wait_directive = _parse_judge_response(raw)
    if progress_state is not None and not parse_failed:
        reconcile(progress_state, report_excerpt(last_response, _JUDGE_RESPONSE_SNIPPET_CHARS),
                  _extract_json_object(raw) or {})
    logger.info("goal judge: verdict=%s reason=%s%s", verdict, _truncate(reason, 120),
                f" wait={wait_directive}" if wait_directive else "")
    return verdict, reason, parse_failed, wait_directive, False


def count_active_delegations(session_id: Optional[str]) -> int:
    """Async delegation units of this session whose result is still owed (fail-safe 0). A unit stops
    counting the moment its completion is handed to the parent's delivery queue, so the turn that
    delivers the LAST result always sees 0 here and the goal resumes (no lost wake).

    With no in-process record (a restart), the durable ledger's running rows for the session stand in."""
    if not session_id:
        return 0
    try:
        from agent.subagents.background import owed_result_count
        live = int(owed_result_count(parent_session_id=str(session_id)))
    except Exception:  # health: allow BLE001 -- an unreadable live count is 0, as it always was
        live = 0
    if live:
        return live
    try:
        from hermes_cli.goals.liveness import durable_delegation_count

        return durable_delegation_count(str(session_id))
    except Exception:  # health: allow BLE001 -- an unreadable ledger owes nothing it can prove
        return 0


# `/goal <text>` kicks the loop by sending the goal as the next user turn. When that text IS what
# the user just said (a pasted handoff note, a plan the agent already has), re-sending it makes the
# agent spend a turn deciding it is a replay (11 API calls, 6 min, in one run) and duplicates ~2k
# tokens of context. The pointer is used only when the goal is substantially the WHOLE last
# message: a short goal that merely appears inside a longer one ("ship the API" after a message
# offering API or UI work) selects one option, and two different goals must not kick identically.
GOAL_ALREADY_SEEN_KICK = "[Goal set] Continue with the goal you were just given; there is no need to re-read it."
_GOAL_REPASTE_MIN_CHARS = 400
_GOAL_REPASTE_MIN_SHARE = 0.8


def goal_kick_prompt(goal: str, last_user_message: Any) -> str:
    """The goal text, or ``GOAL_ALREADY_SEEN_KICK`` when ``last_user_message`` is essentially that text."""
    content = last_user_message
    if isinstance(content, list):
        content = " ".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
    goal_norm, last_norm = " ".join(str(goal or "").split()), " ".join(str(content or "").split())
    if (
        len(goal_norm) >= _GOAL_REPASTE_MIN_CHARS
        and goal_norm in last_norm
        and len(goal_norm) >= _GOAL_REPASTE_MIN_SHARE * len(last_norm)
    ):
        return GOAL_ALREADY_SEEN_KICK
    return goal


def last_user_message_content(history: Any) -> Any:
    """Content of the newest ``role == "user"`` message in an OpenAI-shaped history, else ``""``."""
    for msg in reversed(history or []):
        if isinstance(msg, dict) and msg.get("role") == "user":
            return msg.get("content")
    return ""


def last_user_message_from_db(session_id: Optional[str]) -> Any:
    """Newest user message of ``session_id`` from the session store (gateway/TUI surfaces have no live
    history object at slash-command time); ``""`` on any error."""
    if not session_id:
        return ""
    try:
        from persistence.conversation.messages import TranscriptRead

        db = _get_session_db()
        if db is None:
            return ""
        rows = db.messages.read_transcript(str(session_id), TranscriptRead(limit=20, latest=True))
        return last_user_message_content([row.as_wire_row() for row in rows])
    except Exception:
        return ""


def gather_background_processes(task_id: Optional[str] = None, *, owner_task_id: Optional[str] = None) -> list[dict[str, Any]]:
    """Fail-safe snapshot of RUNNING ``process_registry`` sessions; ``[]`` on any error. NOT a /goal
    input: background processes never hold, park or wake the goal loop (``evaluate_after_turn``
    ignores them); only an explicit ``/goal wait <pid|session>`` does.

    ``owner_task_id`` restricts the snapshot to processes the goal's OWN session spawned. The registry's
    ``task_id`` is the container key, which collapses to one value for every agent in the process, so
    without this filter a fan-out parent's judge saw every subagent's pollers and parked the goal on a
    grandchild's ``proc_*`` session (one run: 7 of 7 root verdicts were WAIT on child-owned processes;
    parked 3 h 22 min at the end while nothing of its own was running)."""
    try:
        from terminal_backends.process_registry import process_registry

        sessions = process_registry.list_sessions(task_id=task_id) or []
    except Exception as exc:
        logger.debug("gather_background_processes failed: %s", exc)
        return []
    running = [s for s in sessions if isinstance(s, dict) and s.get("status") != "exited"]
    if owner_task_id:
        running = [s for s in running if str(s.get("owner_task_id") or s.get("task_id") or "") == str(owner_task_id)]
    return running


def draft_contract(objective: str, *, timeout: Optional[float] = None) -> Optional[GoalContract]:
    """Expand a plain-language objective into a completion contract via the ``goal_judge`` auxiliary
    task (a side LLM call, not a conversation turn). None when unavailable or unparseable."""
    objective = (objective or "").strip()
    if not objective:
        return None
    if timeout is None:
        # The declared default for this path is the config key, not the module constant — see
        # _goal_judge_timeout (#91022).
        # Same config-backed default as judge_goal (#91022).
        timeout = _goal_judge_timeout()

    try:
        from agent.auxiliary_client import call_llm
    except Exception as exc:
        logger.debug("goal draft: auxiliary client import failed: %s", exc)
        return None

    try:
        raw = _call_goal_judge_llm(call_llm, DRAFT_CONTRACT_SYSTEM_PROMPT, f"Objective:\n{_truncate(objective, 4000)}", timeout)
    except Exception as exc:
        logger.info("goal draft: API call failed (%s)", exc)
        return None

    data = _extract_json_object(raw)
    if not isinstance(data, dict):
        logger.debug("goal draft: reply was not JSON: %r", _truncate(raw, 200))
        return None
    contract = GoalContract.from_dict(data)
    return None if contract.is_empty() else contract


# ── GoalManager — the orchestration surface CLI + gateway talk to ──────

def _decision(status, should_continue: bool, prompt: Optional[str], verdict: str, reason: str, message: str) -> dict[str, Any]:
    return {"status": status, "should_continue": should_continue, "continuation_prompt": prompt,
            "verdict": verdict, "reason": reason, "message": message}


# Paused goals stay paused until the user resumes them; every surface's paused row names this.
GOAL_RESUME_HINT = "/goal resume to continue"
# A budget pause's paused_reason starts with this; Desktop's Continue button keys on it (goal-display-state.ts).
BUDGET_PAUSE_PREFIX = "turn budget exhausted"
# A judge pause records why in paused_reason; Desktop's goal badge keys on both (goal-display-state.ts).
UNACHIEVABLE_PAUSE_PREFIX = "judged unachievable: "
NEEDS_USER_PAUSE_PREFIX = "waiting on you: "
NEEDS_USER_HINT = "waiting on you — resumes when you reply that it is done, or /goal resume"
BLOCKED_VERDICTS = frozenset({"blocked", "needs_user", "needs_external"})
# Idle verify-turn delays after a needs_external pause and after each failed automatic check; past the
# last, it holds. Surfaces without an idle tick count reply checks instead.
BLOCKER_RECHECK_DELAYS = (120, 300, 600)
MAX_BLOCKER_CHECKS = len(BLOCKER_RECHECK_DELAYS)


_JUDGE_CONFIG_HINT = (
    "~/.hermes/config.yaml:\n  auxiliary:\n    goal_judge:\n      provider: {provider}\n      model: {model}\n"
    "Then /goal resume to continue."
)


_identity = asdict  # Snapshot every field, including concurrent gate and progress edits.


class GoalManager:
    """Per-session goal state, judging and continuation decisions."""

    def __init__(self, session_id: str, *, default_max_turns: int = DEFAULT_MAX_TURNS):
        self.session_id = session_id
        self.default_max_turns = int(default_max_turns or DEFAULT_MAX_TURNS)
        self._state: Optional[GoalState] = load_goal(session_id)
        self._judged: Optional[dict[str, Any]] = None
        self.superseded = False

    @contextlib.contextmanager
    def unless_replaced(self):
        """Saves inside are skipped (``superseded`` set) once another writer replaced this goal, e.g. a
        local mid-turn ``/goal <text>`` while a slow judge ran: the stale verdict never overwrites it."""
        self._judged = _identity(self._state) if self._state is not None else None
        try:
            yield
        finally:
            self._judged = None

    def refresh(self) -> None:
        """Re-read state from the DB (another writer, e.g. a tool, moved it; a compression moved it on)."""
        self.session_id = rotation.live_session(_get_session_db(), self.session_id, _meta_key)
        self._state = load_goal(self.session_id)

    # --- introspection ------------------------------------------------

    @property
    def state(self) -> Optional[GoalState]:
        return self._state

    def is_active(self) -> bool:
        return self._state is not None and self._state.status == "active"

    def has_goal(self) -> bool:
        return self._state is not None and self._state.status in {"active", "paused"}

    def awaiting_user(self) -> bool:
        """Paused by a needs-user verdict whose blocker checks are not used up (those resume by themselves)."""
        s = self._state
        return s is not None and s.status == "paused" and (s.paused_reason or "").startswith(NEEDS_USER_PAUSE_PREFIX)

    def judges_after_turn(self) -> bool:
        """Every surface's post-turn hook runs ``evaluate_after_turn`` when this holds."""
        return self.is_active() or self.awaiting_user()

    def blocker_check_due(self) -> bool:
        # Legacy needs_user rows also have timers. Only an explicit external check may run unattended.
        s = self._state
        return (s is not None and s.last_verdict == "needs_external" and self.awaiting_user()
                and 0 < s.next_blocker_check_at <= time.time())

    def has_contract(self) -> bool:
        return self._state is not None and self._state.has_contract()

    def status_line(self) -> str:
        s = self._state
        if s is None or s.status == "cleared":
            return "No active goal. Set one with /goal <text>."
        turns = f"{s.turns_used}/{s.max_turns} turns"
        sub = f", {len(s.subgoals)} subgoal{'s' if len(s.subgoals) != 1 else ''}" if s.subgoals else ""
        con = ", contract" if self.has_contract() else ""
        gat = f", {len(s.gates)} gate{'s' if len(s.gates) != 1 else ''}" if s.gates else ""
        meta = f"{turns}{sub}{con}{gat}"
        if s.status == "active":
            if s.waiting_on_session and _session_waiting(s.waiting_on_session):
                return f"⏳ Goal (parked on {s.waiting_reason or f'session {s.waiting_on_session}'}, {meta}): {s.goal}"
            if s.waiting_on_pid and _pid_alive(s.waiting_on_pid):
                return f"⏳ Goal (parked on {s.waiting_reason or f'pid {s.waiting_on_pid}'}, {meta}): {s.goal}"
            if s.waiting_until and time.time() < s.waiting_until:
                remaining = int(s.waiting_until - time.time())
                wr = s.waiting_reason or f"{remaining}s"
                return f"⏳ Goal (parked {remaining}s — {wr}, {meta}): {s.goal}"
            return f"⊙ Goal (active, {meta}): {s.goal}"
        if s.status == "paused":
            if self.awaiting_user():
                return f"⏸ Goal ({NEEDS_USER_HINT}, {meta} — {(s.paused_reason or '')[len(NEEDS_USER_PAUSE_PREFIX):]}): {s.goal}"
            # Nothing else restarts this pause: name the way out ahead of the (often long,
            # width-truncated) reason, or a judge pause reads as permanent.
            extra = f" — {s.paused_reason}" if s.paused_reason else ""
            hint = (f"/goal continue for {s.max_turns} more turns"
                    if (s.paused_reason or "").startswith(BUDGET_PAUSE_PREFIX) else GOAL_RESUME_HINT)
            return f"⏸ Goal (paused — {hint}, {meta}{extra}): {s.goal}"
        if s.status == "done":
            return f"✓ Goal done ({meta}): {s.goal}"
        return f"Goal ({s.status}, {meta}): {s.goal}"

    # --- mutation -----------------------------------------------------

    def _save(self, *, new_blocker: bool = False) -> GoalState:
        state = self._state
        assert state is not None
        if self._judged is not None:
            db = _get_session_db()
            landed = rotation.claimed_write(db, self.session_id, _meta_key,
                rotation.matches_snapshot(GoalState.from_json, self._judged),
                lambda sid, raw: _write_goal(db, _meta_key(sid), state, new_blocker, expected=raw))
            self.superseded = landed is None
            if landed:
                self.session_id, self._judged = landed, _identity(state)  # a barrier may clear before the verdict is saved
            return state
        save_goal(self.session_id, state, new_blocker=new_blocker)
        return state

    def _require_goal(self, expected_title: str | None = None, expected_created_at: float | None = None) -> GoalState:
        if self._state is None or not self.has_goal():
            raise RuntimeError("no active goal")
        if expected_title not in (None, self._state.goal) or expected_created_at not in (None, self._state.created_at):
            raise ValueError("Goal changed. Reopen the editor to see the current goal.")  # same text set again: created_at differs
        return self._state

    def _require_active(self) -> GoalState:
        if self._state is None or self._state.status != "active":
            raise RuntimeError("no active goal to park")
        return self._state

    def _pause_state(self, reason: str) -> None:
        if self._state is None:
            return
        self._state.status = "paused"
        self._state.paused_reason = reason
        self._save(new_blocker=reason.startswith(NEEDS_USER_PAUSE_PREFIX))

    def _pause_decision(self, paused_reason: str, verdict: str, reason: str, message: str) -> dict[str, Any]:
        self._pause_state(paused_reason)
        return _decision("paused", False, None, verdict, reason, message)

    def set(self, goal: str, *, max_turns: Optional[int] = None, contract: Optional[GoalContract] = None) -> GoalState:
        goal = (goal or "").strip()
        if not goal:
            raise ValueError("goal text is empty")
        self._state = GoalState(
            goal=goal, status="active", turns_used=0, created_at=time.time(), last_turn_at=0.0,
            max_turns=int(max_turns) if max_turns else self.default_max_turns,
            contract=contract if contract is not None else GoalContract(),
        )
        return self._save()

    def edit(self, text: str, *, expected_title: str, expected_created_at: float | None = None) -> GoalState:
        """Edit the current objective without restarting the round or replacing a concurrent update."""
        state = self._require_goal(expected_title, expected_created_at)
        if not text.strip():
            raise ValueError("goal text is empty")
        def apply(goal: GoalState) -> None:
            goal.edited_round_key, goal.goal = goal_round_key(goal), text.strip()
        return self._mutate(state, apply)

    def _mutate(self, state: GoalState, apply: Callable[[GoalState], None], *, guarded: bool = True) -> GoalState:
        """Apply and save; guarded, a goal another writer replaced meanwhile is refused, never overwritten."""
        self.superseded = False  # this write's own verdict, not an earlier refusal's
        with self.unless_replaced() if guarded else contextlib.nullcontext():
            apply(state)
            self._save()
        if self.superseded:
            self.refresh()
            raise RuntimeError("Goal changed while saving. Try again.")
        return state

    def continue_after_edit(self, decision: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Discard a late verdict about the old objective, but still account for the turn."""
        self.session_id = rotation.live_session(_get_session_db(), self.session_id, _meta_key)  # edited after a compression
        previous, current = self._judged, load_goal(self.session_id)
        if not self._state or not previous or not current or not objective_changed_only(previous, _identity(current)):
            return None  # another change (including pause/resume or a replacement) wins
        # A passing gate may already have persisted this turn before the judge started.
        self._judged, self.superseded = _identity(current), False
        current.turns_used, current.last_turn_at = self._state.turns_used, self._state.last_turn_at
        current.gates = self._state.gates
        if decision.get("verdict") == "gate_failed":
            current.status, current.paused_reason = self._state.status, self._state.paused_reason
            self._state = current
            self._save()
            return dict(decision, continuation_prompt=self.next_continuation_prompt(queued=decision.get("continuation_prompt") or ""))
        self._state = current
        if current.turns_used >= current.max_turns:
            return self._budget_pause(current, "continue", "goal edited")
        self._save()
        return _decision("active", True, self.next_continuation_prompt(), "continue", "goal edited", "")

    def set_contract(self, contract: GoalContract) -> Optional[GoalState]:
        """Attach or replace the completion contract on the active goal."""
        if self._state is None:
            return None
        self._state.contract = contract or GoalContract()
        self._state.evidence.clear()
        return self._save()

    def pause(self, reason: str = "user-paused") -> Optional[GoalState]:
        if not self._state:
            return None
        self._state.status = "paused"
        self._state.paused_reason = reason
        self._state.clear_wait()   # a wait barrier is meaningless once paused
        return self._save()

    def resume(self, *, reset_budget: Optional[bool] = None, max_turns: Optional[int] = None) -> Optional[GoalState]:
        """Reactivate with the remaining turns unless exhausted or given a new budget."""
        if not self._state:
            return None
        if max_turns:
            self._state.max_turns = int(max_turns)
        self._state.status = "active"
        self._state.paused_reason = None
        self._state.resumed_at = time.time()
        self._state.clear_wait()   # resuming starts fresh
        self._state.blocker_checks, self._state.next_blocker_check_at = 0, 0.0
        self._state.blocker_verify_pending = False
        # User resumes invalidate stale judges and queued continuations even when
        # the budget carries over. Automatic blocker checks stay in the same round.
        if reset_budget is not False:
            self._state.round += 1
            self._state.edited_round_key = ""
            if reset_budget or max_turns or self._state.turns_used >= self._state.max_turns:
                self._state.turns_used = 0
        return self._save()

    def clear(self) -> None:
        if self._state is None:
            return
        self._state.status = "cleared"
        self._save()
        self._state = None

    def mark_done(self, reason: str) -> None:
        if not self._state:
            return
        self._state.status = "done"
        self._state.last_verdict = "done"
        self._state.last_reason = reason
        self._save()

    # --- /goal add|remove|subgoals user controls ---------------------------------------

    def add_subgoal(self, text: str, *, expected_title: str | None = None, expected_created_at: float | None = None) -> str:
        """Append a user-added criterion; ``expected_*`` refuse it for a goal replaced meanwhile."""
        state = self._require_goal(expected_title, expected_created_at)
        text = (text or "").strip()
        if not text:
            raise ValueError("subgoal text is empty")
        guarded = expected_title is not None or expected_created_at is not None
        self._mutate(state, lambda goal: goal.subgoals.append(text), guarded=guarded)
        return text

    def _pop_item(self, attr: str, index_1based: int):
        items = getattr(self._require_goal(), attr)
        idx = int(index_1based) - 1
        if idx < 0 or idx >= len(items):
            raise IndexError(f"index out of range (1..{len(items)})")
        removed = items.pop(idx)
        if attr == "subgoals":
            self._require_goal().evidence.pop(removed, None)
            self._require_goal().criteria_initialized = True
        self._save()
        return removed

    def _clear_items(self, attr: str) -> int:
        state = self._require_goal()
        prev = len(getattr(state, attr))
        setattr(state, attr, [])
        if attr == "subgoals":
            state.evidence.clear()
            state.criteria_initialized = True
        self._save()
        return prev

    def remove_subgoal(self, index_1based: int) -> str:
        """Remove a subgoal by 1-based index. Returns the removed text."""
        return self._pop_item("subgoals", index_1based)

    def clear_subgoals(self) -> int:
        """Wipe all subgoals. Returns the previous count."""
        return self._clear_items("subgoals")

    def render_subgoals(self) -> str:
        """Public helper for the /goal add|remove|subgoals forms."""
        if self._state is None:
            return "(no active goal)"
        return self._state.render_subgoals_block() or "(no subgoals — use /goal add <criterion> to add criteria)"

    # --- /goal gate quality gates ---------------------------------------

    def add_gate(self, command: str, *, timeout_seconds: Optional[int] = None, max_retries: Optional[int] = None,
                 freeze: Optional[list[str]] = None) -> GoalGate:
        """Append a quality-gate command; raises ``RuntimeError`` without ``has_goal()``. ``freeze``
        paths are hashed now, in the workspace the gate runs in; a later change fails the gate."""
        state = self._require_goal()
        command = (command or "").strip()
        if not command:
            raise ValueError("gate command is empty")
        frozen: dict[str, str] = {}
        if freeze:
            cwd, refusal = _gate_workspace()
            if refusal:
                raise ValueError(f"cannot freeze: {refusal}")
            for path in freeze:
                try:
                    frozen[path] = freeze_digest(path, cwd, adding=True)
                except OSError as exc:
                    raise ValueError(f"cannot freeze {path}: {exc}") from exc
        gate = GoalGate(
            command=command,
            timeout_seconds=int(timeout_seconds) if timeout_seconds else DEFAULT_GATE_TIMEOUT_SECONDS,
            max_retries=int(max_retries) if max_retries else DEFAULT_GATE_MAX_RETRIES,
            frozen=frozen,
        )
        state.gates.append(gate)
        self._save()
        return gate

    def remove_gate(self, index_1based: int) -> str:
        """Remove a gate by 1-based index. Returns the removed command."""
        return self._pop_item("gates", index_1based).command

    def clear_gates(self) -> int:
        """Remove all gates. Returns the previous count."""
        return self._clear_items("gates")

    def render_gates(self) -> str:
        """Public helper for the /goal gate slash command."""
        if self._state is None:
            return "(no active goal)"
        if not self._state.gates:
            return "(no quality gates — use /goal gate add <command> to require one)"
        lines = []
        for i, g in enumerate(self._state.gates, start=1):
            status = ""
            if g.last_exit_code == 0:
                status = " ✓ passing"
            elif g.last_exit_code is not None:
                status = f" ✗ failing (exit {g.last_exit_code}, attempt {g.attempts}/{g.max_retries})"
            lock = f" (frozen: {', '.join(g.frozen)})" if g.frozen else ""
            lines.append(f"- {i}. $ {g.command}{lock}{status}")
        return "\n".join(lines)

    def _check_gates(self) -> Optional[dict[str, Any]]:
        """Run quality gates in order; return a decision dict on failure.

        Every eligible boundary re-executes a failed gate. A git HEAD+porcelain fingerprint used to
        replay the recorded failure when "nothing changed", but porcelain sees neither the contents
        of an untracked or already-modified file nor inputs outside the repo, so a repaired input
        was replayed as still-failing until retry exhaustion paused the goal (#110649). The
        retry cap below still bounds a genuinely stuck red suite.
        """
        state = self._state
        if state is None or not state.gates:
            return None

        gate_cwd, refusal = _gate_workspace()
        if refusal:
            return self._pause_decision(
                f"quality gates not run: {refusal}", "gate_failed", f"gates not run: {refusal}",
                f"⏸ Goal paused — quality gates not run: {refusal}. Fix the workspace or "
                f"/goal gate remove the gates, then /goal resume.",
            )
        for gate in state.gates:
            changed = gate.changed_frozen_paths(gate_cwd)
            if changed:
                # Not run: whatever it printed would be judging a test the agent rewrote.
                passed, exit_code, tail = False, -1, (
                    f"[gate not run: frozen path(s) changed since the gate was added: {', '.join(changed)}. "
                    "Restore them exactly (for example `git checkout -- <path>`); this gate cannot pass "
                    "while a file it freezes differs. Fix the code under test, not the check.]")
            else:
                passed, exit_code, tail = run_gate(gate, cwd=gate_cwd)
                # Re-check after the run: catches a frozen file left changed by the time the
                # command exits. A swap restored before exit is not caught (that needs a snapshot).
                changed = gate.changed_frozen_paths(gate_cwd) if passed else []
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
                return self._pause_decision(
                    f"quality gate exhausted {gate.attempts - 1} retries: $ {gate.command}",
                    "gate_failed", f"gate exhausted retries: $ {gate.command}",
                    f"⏸ Goal paused — quality gate still failing after "
                    f"{gate.max_retries} retries: $ {gate.command} "
                    f"({failure}). Fix it manually or /goal gate remove it, "
                    f"then /goal resume.",
                )

            self._save()
            prompt = gate.failure_prompt(state.goal)
            return _decision(
                "active", True, prompt, "gate_failed",
                f"gate failed ({failure}): $ {gate.command}",
                f"✗ Quality gate failed ({failure}; {state.turns_used}/{state.max_turns} turns, "
                f"attempt {gate.attempts}/{gate.max_retries}): $ {gate.command}",
            )

        self._save()
        return None

    # --- /goal wait barrier -------------------------------------------

    def _park(self, reason: str, **barrier) -> GoalState:
        state = self._require_active()
        state.clear_wait()
        for k, v in barrier.items():
            setattr(state, k, v)
        state.waiting_reason = (reason or "").strip() or None
        state.waiting_since = time.time()
        return self._save()

    def wait_on(self, pid: int, reason: str = "") -> GoalState:
        """Park the goal loop until a background PID exits (no turn burned, no judge call). For a
        process with a watch/notify trigger prefer ``wait_on_session``. Requires an active goal."""
        self._require_active()
        pid = int(pid)
        if pid <= 0:
            raise ValueError("pid must be a positive integer")
        if not _pid_alive(pid):
            raise ValueError("pid is not alive on this host")
        return self._park(reason, waiting_on_pid=pid)

    def wait_on_session(self, session_id: str, reason: str = "") -> GoalState:
        """Park on a process_registry session's OWN trigger: exit OR ``watch_patterns`` match. The
        right barrier for a long-lived watcher/poller that signals mid-run and may never exit."""
        self._require_active()
        session_id = str(session_id or "").strip()
        if not session_id:
            raise ValueError("session_id must be a non-empty string")
        return self._park(reason, waiting_on_session=session_id)

    def wait_for_seconds(self, seconds: int, reason: str = "", *, on_delegations: int = 0) -> GoalState:
        """Park until ``seconds`` from now (backoff/cooldown waits with no process to track). With
        ``on_delegations`` the wait is FOR those live delegation batches: it also lifts as soon as
        fewer are live (a batch result came back), so the loop re-judges with the result in hand
        instead of sleeping out a 20-minute timer (independent review: results arrived with 1,199 s
        left on the timer and nothing re-judged)."""
        self._require_active()
        seconds = int(seconds)
        if seconds <= 0:
            raise ValueError("seconds must be a positive integer")
        return self._park(reason, waiting_until=time.time() + seconds, waiting_on_delegations=max(0, int(on_delegations)))

    def stop_waiting(self) -> bool:
        """Clear any active wait barrier (pid / session / time). Returns True if one was cleared."""
        s = self._state
        if s is None or (s.waiting_on_pid is None and s.waiting_on_session is None and not s.waiting_until):
            return False
        s.clear_wait()
        self._save()
        return True

    def is_waiting(self, *, resuming: bool = False) -> bool:
        """True iff a barrier is set AND not yet satisfied. A satisfied barrier is cleared here
        (lazy auto-clear) so the next evaluation resumes normal judging.

        A pid/session barrier also expires after ``_MAX_BARRIER_WAIT_S``: a watcher or poller that never
        exits would otherwise park the goal indefinitely (one run sat 3 h 22 min on a poller that outlived
        the work it was polling). Those rules live in ``wait_wake.barrier_still``, which an idle owner reads
        WITHOUT clearing: it settles the barrier only once the wake it decided on actually ran."""
        from hermes_cli.goals.wait_wake import barrier_still

        still = barrier_still(self.session_id, self._state, resuming=resuming)
        if not still:
            self.stop_waiting()
        return bool(still)

    # --- the main entry point called after every turn -----------------

    def _waiting_decision(self, state: GoalState) -> dict[str, Any]:
        if state.waiting_on_session is not None:
            tgt = f"session {state.waiting_on_session}"
        elif state.waiting_on_pid is not None:
            tgt = f"pid {state.waiting_on_pid}"
        else:
            tgt = f"{max(0, int(state.waiting_until - time.time()))}s remaining"
        reason = state.waiting_reason or tgt
        return _decision("active", False, None, "waiting", reason, f"⏳ Goal parked — waiting on {tgt}: {reason}")

    def _apply_wait_directive(self, wait_directive: dict[str, Any], reason: str) -> Optional[dict[str, Any]]:
        """Judge said WAIT (a timed back-off): set the barrier and park. The counted turn stands (the
        judge ran) but no continuation fires; the loop resumes once the deadline passes. ``None`` =
        no usable target, so the caller continues instead."""
        seconds = int(wait_directive.get("seconds") or 0)
        if seconds <= 0:
            return None
        self.wait_for_seconds(seconds, reason=reason)
        return _decision("active", False, None, "wait", reason, f"⏳ Goal parked (judge) — waiting on {seconds}s: {reason}")

    def _subagents_decision(self, live: int) -> dict[str, Any]:
        reason = f"{live} subagent batch(es) still running"
        return _decision("active", False, None, "subagents", reason,
                         f"⏳ Goal holding — {reason}; it resumes when their results arrive.")

    def _budget_pause(self, state: GoalState, verdict: str, reason: str, note: str = "") -> dict[str, Any]:
        return self._pause_decision(
            f"{BUDGET_PAUSE_PREFIX} ({state.turns_used}/{state.max_turns})", verdict, reason,
            f"⏸ Goal paused — {state.turns_used}/{state.max_turns} turns used{note}. "
            f"Use /goal continue for {state.max_turns} more turns (or /goal continue <N>), or /goal clear to stop.",
        )

    def start_blocker_verify(self) -> dict[str, Any]:
        """A due idle re-check: one short goal turn (on the goal's budget) in which the agent verifies the
        blocker with its tools and does nothing else; ``check_blocker`` judges that turn's report. The
        turn's deadline is the next check time: a verify turn still pending then never reported (failed,
        interrupted, or a restart lost it) and counts as a failed check."""
        state = self._state
        if state is None or not self.blocker_check_due():
            return _decision(state.status if state else None, False, None, "inactive", "no blocker check due", "")
        if count_active_delegations(self.session_id):
            return _decision("paused", False, None, "subagents", "waiting for results", "")
        blocker = (state.paused_reason or "")[len(NEEDS_USER_PAUSE_PREFIX):]
        if state.blocker_verify_pending:
            return self._blocker_miss(state, blocker, "the verify turn never reported")
        if state.turns_used >= state.max_turns:
            return self._budget_pause(state, "needs_user", "no turn left to check the blocker")
        state.blocker_verify_pending = True
        state.next_blocker_check_at = time.time() + BLOCKER_RECHECK_DELAYS[state.blocker_checks]
        self._save()
        return _decision("paused", True, BLOCKER_VERIFY_PROMPT_TEMPLATE.format(goal=state.goal, blocker=blocker),
                         "verify", blocker,
                         f"⟳ Checking whether the blocker is cleared ({state.blocker_checks + 1}/{MAX_BLOCKER_CHECKS})…")

    def abandon_blocker_verify(self, *, verify_at: float = 0.0) -> dict[str, Any]:
        """The queued verify turn failed, was interrupted or answered nothing: a failed check, and the
        next one is scheduled (or the goal holds) without waiting for the turn's deadline."""
        state = self._state
        if (verify_at <= 0 or state is None or not self.awaiting_user() or not state.blocker_verify_pending
                or state.last_verdict != "needs_external" or state.next_blocker_check_at != verify_at):
            return _decision(state.status if state else None, False, None, "inactive", "no verify turn pending", "")
        state.blocker_verify_pending = False
        return self._blocker_miss(state, (state.paused_reason or "")[len(NEEDS_USER_PAUSE_PREFIX):],
                                  "the verify turn did not finish")

    def _blocker_miss(self, state: GoalState, blocker: str, reason: str) -> dict[str, Any]:
        """One counted failed check: the next is scheduled, or the last turns the pause into a plain hold."""
        state.blocker_verify_pending = False
        state.blocker_checks += 1
        if state.blocker_checks >= MAX_BLOCKER_CHECKS:
            state.next_blocker_check_at = 0.0
            return self._pause_decision(
                f"still blocked after {state.blocker_checks} checks: {blocker}", "needs_user", reason,
                f"⏸ Still waiting on you after {state.blocker_checks} checks — the goal holds until /goal resume.")
        if state.last_verdict == "needs_external":
            state.next_blocker_check_at = time.time() + BLOCKER_RECHECK_DELAYS[state.blocker_checks]
        self._save()
        return _decision("paused", False, None, "needs_user", reason, "")

    def check_blocker(self, last_response: str = "", *, user_message: str = "", verify_at: float = 0.0,
                      count_miss: bool = True) -> dict[str, Any]:
        """Only this turn's admitted human text or the exact outstanding external probe is evidence.

        A pending probe is not proof this turn was the probe: notifications and other viewers can
        interleave. The scheduled deadline identifies the attempt, including across viewer RPCs.
        Never read a prior user-role row: notifications and goal reminders also use that role.
        """
        state = self._state
        if state is None or not self.awaiting_user():
            return _decision(state.status if state else None, False, None, "inactive", "not waiting on the user", "")
        blocker = (state.paused_reason or "")[len(NEEDS_USER_PAUSE_PREFIX):]
        verify = (state.last_verdict == "needs_external" and state.blocker_verify_pending
                  and state.next_blocker_check_at > 0 and verify_at == state.next_blocker_check_at)
        if verify_at and not verify:
            return _decision(state.status, False, None, "superseded", "external check no longer current", "")
        if verify:
            criterion = "A read-only tool check proves this external condition. No user replied; never infer approval"
            evidence = f"External check report:\n{last_response}"
        elif isinstance(user_message, str) and user_message.strip():
            criterion = "This user's reply explicitly resolves the blocker. Never infer an answer or permission"
            evidence = f"User's reply:\n{user_message}"
            # A missing middle or trailing correction could reverse an apparent yes.
            if len(evidence) > _JUDGE_RESPONSE_SNIPPET_CHARS:
                return _decision("paused", False, None, "needs_user", blocker,
                                 "Goal still paused. Send a short answer or use /goal resume.")
        else:
            return _decision("paused", False, None, "needs_user", blocker, "")
        snapshot = _identity(state)
        verdict, reason, *_ = judge_goal(
            f"Evaluate ONLY this prerequisite: {criterion}: {blocker}\n"
            "Return done if the prerequisite alone is satisfied, even if the underlying work is unfinished. "
            "Otherwise return needs_user. Do not assess the whole project.", evidence)
        found = rotation.locate(_get_session_db(), self.session_id, _meta_key,
                                rotation.matches_snapshot(GoalState.from_json, snapshot))
        if found is None:
            self.refresh()
            self.superseded = True
            return _decision(self._state.status if self._state else None, False, None, "superseded",
                             "the goal changed while its blocker was checked", "")
        self.session_id = found[0]
        with self.unless_replaced():
            return self._apply_blocker_verdict(state, blocker, verdict, reason, verify=verify, count_miss=count_miss)

    def _apply_blocker_verdict(self, state: GoalState, blocker: str, verdict: str, reason: str, *,
                               verify: bool, count_miss: bool) -> dict[str, Any]:
        state.last_reason = reason
        if verify:
            state.blocker_verify_pending = False
            state.turns_used, state.last_turn_at = state.turns_used + 1, time.time()
        if verdict == "done":
            self.resume(reset_budget=False)
            if self.superseded:
                return _decision(None, False, None, "superseded", "the goal changed while its blocker was checked", "")
            if state.turns_used >= state.max_turns:
                # The verify turn spent the last turn: cleared, but no budget left to carry on.
                return self._budget_pause(state, "cleared", reason, " (blocker cleared)")
            if live := count_active_delegations(self.session_id):
                return self._subagents_decision(live)
            return _decision("active", True, self.next_continuation_prompt(), "cleared", reason,
                             "▶ Blocker cleared, resuming the goal.")
        if verify or count_miss:
            return self._blocker_miss(state, blocker, reason)
        self._save()
        return _decision("paused", False, None, "needs_user", reason, "")

    def evaluate_after_turn(
        self, last_response: str, *, user_initiated: bool = True,
        background_processes: Optional[list[dict[str, Any]]] = None,
        active_delegations: int = 0, count_reply_misses: bool = True,
        user_message: str = "", verify_at: float = 0.0, failure: str = "",
    ) -> dict[str, Any]:
        """Run gates + judge and update state. Return a decision dict (``status``, ``should_continue``,
        ``continuation_prompt``, ``verdict``, ``reason``, ``message``). Both real user prompts and our
        own continuations increment ``turns_used`` — both consume model budget.

        Work policy (every surface): while this session's subagents owe a result the goal HOLDS: no
        judge call, no turn counted, no continuation; the turn delivering the last result re-runs
        this and resumes. ``active_delegations`` is the caller's count (max'd with the manager's own).
        ``background_processes`` is accepted for old callers and ignored: background terminal
        processes never hold or wake the goal; an explicit ``/goal wait`` is the only process wait.
        ``failure`` is ``no_reply.failed_turn_reason``: an active goal pauses, unjudged and with no turn counted."""
        state = self._state
        if verify_at and not self.awaiting_user():
            return _decision(state.status if state else None, False, None, "superseded",
                             "external check no longer current", "")
        if self.awaiting_user():
            # A reply (or a queued verify turn) is a blocker check; ``count_reply_misses`` is False on a
            # surface whose idle verify turns are the automatic checks.
            return self.check_blocker(last_response, count_miss=count_reply_misses,
                                      user_message=user_message if user_initiated else "", verify_at=verify_at)
        if state is None or state.status != "active":
            return _decision(state.status if state else None, False, None, "inactive", "no active goal", "")

        # Parked on a live process or an unexpired deadline: quiesce without burning a turn.
        if self.is_waiting():
            return self._waiting_decision(state)
        del background_processes  # never a /goal input (see docstring)
        live = max(int(active_delegations or 0), count_active_delegations(self.session_id))
        if live > 0:
            return self._subagents_decision(live)
        if failure:
            paused_reason, notice = failed_turn_pause(failure)
            return self._pause_decision(paused_reason, "turn_failed", failure, notice)

        state.turns_used += 1
        state.last_turn_at = time.time()
        if not last_response.strip():  # the model ended the turn with no reply: nothing to judge
            return self._pause_decision("the model gave no reply", "no_reply", "empty response", NO_REPLY_PAUSE)

        # Gates run BEFORE the judge: a failing gate is deterministic evidence the goal is not done,
        # so the judge is skipped and the gate's output drives the next turn (same turn budget).
        gate_decision = self._check_gates()
        if gate_decision is not None:
            if gate_decision.get("should_continue") and state.turns_used >= state.max_turns:
                return self._budget_pause(state, "gate_failed", gate_decision.get("reason", ""), note=" (a quality gate is still failing)")
            return gate_decision

        verdict, reason, parse_failed, wait_directive, transport_failed = judge_goal(
            state.goal, last_response, subgoals=state.subgoals or None, progress_state=state,
            contract=state.contract if state.has_contract() else None,
        )
        state.last_verdict = verdict
        state.last_reason = reason
        # Parse failures reset on any usable reply INCLUDING transport errors, so a flaky network
        # doesn't trip the auto-pause meant for bad judge models; transport failures are counted
        # separately because persistent API errors (401, DNS) mean a broken config.
        state.consecutive_parse_failures = state.consecutive_parse_failures + 1 if parse_failed else 0
        state.consecutive_transport_failures = state.consecutive_transport_failures + 1 if transport_failed else 0

        if verdict == "wait" and wait_directive:
            if state.turns_used >= state.max_turns:
                # The turn went to the judge and it asked for a wait: parking would leave no turn to
                # continue on, so the budget pause wins over setting the barrier.
                return self._budget_pause(state, "wait", reason)
            parked = self._apply_wait_directive(wait_directive, reason)
            if parked is not None:
                return parked

        # BLOCKED / NEEDS_USER are NOT done: pause with the judge's reason instead of burning turns or
        # waving the goal through (#100954). Only an externally verifiable blocker gets idle probes.
        if verdict in {"needs_user", "needs_external"}:
            state.blocker_checks, state.blocker_verify_pending = 0, False
            state.next_blocker_check_at = time.time() + BLOCKER_RECHECK_DELAYS[0] if verdict == "needs_external" else 0.0
            return self._pause_decision(
                f"{NEEDS_USER_PAUSE_PREFIX}{reason}", verdict, reason,
                f"⏸ Goal waiting on you — paused: {reason} Reply once it's done and I'll check and resume, "
                "or /goal resume.",
            )
        if verdict == "blocked":
            return self._pause_decision(
                f"{UNACHIEVABLE_PAUSE_PREFIX}{reason}", "blocked", reason,
                f"🚫 Goal judged unachievable — paused: {reason} It stays paused until you /goal resume "
                "(e.g. once you've unblocked it), or /goal <new objective> to replace it.",
            )

        if verdict == "done":
            state.status = "done"
            self._save()
            return _decision("done", False, None, "done", reason, f"✓ Goal achieved: {reason}")

        # Persistent judge failures (API unreachable / unparseable output) auto-pause and point at the
        # goal_judge config so a broken judge can't burn the whole turn budget.
        n_tx, n_parse = state.consecutive_transport_failures, state.consecutive_parse_failures
        if n_tx >= DEFAULT_MAX_CONSECUTIVE_TRANSPORT_FAILURES:
            return self._pause_decision(
                f"judge API unreachable {n_tx} turns in a row (check auxiliary.goal_judge provider/key in config.yaml)",
                "continue", reason,
                f"⏸ Goal paused — judge API returned errors ({n_tx} turns). Check the goal_judge provider/key in "
                + _JUDGE_CONFIG_HINT.format(provider="deepseek", model="deepseek-flash"),
            )
        if n_parse >= DEFAULT_MAX_CONSECUTIVE_PARSE_FAILURES:
            return self._pause_decision(
                f"judge model returned unparseable output {n_parse} turns in a row", "continue", reason,
                f"⏸ Goal paused — the judge model ({n_parse} turns) isn't returning the required JSON verdict. "
                "Route the judge to a stricter model in "
                + _JUDGE_CONFIG_HINT.format(provider="openrouter", model="google/gemini-3-flash-preview"),
            )

        if state.turns_used >= state.max_turns:
            return self._budget_pause(state, "continue", reason)

        self._save()
        return _decision(
            "active", True, self.next_continuation_prompt(), "continue", reason,
            f"↻ Continuing toward goal ({state.turns_used}/{state.max_turns}): {reason}",
        )

    def next_continuation_prompt(self, *, queued: str = "") -> Optional[str]:
        s = self._state
        if not s or s.status != "active":
            return None
        if queued.startswith(CONTINUATION_PROMPT_GATE_FAILED_TEMPLATE.partition("{goal}")[0]):
            if failed := next((gate for gate in s.gates if gate.attempts), None):
                return failed.failure_prompt(s.goal)
        if s.has_contract():
            contract_block = s.contract.render_block()
            if s.subgoals:
                contract_block = f"{contract_block}\n{_render_extra_criteria(s.display_subgoals())}"
            return CONTINUATION_PROMPT_WITH_CONTRACT_TEMPLATE.format(goal=s.goal, contract_block=contract_block)
        if s.subgoals:
            return CONTINUATION_PROMPT_WITH_SUBGOALS_TEMPLATE.format(goal=s.goal, subgoals_block=s.render_subgoals_block())
        return CONTINUATION_PROMPT_TEMPLATE.format(goal=s.goal)

    def render_contract(self) -> str:
        """Public helper for the /goal show + /goal draft slash commands."""
        if self._state is None:
            return "(no active goal)"
        return self._state.contract.render_block() if self._state.has_contract() else (
            "(no completion contract — set one with /goal draft <objective> or inline field: value lines)")

__all__ = [
    "BLOCKED_VERDICTS",
    "CONTINUATION_PROMPT_TEMPLATE",
    "CONTINUATION_PROMPT_WITH_CONTRACT_TEMPLATE",
    "CONTINUATION_PROMPT_WITH_SUBGOALS_TEMPLATE",
    "DEFAULT_JUDGE_TIMEOUT",
    "DEFAULT_MAX_TURNS",
    "DRAFT_CONTRACT_SYSTEM_PROMPT",
    "GOAL_ALREADY_SEEN_KICK",
    "JUDGE_USER_PROMPT_TEMPLATE",
    "JUDGE_USER_PROMPT_WITH_CONTRACT_TEMPLATE",
    "JUDGE_USER_PROMPT_WITH_SUBGOALS_TEMPLATE",
    "GoalContract",
    "GoalGate",
    "GoalManager",
    "GoalState",
    "_EXPLORATORY_KEYWORDS",
    "_GOAL_SHAPE_HINTS",
    "_ILLUSTRATIVE_MARKERS",
    "_classify_goal_shape",
    "clear_goal",
    "count_active_delegations",
    "draft_contract",
    "gather_background_processes",
    "goal_kick_prompt",
    "judge_goal",
    "last_user_message_content",
    "last_user_message_from_db",
    "load_goal",
    "migrate_goal_to_session",
    "parse_contract",
    "run_gate",
    "save_goal",
]
