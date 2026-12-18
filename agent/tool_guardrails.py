"""Pure tool-call loop guardrail primitives.

The controller is side-effect free: it tracks per-turn tool-call observations
and returns decisions. Runtime code decides whether a decision becomes warning
guidance, a synthetic tool result, or a controlled turn halt.

A repeated IDENTICAL call never ends the turn on any surface: past the threshold the
decision is a ``steer`` that tells the model, inside the tool result, how many times it
made the call and that it must change approach or answer. The iteration budget is the
backstop for a model that ignores it (#96247).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import deque
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Mapping

from utils import safe_json_loads
from tools.results import (
    GUARDRAIL_REFUSAL_KEY, shape_failure_error, file_mutation_result_landed, has_failure_marker, is_guardrail_refusal, is_rate_limited,
    tool_may_have_side_effect)
from agent.tool_dispatch_helpers import _append_subdir_hint_to_multimodal
from session_rules.turns import _is_multimodal_tool_result


IDEMPOTENT_TOOL_NAMES = frozenset({
    "read_file", "search_files", "web_search", "web_extract", "session_search", "skill_view", "skills_list",
    "browser_snapshot", "browser_console", "browser_get_images",
    # Deferred-tool bridge lookups: a deterministic catalog query that always "succeeds", so only
    # the no-progress detector can see a search re-issued for a capability the catalog lacks.
    "tool_search", "tool_describe",
})

# Pollers: legitimately re-invoked with identical args; the identical-call NOTICE never fires.
STALL_GUARD_REPEATABLE_TOOLS = frozenset({"process_manage"})
_STALL_GUARD_REPEATABLE_SUFFIXES = ("_get_result", "_poll")  # generated / MCP poller conventions
# Nth consecutive identical (tool, args, result) call that fires the notice; 3 tolerates one double-check.
STALL_GUARD_IDENTICAL_CALL_THRESHOLD = 3
# Repeating multi-call cycles (A,B,A,B,... with identical args AND results) defeat the
# consecutive streak above — every alternation resets it, so a model replaying the same
# 2–4 call batch each iteration ran to the budget unflagged (port of can1357/oh-my-pi#10521,
# which widened their loop guard from single-call turns to whole tool-call batches).
# Longest cycle period detected; laps reuse the streak thresholds (notice at
# STALL_GUARD_IDENTICAL_CALL_THRESHOLD laps, halt at no_progress_block_after laps).
_STALL_GUARD_MAX_CYCLE_PERIOD = 4
# History window: enough for block_after laps of the longest cycle plus slack.
_STALL_GUARD_CYCLE_HISTORY = 64
# From the 2nd byte-identical repeat the duplicate payload becomes a reference stub; smaller results
# aren't worth it, errors never are. The args preview keeps WHAT was called if compression evicts the original.
IDENTICAL_RESULT_STUB_MIN_CHARS = 512
_RESULT_STUB_ARGS_PREVIEW_CHARS = 120

# Tools whose "failure" is normal work output (red test run, empty grep, page timeout).
# same_tool_failure (DIFFERENT commands) never halts these; only an exact-args replay with
# no intervening change, or an identical-result streak, can.
FAILURE_TOLERANT_TOOL_NAMES = frozenset({
    "terminal", "execute_code", "process_manage", "process", "browser_navigate", "web_extract",
})

# A successful call to one of these marks progress for every failing signature still counted
# this turn: the next retry is a new experiment (edit -> re-run), not a replay.
PROGRESS_RESET_TOOL_NAMES = frozenset({
    "write_file", "patch", "terminal", "execute_code", "browser_click", "browser_type", "browser_press",
    "browser_navigate", "process_manage", "process", "delegate_task", "send_message", "cronjob",
    "cronjob_manage", "todo", "todo_list", "memory", "skill_manage",
})

# ``action`` values that only read state: an identical-args call that succeeds with a changing
# result is observation (``delegate_task(action="list")``, ``cronjob(action="status")``), not a
# replayed side effect, so the successful-replay detector leaves it alone.
_READ_ONLY_ACTIONS = frozenset({
    "list", "status", "get", "show", "read", "view", "search", "poll", "wait", "log", "logs", "info", "describe",
})

_BOOL_FIELDS = ("warnings_enabled", "hard_stop_enabled", "non_interactive_hard_stop_enabled")
# Threshold field -> (nested section, nested key). The flat legacy key is the field name itself.
_THRESHOLD_SOURCES: dict[str, tuple[str, str]] = {
    "exact_failure_warn_after": ("warn_after", "exact_failure"),
    "same_tool_failure_warn_after": ("warn_after", "same_tool_failure"),
    "no_progress_warn_after": ("warn_after", "idempotent_no_progress"),
    "near_identical_warn_after": ("warn_after", "near_identical_no_progress"),
    "exact_failure_block_after": ("hard_stop_after", "exact_failure"),
    "same_tool_failure_halt_after": ("hard_stop_after", "same_tool_failure"),
    "no_progress_block_after": ("hard_stop_after", "idempotent_no_progress"),
    "near_identical_block_after": ("hard_stop_after", "near_identical_no_progress"),
}

# Near-identical (token-overlap) streak: the exact-match detectors above are defeated by a model
# that reshuffles a shell command (`export X; cmd` vs `cmd && export X`) or watches a trivially
# drifting result (`CHANGED:47/47` -> `CHANGED:48/48`) — it re-ran the same terminal command 200+
# times until the iteration budget with no byte-identical pair in sight. Compare token SETS
# instead: calls to one tool whose ARGS and RESULT both overlap at least this much are one
# non-progressing loop. Both sides must match so a sweep over N distinct records (similar args,
# different results) is never flagged.
NEAR_IDENTICAL_ARGS_JACCARD = 0.8
NEAR_IDENTICAL_RESULT_JACCARD = 0.9
# On a short command one decoration swap (adding `2>/dev/null`, `| head`) drops plain Jaccard under
# the args threshold even though every meaningful token still matches, so below this many tokens
# containment (intersection / smaller set) is allowed to satisfy the args test.
NEAR_IDENTICAL_SHORT_ARGS_TOKENS = 6
_NEAR_IDENTICAL_CONTAINMENT_MIN_TOKENS = 3  # 1-2 token args are too small for containment to mean anything
_IDENTIFIER_MIN_CHARS = 8  # a differing token this long containing a digit = a record id, not a rephrase
_NEAR_IDENTICAL_WINDOW_SLACK = 4  # window = block_after + slack; how many off-pattern calls a loop may contain
_NEAR_IDENTICAL_RESULT_WINDOW_CHARS = 4000
_NEAR_IDENTICAL_TOKEN_RE = re.compile(r"[^a-z0-9_#]+")
_DIGIT_RUN_RE = re.compile(r"\d+")
# Shell decoration a reworded command varies without changing what it does. Token sets already ignore
# ordering, so `&&` vs newline needs nothing here; the rest are dropped before tokenising so they stop
# diluting the overlap. Deliberately narrow: only pure no-ops (`; true`, `|| true`), truncation
# (`| head`/`| tail`/`| cat`), redirects, and the `echo EXIT:$?` tail seen in the motivating session.
_SHELL_DECORATION_RES = (
    re.compile(r"\d*>>?&\d+"),                             # 2>&1, >&2
    re.compile(r"\d*>>?\s*/dev/null"),                      # 2>/dev/null, > /dev/null
    re.compile(r"\|+\s*(?:head|tail)\b(?:\s+-n?\s*\d+)?"),  # | head, | head -20, | tail -n 5
    re.compile(r"\|+\s*cat\b"),
    re.compile(r"\|\|?\s*true\b"),                          # || true
    re.compile(r";\s*true\b"),
    re.compile(r"echo\s+exit:\s*\$\?"),                     # echo EXIT:$?
    re.compile(r"echo\s+\$\?"),
)

# Per-turn caps on runaway-prone tools (counters reset in reset_for_turn).
_DEFAULT_MAX_WEB_SEARCHES_PER_TURN = 50
_DEFAULT_MAX_SUBAGENTS_PER_TURN = 50

# Interactive surfaces plus bounded supervised task loops (subagent stopped by its parent;
# api_server has a live client) doing real edit -> re-run work keep the warn-only default.
_ATTENDED_PLATFORMS = frozenset({"cli", "tui", "desktop", "acp", "subagent", "api_server"})


def is_stall_guard_repeatable(tool_name: str) -> bool:
    """Whether a tool is exempt from the identical-call loop notice."""
    return tool_name in STALL_GUARD_REPEATABLE_TOOLS or tool_name.endswith(_STALL_GUARD_REPEATABLE_SUFFIXES)


def _is_non_interactive_platform(platform: str | None) -> bool:
    """True for gateway/cron sessions where tool loops are unattended."""
    if not isinstance(platform, str) or not platform.strip():
        return False
    return platform.strip().lower() not in _ATTENDED_PLATFORMS


@dataclass(frozen=True)
class LoopCapConfig:
    """Per-turn hard ceilings on web_search calls / subagent spawns; count total calls (not
    repeats), fire regardless of ``hard_stop_enabled``; ``0`` disables a cap."""

    max_web_searches: int = _DEFAULT_MAX_WEB_SEARCHES_PER_TURN
    max_subagents: int = _DEFAULT_MAX_SUBAGENTS_PER_TURN

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> LoopCapConfig:
        """Build config from the ``tool_loop_guardrails.loop_caps`` section."""
        if not isinstance(data, Mapping):
            return cls()
        return cls(**{f.name: _int_at_least(data.get(f.name), f.default, 0) for f in fields(cls)})


@dataclass(frozen=True)
class ToolCallGuardrailConfig:
    """Thresholds for per-turn tool-call loop detection. Warnings never prevent execution; the
    identical-call steer (``*_block_after`` / ``no_progress_block_after``) fires on every platform;
    ``hard_stop_enabled`` governs only the ``same_tool_failure`` turn halt (opt-in on interactive
    platforms, default on for unattended gateway/cron platforms)."""

    warnings_enabled: bool = True
    hard_stop_enabled: bool = False
    non_interactive_hard_stop_enabled: bool = True
    exact_failure_warn_after: int = 2
    exact_failure_block_after: int = 5
    same_tool_failure_warn_after: int = 3
    same_tool_failure_halt_after: int = 8
    no_progress_warn_after: int = 2
    no_progress_block_after: int = 5
    # Near-identical (token-overlap) streak on one tool; wider than exact so a genuine
    # edit -> re-run -> different-output cycle (which changes the result set) never trips it.
    near_identical_warn_after: int = 4
    near_identical_block_after: int = 8
    idempotent_tools: frozenset[str] = field(default_factory=lambda: IDEMPOTENT_TOOL_NAMES)
    loop_caps: LoopCapConfig = field(default_factory=LoopCapConfig)

    @classmethod
    def from_mapping(
        cls, data: Mapping[str, Any] | None, *, platform: str | None = None,
    ) -> ToolCallGuardrailConfig:
        """Build config from `tool_loop_guardrails`; nested ``warn_after`` / ``hard_stop_after`` win over flat legacy keys."""
        if not isinstance(data, Mapping):
            data = {}
        d = cls()
        flags = {name: _as_bool(data.get(name), getattr(d, name)) for name in _BOOL_FIELDS}
        if flags["non_interactive_hard_stop_enabled"] and _is_non_interactive_platform(platform):
            flags["hard_stop_enabled"] = True

        def threshold(name: str, section_name: str, key: str) -> int:
            section = data.get(section_name)
            nested = section.get(key, data.get(name)) if isinstance(section, Mapping) else data.get(name)
            return _int_at_least(nested, getattr(d, name), 1)

        thresholds = {name: threshold(name, *src) for name, src in _THRESHOLD_SOURCES.items()}
        return cls(loop_caps=LoopCapConfig.from_mapping(data.get("loop_caps")), **flags, **thresholds)


@dataclass(frozen=True)
class IdenticalCallObservation:
    """``notice`` is appended after the result, ``stub`` replaces a byte-identical duplicate result;
    ``kind`` names the detector behind the notice (``identical_call_streak`` / ``identical_cycle``);
    ``steer`` is set once the streak or cycle reaches the steer threshold; ``halt`` is set by a
    detector that can only stop the loop by ending the turn (the near-identical breaker on a
    platform with hard stops enabled)."""

    notice: str | None = None
    stub: str | None = None
    kind: str | None = None
    steer: ToolGuardrailDecision | None = None
    halt: ToolGuardrailDecision | None = None


@dataclass(frozen=True)
class ToolCallSignature:
    """Stable, non-reversible identity for a tool name plus canonical args."""

    tool_name: str
    args_hash: str

    @classmethod
    def from_call(cls, tool_name: str, args: Mapping[str, Any] | None) -> ToolCallSignature:
        return cls(tool_name=tool_name, args_hash=_sha256(canonical_tool_args(args or {})))

    def to_metadata(self) -> dict[str, str]:
        """Return public metadata without raw argument values."""
        return asdict(self)


@dataclass(frozen=True)
class ToolGuardrailDecision:
    """Decision returned by the tool-call guardrail controller."""

    action: str = "allow"  # allow | warn | steer | block | halt (steer: not run, turn continues)
    code: str = "allow"
    message: str = ""
    tool_name: str = ""
    count: int = 0
    signature: ToolCallSignature | None = None

    @property
    def allows_execution(self) -> bool:
        return self.action in {"allow", "warn"}

    @property
    def should_halt(self) -> bool:
        return self.action in {"block", "halt"}

    def to_metadata(self) -> dict[str, Any]:
        data = asdict(self)
        if data["signature"] is None:
            del data["signature"]
        return data


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def canonical_tool_args(args: Mapping[str, Any]) -> str:
    """Return sorted compact JSON for parsed tool arguments."""
    if not isinstance(args, Mapping):
        raise TypeError(f"tool args must be a mapping, got {type(args).__name__}")
    return _canonical_json(args)


def classify_tool_failure(tool_name: str, result: str | None) -> tuple[bool, str]:
    """Fallback classifier used only when callers don't pass ``failed``; mirrors
    ``agent.display._detect_tool_failure`` so the guardrail never disagrees with the CLI's ``[error]`` tag."""
    if result is None or file_mutation_result_landed(tool_name, result):
        return False, ""

    # A harness REFUSAL of a redundant call (repeated identical read/search) carries
    # ``"error"`` for the model's benefit -- exactly what the substring test below keys
    # on -- but nothing failed; counting it lets the cheap refusal feed the streak that
    # fires the next, harder one. Mirrored in ``agent.display._detect_tool_failure``.
    if is_guardrail_refusal(result):
        return False, ""

    if tool_name == "terminal":
        data = safe_json_loads(result)
        exit_code = data.get("exit_code") if isinstance(data, dict) else None
        return (True, f" [exit {exit_code}]") if exit_code is not None and exit_code != 0 else (False, "")

    data = safe_json_loads(result)
    if isinstance(data, dict):
        failed = data.get("success") is False
        if tool_name == "memory" and failed and "exceed the limit" in data.get("error", ""):
            return True, " [full]"
        # Same rule as _detect_tool_failure: a JSON object is judged by its top-level
        # shape, never by a substring scan of its nested content.
        err = data.get("error") or data.get("message")
        return (True, " [error]") if (err and (failed or "error" in data)) or shape_failure_error(data) else (False, "")
    return (True, " [error]") if has_failure_marker(result) else (False, "")


# Guardrail verdict text injected into the conversation, keyed by decision code.
# ``same_tool_failure_warning`` is built by _tool_failure_recovery_hint (tool-specific).
_STEER_CHANGE_COURSE = (
    "Repeating it will not change the outcome. Change your approach (different arguments or a "
    "different tool) or answer the user with what you already have."
)
_DECISION_MESSAGES: dict[str, str] = {
    "repeated_exact_failure_steer": (
        "Not run again: this is attempt {count} of the exact same {tool_name} call with identical "
        "arguments, and every run failed the same way. " + _STEER_CHANGE_COURSE
    ),
    "idempotent_no_progress_steer": (
        "Not run again: this is attempt {count} of the exact same {tool_name} call with identical "
        "arguments, and every run returned the same result (already above). " + _STEER_CHANGE_COURSE
    ),
    "repeated_successful_call_steer": (
        "Not run again: this is attempt {count} of the exact same {tool_name} call with identical "
        "arguments; it already succeeded, so the action is done and running it again would only "
        "duplicate its effect. Take the next step or answer the user."
    ),
    "same_tool_failure_halt": (
        "Stopped {tool_name}: it failed {count} times this turn. "
        "Stop retrying the same failing tool path and choose a different approach."
    ),
    "repeated_exact_failure_warning": (
        "{tool_name} has failed {count} times with identical arguments. This looks like a loop; "
        "inspect the error and change strategy instead of retrying it unchanged."
    ),
    "idempotent_no_progress_warning": (
        "{tool_name} returned the same result {count} times. Use the result already provided "
        "or change the query instead of repeating it unchanged."
    ),
    "identical_call_streak_steer": (
        "This is the {ordinal} consecutive identical call to {tool_name}: you have now made it {count} "
        "times in a row with identical arguments and it returned the same result each time. " + _STEER_CHANGE_COURSE
    ),
    "identical_cycle_steer": (
        "You have now repeated the same cycle of {period} tool calls (ending with {tool_name}) {count} "
        "times with identical arguments and identical results. " + _STEER_CHANGE_COURSE
    ),
    "near_identical_call_streak_warning": (
        "{tool_name} has been called {count} times with near-identical arguments returning "
        "near-identical results. Rephrasing the same command is not progress; act on the result you "
        "already have or change approach."
    ),
    "near_identical_call_streak_halt": (
        "Stopped {tool_name}: {count} calls in a row had near-identical arguments and returned "
        "near-identical results. This is a loop. Stop re-running it; act on the result already "
        "provided or change strategy."
    ),
    "loop_web_search_cap": (
        "Blocked web_search: this turn has already made {cap} web searches, the per-turn limit. "
        "This looks like a runaway search loop. Work with the results you already have and give the user your answer."
    ),
    "loop_subagent_cap": (
        "Blocked delegate_task: this turn has already spawned {count} subagents (limit {cap}). "
        "This looks like a runaway delegation loop. Finish the work with the results you have and answer the user."
    ),
}

_IDENTICAL_CALL_NOTICE = (
    "[hermes note: this is the {ordinal} consecutive identical call to "
    "{tool_name} with identical arguments returning the same result. "
    "Do not repeat it — change arguments, use a different tool, or "
    "proceed with what you have.]"
)

_IDENTICAL_CYCLE_NOTICE = (
    "[hermes note: the last {count} rounds repeated the same cycle of {period} tool calls "
    "(ending with {tool_name}) with identical arguments and identical results. "
    "Do not repeat the batch — change arguments, use a different tool, or "
    "proceed with what you have.]"
)

_IDENTICAL_SUCCESS_NOTICE = (
    "[hermes note: this is the {ordinal} consecutive call to {tool_name} with identical "
    "arguments, and each one succeeded. The action is already done — repeating it unchanged "
    "only duplicates its effect. Move on to the next step or report back.]"
)

# tool -> (LoopCapConfig field, controller counter attribute, decision code)
_LOOP_CAPS: dict[str, tuple[str, str, str]] = {
    "web_search": ("max_web_searches", "_turn_web_search_count", "loop_web_search_cap"),
    "delegate_task": ("max_subagents", "_turn_subagent_count", "loop_subagent_cap"),
}


class ToolCallGuardrailController:
    """Per-turn controller for repeated failed/non-progressing tool calls."""

    def __init__(self, config: ToolCallGuardrailConfig | None = None):
        self.config = config or ToolCallGuardrailConfig()
        self.reset_for_turn()

    def reset_for_turn(self) -> None:
        self._exact_failure_counts: dict[ToolCallSignature, int] = {}
        # tool -> DISTINCT failing signatures this turn. An identical repeat is the exact-failure
        # steer's job, never this halt's, so repeats add nothing here (#96247).
        self._same_tool_failure_sigs: dict[str, set[ToolCallSignature]] = {}
        # signature -> a mutating call succeeded since its last failure
        self._progress_since_failure: dict[ToolCallSignature, bool] = {}
        self._no_progress: dict[ToolCallSignature, tuple[str, int]] = {}
        # Successful-replay streak (#137170): CONSECUTIVE identical (tool, args) calls that each
        # succeeded with the same result apart from its identifiers. A state-changing tool re-run
        # returns a fresh id each time ({"ok": true, "comment_id": N}), so the byte-identical streak
        # below never forms; a poll whose progress moves changes beyond its ids and never counts.
        self._successful_streak_sig: ToolCallSignature | None = None
        self._successful_streak_result = ""
        self._successful_streak_count = 0
        self._halt_decision: ToolGuardrailDecision | None = None
        # Identical-call streak: CONSECUTIVE identical (tool, args, result) calls; any different call or
        # result resets it, so re-reads after edits and varied polling are never flagged.
        # Identical-call loop-breaker state (agent.stall_guards): tracks the CONSECUTIVE streak of identical
        # (tool, canonical args) calls whose results were also identical. Per-turn, like everything else
        # here.
        self._identical_streak_sig: ToolCallSignature | None = None
        self._identical_streak_result_hash: str = ""
        self._identical_streak_count: int = 0
        self._identical_streak_first_call_id: str = ""
        # Batch-cycle loop breaker (port of can1357/oh-my-pi#10521): sequence of
        # (signature, result_hash, repeatable) for every observed call this turn, so a repeating
        # multi-call cycle (A,B,A,B,...) is caught even though it resets the consecutive streak above.
        self._call_history: deque[tuple[ToolCallSignature, str, bool]] = deque(maxlen=_STALL_GUARD_CYCLE_HISTORY)
        # Near-identical window (see NEAR_IDENTICAL_ARGS_JACCARD): the last calls on any tool as
        # (tool, signature, args tokens, result tokens).
        self._near_window: deque[tuple[str, ToolCallSignature, frozenset[str], frozenset[str]]] = deque(
            maxlen=self.config.near_identical_block_after + _NEAR_IDENTICAL_WINDOW_SLACK,
        )
        # tool_call_id -> spillover path, so a stub referencing a persisted-output preview can't dangle.
        self._persisted_result_paths: dict[str, str] = {}
        self._turn_web_search_count = 0
        self._turn_subagent_count = 0

    @property
    def halt_decision(self) -> ToolGuardrailDecision | None:
        return self._halt_decision

    def _decide(
        self, action: str, code: str, tool_name: str, count: int, signature: ToolCallSignature,
        *, message: str | None = None, **fmt: Any,
    ) -> ToolGuardrailDecision:
        """Build a warn/steer/block/halt decision; block/halt is also recorded as the turn's halt decision."""
        if message is None:
            message = _DECISION_MESSAGES[code].format(tool_name=tool_name, count=count, **fmt)
        decision = ToolGuardrailDecision(action, code, message, tool_name, count, signature)
        if decision.should_halt:
            self._halt_decision = decision
        return decision

    def before_call(self, tool_name: str, args: Mapping[str, Any] | None) -> ToolGuardrailDecision:
        args = _coerce_args(args)
        signature = ToolCallSignature.from_call(tool_name, args)
        allow = ToolGuardrailDecision(tool_name=tool_name, signature=signature)

        if signature != self._successful_streak_sig:
            self._successful_streak_sig = None
            self._successful_streak_count = 0
        # Argument-only replay protection: the (block_after+1)-th identical successful call never runs.
        # Steers (every surface) refuse the replay and count it, so a model that ignores the steer
        # reads a rising count; the turn goes on and the iteration budget is the backstop.
        elif (
            self._tracks_successful_replay(tool_name, args)
            and self._successful_streak_count >= self.config.no_progress_block_after
        ):
            self._successful_streak_count += 1
            return self._steer("repeated_successful_call_steer", tool_name, self._successful_streak_count, signature)

        # A mutation since this call last failed makes the retry a new experiment.
        exact_count = 0 if self._progress_since_failure.get(signature) else self._exact_failure_counts.get(signature, 0)
        if exact_count >= self.config.exact_failure_block_after:
            self._exact_failure_counts[signature] = exact_count + 1
            return self._steer("repeated_exact_failure_steer", tool_name, exact_count + 1, signature)
        record = self._no_progress.get(signature) if self._is_idempotent(tool_name) else None
        if record is not None and record[1] >= self.config.no_progress_block_after:
            self._no_progress[signature] = (record[0], record[1] + 1)
            return self._steer("idempotent_no_progress_steer", tool_name, record[1] + 1, signature)
        # Loop caps apply regardless of hard_stop_enabled.
        return self._check_loop_cap(tool_name, args, signature) or allow

    def _steer(self, code: str, tool_name: str, count: int, signature: ToolCallSignature, **fmt: Any) -> ToolGuardrailDecision:
        return self._decide("steer", code, tool_name, count, signature, **fmt)

    def after_call(
        self, tool_name: str, args: Mapping[str, Any] | None, result: str | None,
        *, failed: bool | None = None,
    ) -> ToolGuardrailDecision:
        args = _coerce_args(args)
        signature = ToolCallSignature.from_call(tool_name, args)
        if failed is None:
            failed, _ = classify_tool_failure(tool_name, result)
        warnings = self.config.warnings_enabled

        if failed:
            self._successful_streak_sig = None
            self._successful_streak_count = 0
            # An identical failing call is only a REPLAY if nothing landed in between;
            # a mutation since the last identical failure restarts the exact-args streak.
            if self._progress_since_failure.pop(signature, False):
                self._exact_failure_counts.pop(signature, None)
            # A throttled call retried after its cooldown is the correct move, so it never draws the
            # exact-args "stop retrying unchanged" warning. It still counts toward the exact-args
            # streak: an endpoint that keeps throttling the same call is steered like any identical
            # failure (refused, rising count), never left to the iteration budget unsteered.
            throttled = is_rate_limited(result)
            exact_count = self._exact_failure_counts[signature] = self._exact_failure_counts.get(signature, 0) + 1
            failing_sigs = self._same_tool_failure_sigs.setdefault(tool_name, set())
            failing_sigs.add(signature)
            same_count = len(failing_sigs)
            self._no_progress.pop(signature, None)
            # same_tool_failure counts DISTINCT args on one tool, so identical repeats (and a model
            # following the steer's "different arguments" advice) never end the turn; for
            # failure-tolerant tools a run of distinct red commands is diagnosis — warn, never halt.
            if (
                # Hard-stop widening (#89069 / #100849 bundle): the per-turn no-progress BLOCK above only
                # covers tools in idempotent_tools, so a model replaying the same successful
                # `terminal`/`skill_view` call with a byte-identical result ran until the iteration budget.
                # The consecutive-identical streak is tool-agnostic; when hard stops are enabled, halt at
                # the same idempotent_no_progress threshold. Pollers stay exempt (an unchanged poll is
                # progress).
                self.config.hard_stop_enabled
                and tool_name not in FAILURE_TOLERANT_TOOL_NAMES
                and same_count >= self.config.same_tool_failure_halt_after
            ):
                return self._decide("halt", "same_tool_failure_halt", tool_name, same_count, signature)
            if warnings and not throttled and exact_count >= self.config.exact_failure_warn_after:
                return self._decide("warn", "repeated_exact_failure_warning", tool_name, exact_count, signature)
            if warnings and same_count >= self.config.same_tool_failure_warn_after:
                return self._decide(
                    "warn", "same_tool_failure_warning", tool_name, same_count, signature,
                    message=_tool_failure_recovery_hint(tool_name, same_count),
                )
            return ToolGuardrailDecision(tool_name=tool_name, count=exact_count, signature=signature)

        self._exact_failure_counts.pop(signature, None)
        self._same_tool_failure_sigs.pop(tool_name, None)
        # A successful mutation is progress for every failing signature still counted
        # this turn. Pure loops never mutate between attempts, so the replay detector keeps its teeth.
        if tool_name in PROGRESS_RESET_TOOL_NAMES or file_mutation_result_landed(tool_name, result):
            self._progress_since_failure.update(dict.fromkeys(self._exact_failure_counts, True))
            self._same_tool_failure_sigs.clear()
            # The state reads observe may have moved, so a read refused as unchanged runs again.
            self._no_progress.clear()
        replay_hash = _replay_result_hash(result) if self._tracks_successful_replay(tool_name, args) else None
        if replay_hash is None:
            self._successful_streak_sig = None
            self._successful_streak_count = 0
        elif (signature, replay_hash) == (self._successful_streak_sig, self._successful_streak_result):
            self._successful_streak_count += 1
        else:
            self._successful_streak_sig, self._successful_streak_result = signature, replay_hash
            self._successful_streak_count = 1
        if not self._is_idempotent(tool_name):
            self._no_progress.pop(signature, None)
            return ToolGuardrailDecision(tool_name=tool_name, signature=signature)

        result_hash = _result_hash(result, tool_name)
        previous = self._no_progress.get(signature)
        repeat_count = previous[1] + 1 if previous is not None and previous[0] == result_hash else 1
        self._no_progress[signature] = (result_hash, repeat_count)
        if warnings and repeat_count >= self.config.no_progress_warn_after:
            return self._decide("warn", "idempotent_no_progress_warning", tool_name, repeat_count, signature)
        return ToolGuardrailDecision(tool_name=tool_name, count=repeat_count, signature=signature)

    def _is_idempotent(self, tool_name: str) -> bool:
        return tool_name in self.config.idempotent_tools

    def _tracks_successful_replay(self, tool_name: str, args: Mapping[str, Any]) -> bool:
        """Whether an identical-args success counts toward the successful-replay streak.

        Read-only tools (the idempotent set, or no side effect such as ``read_terminal``) have the
        result-based detectors; execution/navigation tools,
        pollers and read-only ``action`` calls legitimately re-run while their subject moves, so
        only identical-result evidence may stop them.
        """
        action = args.get("action")
        return not (
            self._is_idempotent(tool_name)
            or not tool_may_have_side_effect(tool_name)
            or tool_name in FAILURE_TOLERANT_TOOL_NAMES
            or is_stall_guard_repeatable(tool_name)
            or _drives_live_ui(tool_name)
            or (isinstance(action, str) and action.strip().lower() in _READ_ONLY_ACTIONS)
        )

    def observe_call(
        self, tool_name: str, args: Mapping[str, Any] | None, result: str | None,
        *, tool_call_id: str = "", failed: bool = False,
    ) -> IdenticalCallObservation:
        """Track consecutive identical calls; return notice + dedupe stub info.

        ``notice`` fires from the threshold-th consecutive identical (tool, args, result) call
        (observational, pollers exempt). ``stub`` replaces the CURRENT result from the 2nd byte-identical
        repeat — the tool still executed, only the context representation is deduplicated, so polling
        semantics survive; pollers are NOT exempt here since an unchanged poll is where it saves most.
        """
        is_plain_str = isinstance(result, str)
        signature = ToolCallSignature.from_call(tool_name, _coerce_args(args))
        result_hash = _result_hash(result, tool_name) if is_plain_str else ""

        if is_plain_str and (signature, result_hash) == (self._identical_streak_sig, self._identical_streak_result_hash):
            self._identical_streak_count += 1
        else:
            # New streak; non-string (multimodal) results never form one.
            self._identical_streak_sig = signature if is_plain_str else None
            self._identical_streak_result_hash = result_hash
            self._identical_streak_count = 1 if is_plain_str else 0
            self._identical_streak_first_call_id = tool_call_id or ""
        count = self._identical_streak_count

        notice = kind = None
        steer = None
        halt = None
        if not is_stall_guard_repeatable(tool_name) and count >= STALL_GUARD_IDENTICAL_CALL_THRESHOLD:
            notice, kind = _IDENTICAL_CALL_NOTICE.format(ordinal=_ordinal(count), tool_name=tool_name), "identical_call_streak"
            # The no-progress steer in before_call only covers idempotent_tools; this streak is
            # tool-agnostic (a model replaying a successful `terminal` call), so it steers at the same
            # threshold. It stays observational (never refuses the call: an unchanged poll may be
            # legitimate waiting); every further repeat carries the steer with its rising count.
            if count >= self.config.no_progress_block_after:
                steer = self._steer("identical_call_streak_steer", tool_name, count, signature, ordinal=_ordinal(count))

        # Batch-cycle detection (oh-my-pi#10521): a repeating multi-call cycle resets the
        # consecutive streak on every alternation, so check the call history for a period-p lap.
        if is_plain_str:
            self._call_history.append((signature, result_hash, is_stall_guard_repeatable(tool_name)))
        else:
            self._call_history.clear()
        if notice is None and is_plain_str:
            cycle = self._detect_identical_cycle()
            if cycle is not None:
                period, laps = cycle
                notice, kind = _IDENTICAL_CYCLE_NOTICE.format(count=laps, period=period, tool_name=tool_name), "identical_cycle"
                if laps >= self.config.no_progress_block_after:
                    steer = self._steer("identical_cycle_steer", tool_name, laps, signature, period=period)

        # A reworded repeat is invisible to every detector above: shuffle a command's shell
        # decoration or let its output drift and no two calls are ever byte-identical, so the loop
        # runs to the iteration budget. Compare argument and result token SETS instead.
        near_decision = self._observe_near_identical(
            tool_name, _coerce_args(args), result if is_plain_str else None, signature,
        )
        if near_decision is not None:
            # The halt must not be swallowed by a notice already on this result: in a loop the
            # identical-call streak notice fires first, and the halt is the part that stops it.
            if near_decision.should_halt:
                halt = near_decision
            if notice is None:
                notice = f"[hermes note: {near_decision.message}]"

        # Successful replay (streak kept by after_call, which runs first): the fresh result IS the
        # duplicated effect, not progress. The refusing steer itself lives in before_call.
        success_count = self._successful_streak_count if signature == self._successful_streak_sig else 0
        if notice is None and not failed and success_count >= STALL_GUARD_IDENTICAL_CALL_THRESHOLD:
            notice = _IDENTICAL_SUCCESS_NOTICE.format(ordinal=_ordinal(success_count), tool_name=tool_name)
            kind = "identical_success_streak"

        stub = None
        if is_plain_str and count >= 2 and not failed and len(result) >= IDENTICAL_RESULT_STUB_MIN_CHARS:
            stub = self._build_result_reference_stub(tool_name, args)
        if steer is not None:
            notice = toolguard_note(steer)  # the steer supersedes the advisory notice it escalates
        return IdenticalCallObservation(notice=notice, stub=stub, kind=kind, steer=steer, halt=halt)

    def _detect_identical_cycle(self) -> tuple[int, int] | None:
        """Detect a repeating identical-call cycle ending at the latest observed call.

        Returns ``(period, laps)`` for the smallest period 2..max whose trailing laps
        (identical signature AND result per position) reach the notice threshold, else None.
        Period 1 is the consecutive streak's job. A cycle made ONLY of poller-exempt tools
        is exempt (an unchanged poll loop is legitimate waiting); one non-exempt call in
        the cycle keeps the guard armed, matching the single-call exemption semantics.
        """
        history = self._call_history
        for period in range(2, _STALL_GUARD_MAX_CYCLE_PERIOD + 1):
            if len(history) < period * STALL_GUARD_IDENTICAL_CALL_THRESHOLD:
                continue
            laps = 1
            # Count how many consecutive trailing laps equal the final lap.
            while True:
                base = len(history) - period * (laps + 1)
                if base < 0:
                    break
                lap_equal = all(
                    history[base + i][:2] == history[len(history) - period + i][:2]
                    for i in range(period)
                )
                if not lap_equal:
                    break
                laps += 1
            if laps >= STALL_GUARD_IDENTICAL_CALL_THRESHOLD:
                tail = [history[len(history) - period + i] for i in range(period)]
                if all(repeatable for _, _, repeatable in tail):
                    continue
                # A constant sub-cycle would already have fired at a smaller period.
                return period, laps
        return None

    def _observe_near_identical(
        self, tool_name: str, args: Mapping[str, Any], result: str | None, signature: ToolCallSignature,
    ) -> ToolGuardrailDecision | None:
        """Advance the near-identical window; return a warn/halt decision when it crosses a threshold.

        ``count`` = this call plus every call in the retained window on the SAME tool whose args token
        set overlaps at >= NEAR_IDENTICAL_ARGS_JACCARD and result token set at >= NEAR_IDENTICAL_RESULT_JACCARD.
        A window (not a consecutive streak) so a loop survives the model decorating one iteration with
        `echo EXIT:$?`. Args are compared with shell decoration stripped and, on short commands, with
        containment instead of Jaccard (see ``_args_overlap``). A landed file edit clears the window
        (edit -> re-run is progress). Pollers are exempt (an unchanged poll is progress). Non-string
        results are never counted.

        This is the one repeated-call detector that can end the turn, and only where hard stops are
        enabled (unattended surfaces): the others steer, and they can afford to, because they key on
        byte-identical args that `before_call` can refuse. A reworded repeat defeats every steer, so
        without the halt it runs until the iteration budget.
        """
        if file_mutation_result_landed(tool_name, result):
            # An edit that landed makes the next re-run a new experiment.
            self._near_window.clear()
            return None
        if result is None or is_stall_guard_repeatable(tool_name):
            return None
        args_tokens = _token_set(_strip_shell_decorations(" ".join(_leaf_strings(args))))
        result_tokens = _token_set(result[:_NEAR_IDENTICAL_RESULT_WINDOW_CHARS], fold_digits=True)
        # Byte-identical args are the exact streak's business (and a poll shape upstream allows when the
        # result drifts); this window counts REPHRASED calls — rewording a command is not waiting on it.
        count = 1 + sum(
            1 for prev_tool, prev_sig, prev_args, prev_result in self._near_window
            if prev_tool == tool_name
            and prev_sig != signature
            and _args_overlap(args_tokens, prev_args) >= NEAR_IDENTICAL_ARGS_JACCARD
            and not _differs_by_identifier(args_tokens, prev_args)
            and _jaccard(result_tokens, prev_result) >= NEAR_IDENTICAL_RESULT_JACCARD
        )
        self._near_window.append((tool_name, signature, args_tokens, result_tokens))
        if self.config.hard_stop_enabled and count >= self.config.near_identical_block_after:
            if self._halt_decision is None:
                return self._decide("halt", "near_identical_call_streak_halt", tool_name, count, signature)
            return None
        if self.config.warnings_enabled and count >= self.config.near_identical_warn_after:
            return self._decide("warn", "near_identical_call_streak_warning", tool_name, count, signature)
        return None

    def record_persisted_result(self, tool_call_id: str, file_path: str) -> None:
        """Remember the spillover path a persisted result was saved to."""
        if tool_call_id and file_path:
            self._persisted_result_paths[tool_call_id] = file_path

    def _build_result_reference_stub(self, tool_name: str, args: Mapping[str, Any] | None) -> str:
        """Reference stub for a byte-identical duplicate result (tool + args preview)."""
        args_preview = canonical_tool_args(_coerce_args(args))
        if len(args_preview) > _RESULT_STUB_ARGS_PREVIEW_CHARS:
            args_preview = args_preview[:_RESULT_STUB_ARGS_PREVIEW_CHARS] + "…"
        first_id = self._identical_streak_first_call_id
        ref = f" (tool_call_id {first_id})" if first_id else ""
        stub = (
            f"[hermes note: this result is byte-identical to the {tool_name} "
            f"result earlier this turn{ref}. Refer to that result; it has not "
            f"changed. Args: {args_preview}]"
        )
        spill_path = self._persisted_result_paths.get(first_id) if first_id else None
        if spill_path:
            stub += f"\n[The referenced result was persisted to: {spill_path} — page through it with read_file if you need the full content.]"
        return stub

    def _check_loop_cap(
        self, tool_name: str, args: Mapping[str, Any], signature: ToolCallSignature,
    ) -> ToolGuardrailDecision | None:
        """Block once a per-turn cap is reached (BEFORE the call, so the (cap+1)-th is refused), else advance
        the counter and return None. delegate_task control actions spawn nothing and keep working after the cap."""
        spec = _LOOP_CAPS.get(tool_name)
        if spec is None:
            return None
        cap_field, count_attr, code = spec
        cap, count = getattr(self.config.loop_caps, cap_field), getattr(self, count_attr)
        increment = 1 if tool_name == "web_search" else (_subagent_spawn_count(args) if cap else 0)
        if increment and cap and count >= cap:
            return self._decide("block", code, tool_name, count, signature, cap=cap)
        setattr(self, count_attr, count + increment)
        return None


def toolguard_synthetic_result(decision: ToolGuardrailDecision) -> str:
    """Build a synthetic role=tool content string for a blocked or steered tool call. A steer is a
    harness refusal (nothing failed), so failure classifiers never count it."""
    body: dict[str, Any] = {"error": decision.message, "guardrail": decision.to_metadata()}
    if decision.action == "steer":
        body.update({"error": toolguard_note(decision), GUARDRAIL_REFUSAL_KEY: True})
    return json.dumps(body, ensure_ascii=False)


def append_tool_result_note(result: Any, note: str) -> Any:
    """Append ``note`` as its own paragraph to a tool result in its own shape: a string gets it
    concatenated, a multimodal envelope on its text part (image blocks untouched), a content-part
    list as a new text part. Any other value is returned unchanged rather than raising."""
    if _is_multimodal_tool_result(result):
        _append_subdir_hint_to_multimodal(result, "\n\n" + note)
        return result
    if isinstance(result, list):  # a bare content-part list (MCP text + image parts)
        return [*result, {"type": "text", "text": note}]
    if isinstance(result, str) or result is None:
        return (result or "") + "\n\n" + note
    return result


def toolguard_note(decision: ToolGuardrailDecision) -> str:
    """The bracketed guidance line a warn/steer/halt decision adds to a tool result."""
    label = {"halt": "Tool loop hard stop", "steer": "Tool loop steer"}.get(decision.action, "Tool loop warning")
    return f"[{label}: {decision.code}; count={decision.count}; {decision.message}]"


def append_toolguard_guidance(result: Any, decision: ToolGuardrailDecision) -> Any:
    """Append runtime guidance to the current tool result content."""
    if decision.action not in {"warn", "halt"} or not decision.message:
        return result
    return append_tool_result_note(result, toolguard_note(decision))


def _tool_failure_recovery_hint(tool_name: str, count: int) -> str:
    """Action-oriented guidance for recovering from repeated tool failures."""
    common = (
        f"{tool_name} has failed {count} times this turn. This looks like a loop. "
        "Do not switch to text-only replies; keep using tools, but diagnose before retrying. "
        "First inspect the latest error/output and verify your assumptions. "
    )
    if tool_name == "terminal":
        return common + (
            "For terminal failures, run a small diagnostic such as `pwd && ls -la` "
            "in the same tool, then try an absolute path, a simpler command, a different "
            "working directory, or a different tool such as read_file/write_file/patch."
        )
    return common + (
        "Try different arguments, a narrower query/path, an absolute path when relevant, "
        "or a different tool that can make progress. If the blocker is external, report "
        "the blocker after one diagnostic attempt instead of repeating the same failing path."
    )


def _ordinal(count: int) -> str:
    return f"{count}{'th' if 11 <= count % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(count % 10, 'th')}"


def _drives_live_ui(tool_name: str) -> bool:
    """Browser / desktop drivers (built-in ``browser_*``, MCP ``*__browser_*``, ``computer_use``):
    the same scroll, key press or page script legitimately repeats while the page moves under it."""
    return tool_name == "computer_use" or tool_name.rpartition("__")[2].startswith("browser_")


def _coerce_args(args: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return args if isinstance(args, Mapping) else {}


# execute_code reports per-call kernel bookkeeping — a running `kernel.execution_count` and wall-clock
# `duration_seconds` — that changes on every invocation even when the code did the same thing. Hashed
# as-is, every replay of an identical empty probe looks new and the identical-call streak never forms
# (a model re-ran one empty execute_code call 147 times unflagged). Only these known locations in
# execute_code's own result shape are dropped: for any other tool the same key names can be real output.
def _without_execute_code_metadata(parsed: Any) -> Any:
    if not isinstance(parsed, dict):
        return parsed
    cleaned = {k: v for k, v in parsed.items() if k != "duration_seconds"}
    kernel = cleaned.get("kernel")
    if isinstance(kernel, dict):
        cleaned["kernel"] = {k: v for k, v in kernel.items() if k != "execution_count"}
    return cleaned


# Keys whose values a repeated state-changing call legitimately refreshes (the new resource's id,
# link or timestamp); everything else in its result must match for the call to count as a replay.
_IDENTIFIER_KEYS = frozenset({"id", "ids", "uuid", "guid", "url", "uri", "href", "link", "etag", "timestamp", "created", "updated"})
_IDENTIFIER_KEY_SUFFIXES = ("_id", "_ids", "_url", "_uri", "_at", "_ts", "Id", "Ids", "Url", "At")


def _is_identifier_key(key: Any) -> bool:
    return isinstance(key, str) and (key.lower() in _IDENTIFIER_KEYS or key.endswith(_IDENTIFIER_KEY_SUFFIXES))


def _without_identifiers(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_identifiers(v) for k, v in value.items() if not _is_identifier_key(k)}
    if isinstance(value, list):
        return [_without_identifiers(v) for v in value]
    return value


def _replay_result_hash(result: Any) -> str:
    """Fingerprint of a successful result for the successful-replay streak: identifier fields
    (``comment_id``, ``url``, ``created_at``) are dropped, so a re-posted comment still matches
    while a poll whose progress or state changed does not."""
    parsed = result if isinstance(result, (dict, list)) else safe_json_loads(result or "")
    if parsed is None:
        return _sha256(str(result or ""))
    return _sha256(_canonical_json(_without_identifiers(parsed)))


def _result_hash(result: str | None, tool_name: str = "") -> str:
    parsed = safe_json_loads(result or "")
    if parsed is None:
        return _sha256(result or "")
    if tool_name == "execute_code":
        parsed = _without_execute_code_metadata(parsed)
    return _sha256(_canonical_json(parsed))


def _token_set(text: str, *, fold_digits: bool = False) -> frozenset[str]:
    """Lowercase alphanumeric tokens of ``text``; order and punctuation are what a reshuffled command varies.
    ``fold_digits`` collapses every digit run to ``#`` so a counter that ticks (``47/47`` -> ``48/48``) reads as unchanged."""
    if fold_digits:
        text = _DIGIT_RUN_RE.sub("#", text)
    return frozenset(t for t in _NEAR_IDENTICAL_TOKEN_RE.split(text.lower()) if t)


def _leaf_strings(value: Any) -> list[str]:
    """Flatten arg values to their string leaves (unescaped — JSON's ``\\n`` would glue tokens together)."""
    if isinstance(value, Mapping):
        return [s for v in value.values() for s in _leaf_strings(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _leaf_strings(v)]
    return [str(value)]


def _differs_by_identifier(a: frozenset[str], b: frozenset[str]) -> bool:
    """True when the tokens present on only one side include an identifier-shaped token (id, slug, hash,
    path segment). Same command over N distinct records is iteration, not a loop — even at high overlap."""
    return any(len(t) >= _IDENTIFIER_MIN_CHARS and any(ch.isdigit() for ch in t) for t in a ^ b)


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _strip_shell_decorations(text: str) -> str:
    """Drop decoration a reworded command varies (redirects, `| head`, `|| true`, `echo EXIT:$?`).

    Token sets already ignore ordering, so the point is only to keep decoration from inflating the
    denominator of an overlap on a command that is functionally identical.
    """
    for rx in _SHELL_DECORATION_RES:
        text = rx.sub(" ", text)
    return text


def _args_overlap(a: frozenset[str], b: frozenset[str]) -> float:
    """Args similarity: Jaccard, or containment (intersection / smaller set) for short commands.

    A 6-token command that gains `2>/dev/null | head` on one side still matches on every meaningful
    token, but Jaccard sees two new tokens against six and falls to ~0.75. Containment asks the weaker
    question — is the smaller command entirely present in the larger one — which is what "same command,
    decorated differently" actually looks like. Bounded to genuinely short commands and a minimum size
    so a 2-token `ls` cannot be contained by an unrelated 12-token command.
    """
    if not a and not b:
        return 1.0
    intersection = len(a & b)
    jaccard = intersection / len(a | b)
    smaller = min(len(a), len(b))
    if _NEAR_IDENTICAL_CONTAINMENT_MIN_TOKENS <= smaller <= NEAR_IDENTICAL_SHORT_ARGS_TOKENS and intersection:
        return max(jaccard, intersection / smaller)
    return jaccard


_BOOL_WORDS = {w: True for w in ("1", "true", "yes", "on", "enabled")} | {w: False for w in ("0", "false", "no", "off", "disabled")}


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, (bool, int, float)):
        return bool(value)
    if isinstance(value, str):
        return _BOOL_WORDS.get(value.strip().lower(), default)
    return default


def _int_at_least(value: Any, default: int, minimum: int) -> int:
    """junk/None/below-minimum fall back to default (caps use minimum 0 so 0 = disabled)."""
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= minimum else default


def _subagent_spawn_count(args: Mapping[str, Any]) -> int:
    """Subagents one delegate_task call spawns: ``len(tasks)`` for a non-empty batch, else 1; control actions 0."""
    if str(args.get("action") or "").strip().lower() in ("list", "steer", "stop"):
        return 0
    tasks = args.get("tasks")
    return len(tasks) if isinstance(tasks, list) and tasks else 1


def _sha256(value: str) -> str:
    # surrogatepass: web-scraped results can carry unpaired UTF-16 surrogates; a
    # strict encode would raise and take down the conversation loop.
    return hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()
