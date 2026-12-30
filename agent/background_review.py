"""Background memory/skill review — fork the agent to evaluate the turn. After every turn
``AIAgent.run_conversation`` may spawn a daemon thread that replays the conversation snapshot in a
forked :class:`AIAgent` and asks "should any skill/memory be saved or updated?". Writes go
straight to the memory + skill stores; the main conversation and prompt cache are never touched.
The fork inherits the parent's live runtime (provider, model, credentials, cached system prompt)
so it hits the same prefix cache, and runs under a dispatch-side tool whitelist."""

from __future__ import annotations

import contextvars
import copy
import json
import logging
import os
import threading
import time
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from agent.child_identity import ChildIdentity
from agent.i18n import t
from agent.memory_delta import dropped_changes_note
from agent.prompt_cache_scope import conversation_id, resolve_prompt_cache_scope_safe
from agent.thread_scoped_output import thread_scoped_silence
from agent.turn_surface_tools import request_tools

logger = logging.getLogger(__name__)

_BACKGROUND_REVIEW_CANCEL_TIMEOUT_SECONDS = 2.0
# How long a turn bound with :func:`turn_waits_for_background_work` lets the session's running
# background work finish before superseding it like a person's turn.
_BACKGROUND_WORK_WAIT_SECONDS = 120.0
_BACKGROUND_WORK_POLL_SECONDS = 0.1


@dataclass
class _TurnWait:
    """One bound turn's wait: ``ends_wait`` ends it early once true (a person's input arrived for
    the session, the gateway is draining); ``deadline`` is set by the turn's first wait and shared
    by every later one (a cold /refine cancel, then the resident agent's first step)."""
    ends_wait: Callable[[], bool]
    deadline: Optional[float] = None


# The bound turn's wait, or None for a turn that supersedes at once.
_TURN_WAITS_FOR_BACKGROUND_WORK: contextvars.ContextVar[Optional[_TurnWait]] = contextvars.ContextVar(
    "hermes_turn_waits_for_background_work", default=None)


def _never() -> bool:
    return False


@contextmanager
def turn_waits_for_background_work(ends_wait: Callable[[], bool] = _never) -> Iterator[None]:
    """Bind around a turn no person asked for (a message a plugin injected): before it supersedes
    the session's background review and plugin forks, the ones already running may finish, for up
    to :data:`_BACKGROUND_WORK_WAIT_SECONDS` over the whole turn. ``ends_wait`` turning true ends
    that wait at once (a person's input arrived behind the turn, the gateway drains). A person's
    turn never binds it and supersedes them at once."""
    token = _TURN_WAITS_FOR_BACKGROUND_WORK.set(_TurnWait(ends_wait))
    try:
        yield
    finally:
        _TURN_WAITS_FOR_BACKGROUND_WORK.reset(token)


class _BackgroundReviewRun:
    """Per-review cancellation and request-completion handshake."""

    def __init__(self) -> None:
        self.cancel_requested = threading.Event()
        self.request_done = threading.Event()
        self.stopped = False  # cancelled by Stop or teardown, not by a new live turn
        self.owed_scope: Optional[tuple[bool, bool]] = None  # (memory, skills) a superseding live turn must review
        self._lock = threading.Lock()
        self._review_agent = None
        self._request_finished = self._cancel_dispatched = False
        # The fork's model loop ran to completion: its snapshot was fully examined, so a cancel
        # that lands afterwards (a live turn during teardown) leaves nothing to redo.
        self.examined = False

    def begin_request(self, review_agent: Any) -> bool:
        """Atomically admit the first provider-capable review phase."""
        with self._lock:
            if self.cancel_requested.is_set() or self._request_finished:
                return False
            self._review_agent = review_agent
            return True

    def cancel(self, *, stopped: bool = False) -> Any:
        """Fence startup and return the running fork, if one was admitted."""
        with self._lock:
            self.stopped = self.stopped or stopped
            self.cancel_requested.set()
            if self._review_agent is None or self._cancel_dispatched:
                return None
            self._cancel_dispatched = True
            return self._review_agent

    def mark_request_finished(self) -> bool:
        """Latch request completion once; the caller publishes the event."""
        with self._lock:
            if self._request_finished:
                return False
            self._request_finished, self._review_agent = True, None
            return True


@contextmanager
def _optional_lock(agent: Any, attr: str) -> Iterator[None]:
    """``with`` over a lock attribute that may be absent (direct test stubs)."""
    lock = getattr(agent, attr, None)
    if lock is None:
        yield
        return
    with lock:
        yield


def prepare_background_review_run(agent: Any) -> Optional[_BackgroundReviewRun]:
    """Install a unique run token on the parent before ``Thread.start()``."""
    run = _BackgroundReviewRun()
    try:
        lock = getattr(agent, "_background_review_lock", None)
        if lock is None:
            lock = agent._background_review_lock = threading.Lock()
        with lock:
            current = getattr(agent, "_background_review_run", None)
            if current is not None and not current.request_done.is_set():
                return None
            agent._background_review_run = run
    except (AttributeError, TypeError):
        return None
    return run


def finish_background_review_run(agent: Any, run: Optional[_BackgroundReviewRun]) -> None:
    """Publish one run's request exit without clearing a successor (ABA-safe)."""
    if run is None or not run.mark_request_finished():
        return
    if run.owed_scope and run.cancel_requested.is_set() and not (run.stopped or run.examined):
        # Before the event releases the live turn: a quick one ends while this worker is still cleaning up.
        owe_background_review(agent, *run.owed_scope)
    with _optional_lock(agent, "_background_review_lock"):
        if getattr(agent, "_background_review_run", None) is run:
            agent._background_review_run = None
    run.request_done.set()


def _owed(agent: Any) -> tuple[bool, bool]:
    # The instance slot, not getattr: stand-in agents (MagicMock) answer every attribute.
    owed = vars(agent).get("_owed_background_review") if hasattr(agent, "__dict__") else None
    return owed if isinstance(owed, tuple) and len(owed) == 2 else (False, False)


def owe_background_review(agent: Any, review_memory: bool, review_skills: bool) -> None:
    """Carry a review a live turn superseded to the end of that turn. Without it a conversation whose
    turns follow each other closely (an editor or harness answering at once, a user typing ahead)
    loses every review, and the one that would have seen the outcome is never run."""
    memory, skills = _owed(agent)
    agent._owed_background_review = (memory or review_memory, skills or review_skills)


def with_owed_background_review(agent: Any, review_memory: bool, review_skills: bool) -> tuple[bool, bool]:
    """This turn's review scope widened by any owed one. The debt is cleared only when a review is
    actually spawned, so a turn that cannot review (interrupted, no reply) passes it on."""
    memory, skills = _owed(agent)
    return review_memory or memory, review_skills or skills


def _interrupt_background_review(
    review_agent: Any,
    *,
    message: str = "superseded by a new live turn",
    tool_reason: str = "background review superseded",
) -> None:
    """Request abort off-thread so a wedged abort hook cannot stall the live turn (the bounded
    ``request_done`` wait in the canceller relies on this returning fast).

    ``message``/``tool_reason`` default to the original live-turn-preemption wording; callers
    cancelling for a different reason (e.g. the owning session itself is ending, #102895) should
    pass their own so logs/diagnostics describe what actually happened.
    """
    def _interrupt() -> None:
        try:
            from agent.interrupt_compat import request_hard_interrupt

            request_hard_interrupt(review_agent, message, tool_reason=tool_reason)
        except Exception:
            logger.debug("Failed to cancel in-flight background review (%s)", message, exc_info=True)

    try:
        threading.Thread(target=_interrupt, daemon=True, name="bg-review-cancel").start()
    except Exception:
        logger.debug("Failed to start background-review cancellation thread", exc_info=True)


def _await_background_work(agent: Any, wait: _TurnWait) -> None:
    """Let the session's running review and launched plugin forks finish, for up to
    :data:`_BACKGROUND_WORK_WAIT_SECONDS` in all, counted from the turn's first wait. A deferred fork is not waited for (it waits for
    machine idle, which no turn brings). The wait ends early once the session agent is interrupted
    (a person stopped or overtook the turn) or ``ends_wait()`` is true (a person's input is queued
    behind the turn or steered or redirected into it, the gateway drains)."""
    from agent.plugin_session_fork import launched_fork_runs

    with _optional_lock(agent, "_background_review_lock"):
        review = getattr(agent, "_background_review_run", None)
    pending = [run for run in (review, *launched_fork_runs(agent)) if run is not None]
    if not pending:
        return
    logger.info("Turn waits for %d background task(s) of session %s before starting",
                len(pending), getattr(agent, "session_id", None))
    if wait.deadline is None:
        wait.deadline = time.monotonic() + _BACKGROUND_WORK_WAIT_SECONDS
    deadline, ends_wait = wait.deadline, wait.ends_wait
    for run in pending:
        while not run.request_done.wait(timeout=min(_BACKGROUND_WORK_POLL_SECONDS,
                                                     max(0.0, deadline - time.monotonic()))):
            if (time.monotonic() >= deadline or getattr(agent, "_interrupt_requested", False)
                    or ends_wait()):
                logger.info("Background work of session %s still running; the turn supersedes it",
                            getattr(agent, "session_id", None))
                return


_SUPERSEDED = "background review superseded"


def cancel_background_review_for_live_turn(
    agent: Any,
    *,
    message: str = "superseded by a new live turn",
    tool_reason: str = _SUPERSEDED,
) -> None:
    """Cancel the current review and await its request-phase acknowledgement. Foreground priority:
    past the bounded deadline, warn and let the live turn proceed — self-improvement work must
    never block a user-facing turn.

    Foreground priority is preserved: if the review does not acknowledge within the bounded deadline, a
    warning is logged and the live turn proceeds anyway. See #84423.

    Despite the name, this is also the session-teardown/interrupt cancellation path
    (``tui_gateway.session_lifecycle._finalize_session`` and ``_interrupt_session_turn``, #102895): a
    session ending or being explicitly stopped while its background review is still running must
    cancel that review the same way a new live turn preempts one — the review fork is invisible to
    every other interrupt/teardown mechanism (not tracked on ``session["running"]``, not joined by
    the run-thread wait), so this is the only thing that ever sets its ``_interrupt_requested``. Pass
    a reason-appropriate ``message``/``tool_reason`` when the caller isn't the live-turn-preemption
    path so diagnostics describe the real cause.

    Inside :func:`turn_waits_for_background_work` (a plugin-injected turn) the running work is
    first given its bounded wait (:func:`_await_background_work`); whatever is still running after
    it is cancelled here as for any turn.
    """
    from agent.plugin_session_fork import interrupt_plugin_forks

    if (wait := _TURN_WAITS_FOR_BACKGROUND_WORK.get()) is not None:
        _await_background_work(agent, wait)
    # Plugin session forks share the session id too: fenced and interrupted alongside the review,
    # awaited under the same bounded deadline.
    plugin_runs = interrupt_plugin_forks(agent, message=message, tool_reason=tool_reason)
    with _optional_lock(agent, "_background_review_lock"):
        run = getattr(agent, "_background_review_run", None)
        legacy_agent = getattr(agent, "_background_review_agent", None)
    review_agent = legacy_agent if run is None else run.cancel(stopped=tool_reason != _SUPERSEDED)
    # Attribute the review fork's usage to the PARENT session. Snapshot BEFORE unregister/close so counters
    # survive teardown. Placed in this finally so a fork that consumed tokens and THEN raised is still
    # attributed (issue #87250). Best-effort: the recorder never raises into the review thread.
    if review_agent is not None:
        _interrupt_background_review(review_agent, message=message, tool_reason=tool_reason)
    deadline = time.monotonic() + _BACKGROUND_REVIEW_CANCEL_TIMEOUT_SECONDS
    for label, pending in [("Background review", run)] * (run is not None) + [("Plugin session fork", r) for r in plugin_runs]:
        if not pending.request_done.wait(timeout=max(0.0, deadline - time.monotonic())):
            logger.warning(
                "%s did not acknowledge cancellation within %.1fs; proceeding (%s)",
                label, _BACKGROUND_REVIEW_CANCEL_TIMEOUT_SECONDS, message,
            )


# Aux-model routing: by default ("auto") the fork runs on the MAIN model and replays the full
# conversation as warm cache reads. When auxiliary.background_review.{provider,model} routes it
# to a DIFFERENT model the cache is cold anyway, so the fork replays a compact digest instead.
_REVIEW_MAX_ITERATIONS = 16
# Aggregate INPUT-token budget for one review fork (checked in conversation_loop's
# ``_review_input_budget_exhausted``). Request #1 replays the full snapshot as a warm cache read
# (both compression gates deferred until the first response); compaction then bounds each
# request, but nothing else caps the SUM across the tool loop. The default leaves 25% of the
# review model's context window available and never exceeds the historical cloud-scale ceiling.
# Override via ``auxiliary.background_review.max_input_tokens``; <= 0 disables.
_REVIEW_MAX_INPUT_TOKENS_CAP = 600_000
_REVIEW_INPUT_CONTEXT_FRACTION = 0.75
_REVIEW_MAX_INPUT_TOKENS_FALLBACK = 120_000


def _task_block(cfg: Any) -> dict[str, Any]:
    """``cfg["auxiliary"]["background_review"]`` as a dict (``{}`` on any shape mismatch)."""
    aux = cfg.get("auxiliary", {}) if isinstance(cfg.get("auxiliary"), dict) else {}
    task = aux.get("background_review", {})
    return task if isinstance(task, dict) else {}


def _background_review_task_config(task_cfg: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """``auxiliary.background_review`` (or ``{}`` on any failure); pass a pre-loaded ``task_cfg``
    so the spawn / resolve / prompt paths do not re-read config on every turn."""
    if task_cfg is not None:
        return task_cfg if isinstance(task_cfg, dict) else {}
    try:
        from hermes_cli.config import load_config_readonly
        return _task_block(load_config_readonly())
    except Exception:
        return {}


def _context_derived_review_input_budget(review_agent: Any = None) -> int:
    """Default budget: 75% of the review fork's resolved context window, capped at the historical
    600k ceiling. The fork's ``context_compressor.context_length`` is already resolved by
    ``AIAgent.__init__`` (config overrides, catalog, endpoint probe) — no second lookup here.
    Unknown window → a conservative fixed fallback so unattended review work stays bounded."""
    context_window = getattr(getattr(review_agent, "context_compressor", None), "context_length", None)
    if not isinstance(context_window, int) or isinstance(context_window, bool) or context_window <= 0:
        return _REVIEW_MAX_INPUT_TOKENS_FALLBACK
    return min(_REVIEW_MAX_INPUT_TOKENS_CAP, max(1, int(context_window * _REVIEW_INPUT_CONTEXT_FRACTION)))


def _review_input_token_budget(
    task_cfg: Optional[dict[str, Any]] = None, review_agent: Any = None,
) -> Optional[int]:
    """Aggregate input-token budget for one review fork (None = unlimited; <= 0 disables). Unset
    or malformed ``max_input_tokens`` → derived from ``review_agent``'s context window."""
    task = _background_review_task_config(task_cfg)
    try:
        budget = int(task["max_input_tokens"])
    except (KeyError, TypeError, ValueError):
        return _context_derived_review_input_budget(review_agent)
    return budget if budget > 0 else None


def load_background_review_settings() -> tuple[bool, dict[str, Any]]:
    """Single config read -> ``(enabled, task_cfg)``. Fail-open (``enabled=True``) so a broken
    config never silently disables reviews — but WARN so the cost is visible."""
    from agent.safe_worker_policy import safe_worker_enabled
    from gateway.session_finite import finite_turn_required

    # A finite gateway turn (`chat -q` / `-z`) is one-shot like the in-process run, whose exit
    # takes the daemon review thread with it; the long-lived gateway would otherwise fork a
    # ~30K-token review after the viewer has already gone.
    if safe_worker_enabled() or finite_turn_required() is True:
        return False, {}
    try:
        from hermes_cli.config import load_config_readonly
        from utils import is_truthy_value
        task = _task_block(load_config_readonly())
        return is_truthy_value(task.get("enabled"), default=True), task
    except Exception:
        logger.warning(
            "Failed to read background_review.enabled; leaving automatic "
            "review enabled (fail-open)",
            exc_info=True,
        )
        return True, {}


def _resolve_review_runtime(agent: Any, task_cfg: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Resolve provider/model/credentials for the review fork. Default (auto / unset / same as
    parent): the parent's live runtime with ``routed=False`` (codex_app_server -> codex_responses
    downgrade applied). When ``auxiliary.background_review.{provider,model}`` names a different
    concrete model, resolve that runtime and set ``routed=True``."""
    parent_runtime = agent._current_main_runtime()
    parent_api_mode = parent_runtime.get("api_mode") or None
    parent = {
        "provider": agent.provider, "model": agent.model,
        "api_key": parent_runtime.get("api_key") or None, "base_url": parent_runtime.get("base_url") or None,
        "api_mode": "codex_responses" if parent_api_mode == "codex_app_server" else parent_api_mode,
        "credential_pool": getattr(agent, "_credential_pool", None),
        "request_overrides": dict(getattr(agent, "request_overrides", {}) or {}),
        "max_tokens": getattr(agent, "max_tokens", None), "command": getattr(agent, "acp_command", None),
        "args": list(getattr(agent, "acp_args", []) or []), "routed": False,
    }
    task = _background_review_task_config(task_cfg)
    task_provider, task_model, task_base_url, task_api_key = (
        str(task.get(key, "")).strip() or None for key in ("provider", "model", "base_url", "api_key")
    )
    if not (task_provider and task_provider != "auto" and task_model) or (
        task_provider == (agent.provider or "") and task_model == (agent.model or "")  # same as parent
    ):
        return parent
    try:
        from hermes_cli.runtime_provider import resolve_runtime_provider
        rp = resolve_runtime_provider(
            requested=task_provider, target_model=task_model,
            explicit_api_key=task_api_key, explicit_base_url=task_base_url,
        )
        return {
            "provider": rp.get("provider") or task_provider, "model": rp.get("model") or task_model,
            **{key: rp.get(key) for key in ("api_key", "base_url", "api_mode", "credential_pool", "command")},
            "request_overrides": dict(rp.get("request_overrides") or {}),
            "args": list(rp.get("args") or []), "routed": True,
        }
    except Exception as e:
        _warn_review_routing_fallback(agent, task_provider, task_model, e)
        return parent


def _warn_review_routing_fallback(agent: Any, task_provider: str, task_model: str, error: Exception) -> None:
    """The configured review route could not be resolved, so the fork runs on the main model. That
    was a debug-level line nobody saw (#116055): the misrouted model never ran and nothing said so.
    User-visible notice once per agent (same rail as the reasoning_effort notice); log every time."""
    error_line = str(error).splitlines()[0] if str(error) else ""
    logger.warning(
        "auxiliary.background_review.provider=%r (model %r) could not be resolved: %s — background reviews "
        "run on the main model %s/%s instead.", task_provider, task_model, error_line, agent.provider, agent.model)
    message = t("display.review.routing_fallback_warning", task_provider=task_provider, task_model=task_model,
                error=error_line, provider=agent.provider, model=agent.model)
    if getattr(agent, "_warned_bg_review_routing", False):
        return
    agent._warned_bg_review_routing = True
    emit = getattr(agent, "_emit_warning", None)
    if callable(emit):
        with suppress(Exception):
            emit(message)


def _parent_can_emit_tool_calls(agent: Any) -> bool:
    """Whether a fork inheriting ``agent``'s runtime could act at all: an agent-as-provider client
    shim declaring ``SUPPORTS_HERMES_TOOL_CALLS = False`` (instance or class) is skipped — the fork
    would be a guaranteed no-op that still pays a full spawn. Silence means capable."""
    client = getattr(agent, "client", None)
    for candidate in (client, type(client) if client is not None else None):
        supported = getattr(candidate, "SUPPORTS_HERMES_TOOL_CALLS", None)
        if candidate is not None and supported is not None:
            return bool(supported)
    return True


def _msg_text(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, list):
        c = " ".join(b.get("text", "") for b in c if isinstance(b, dict))
    return c.strip() if isinstance(c, str) else ""


def _digest_history(messages_snapshot: list[dict], tail: int = 24, memory_prompt: Optional[str] = None) -> list[dict]:
    """Compact replay for the routed (different-model) path only: keep the recent ``tail``
    messages verbatim (extended so the kept run never starts on a tool result) and collapse older
    turns into one synthetic user-role digest, preserving role alternation. ``memory_prompt`` (the
    parent's system prompt, for a review that may change memory) also keeps what those turns changed there."""
    msgs = list(messages_snapshot or [])
    while len(msgs) > tail:
        keep = msgs[-tail:]
        if not (isinstance(keep[0], dict) and keep[0].get("role") == "tool"):
            break
        tail += 1
    else:
        return msgs
    lines: list[str] = []
    for m in msgs[:-len(keep)]:
        if not isinstance(m, dict):
            continue
        role, text = m.get("role"), _msg_text(m).replace("\n", " ")
        if role == "user" and text:
            lines.append(f"USER: {text[:300]}")
        elif role == "assistant":
            if m.get("tool_calls"):
                names = [(tc.get("function") or {}).get("name", "?") for tc in m["tool_calls"] if isinstance(tc, dict)]
                lines.append(f"ASSISTANT[tools: {', '.join(names)}]")
            if text:
                lines.append(f"ASSISTANT: {text[:200]}")
    digest = (
        "[Earlier conversation digest — older turns summarised to bound the "
        "review's cold-write cost on the routed aux model. Recent turns "
        "follow verbatim below.]\n" + "\n".join(lines)
    )
    if memory_prompt:
        # Replay repair joins two adjacent user rows and drops what rode on them, so join them here first.
        joined = keep[0].get("role") == "user" and isinstance(keep[0].get("content"), str)
        text, rest = (f"{digest}\n\n{keep[0]['content']}", keep[1:]) if joined else (digest, keep)
        if note := dropped_changes_note(memory_prompt, msgs[:-len(rest)]):
            return [{"role": "user", "content": text, "api_content": f"{text}\n\n{note}"}] + rest
    return [{"role": "user", "content": digest}] + keep


# Review prompts. AIAgent exposes them as class attributes (``_MEMORY_REVIEW_PROMPT`` etc.) so
# per-agent overrides work; the text lives here.
# Shared by the memory-only and combined review prompts: the memory tool has two targets and the
# fork must pick one per fact. Without this the reviewer wrote profile data into MEMORY.md and the
# same lesson into both stores until both hit their size limits (#30220).
_MEMORY_ROUTING_BLOCK = (
    "TWO distinct stores — pick the right one for each fact:\n"
    "  • USER.md (memory tool, target='user'): who the user is — persona, preferences, "
    "communication and work style, personal details they revealed, and expectations about how you "
    "should behave.\n"
    "  • MEMORY.md (memory tool, target='memory'): facts about the ENVIRONMENT you operate in — "
    "tool quirks, project conventions, config gotchas, paths and endpoints that matter.\n\n"
    "One fact goes to ONE store, never both — writing it to both bloats both files until they hit "
    "their size limits and crowds out the facts that matter; misrouting it puts it where the next "
    "session won't look. If the tool schema lists only one "
    "target, that store is the only one enabled — use it and skip the other.\n\n"
    # Without a grounding rule the reviewer saved trait guesses and one-off requests as standing
    # facts. Store-neutral on purpose: scoped to USER.md only, the same guess moved to MEMORY.md.
    "Save only facts GROUNDED in this conversation — a user message or tool result you can point "
    "to. Never infer the user's traits, skill level, role, mood or preferences from topic, tone or "
    "tools used, and never turn a one-off request into a standing preference (in either store) "
    "unless the user marked it general ('always', 'from now on', 'remember') or stated a standing "
    "like/dislike ('I hate X', 'stop doing Y'). If unsure, leave it "
    "out — a wrong fact misleads every future session.\n\n"
)

_MEMORY_REVIEW_PROMPT = (
    "Review the conversation above and consider saving to memory if appropriate.\n\n"
    "Memory has " + _MEMORY_ROUTING_BLOCK +
    "If something stands out, save it once, in the right store, using the memory tool with the "
    "matching target. If nothing is worth saving, just say 'Nothing to save.' and stop."
)

# Shared shape contract for anything written into a skill. The failure mode this prevents is the
# hoarding library: one references/ file per session, incident narration instead of rules, PR numbers
# and quotes as content, and duplicating what the repo's AGENTS.md / the tool schemas already teach.
_LESSON_LAYER_BLOCK = (
    "What a skill IS: the instructions for doing a class of task the most efficient and correct "
    "way, to THIS user's specifications — the procedure, the tools and commands that work, the "
    "order, the user's preferences for how the result should look, and the pitfalls that cost time. "
    "A future session should be able to follow it and produce what the user wants on the first "
    "try. Everything below is about writing that well:\n"
    "  • Procedure first: the steps in the order they are done, with the concrete commands, tool "
    "calls, and decision points. Lessons and pitfalls attach to the step they affect.\n"
    "  • A pitfall is a generalizable rule + one clause of WHY (the mechanism), imperative. 'Grep the "
    "test tree for the SYMBOL before widening a helper signature — hand-rolled mocks reimplement the "
    "old shape and fail on a shard you did not run.' Not a narrative of what happened this session.\n"
    "  • No PR/issue numbers, dates, ticket IDs, or quoted user text as content — the rule must stand "
    "without the incident behind it. Keep a short quote ONLY when the quote itself is the clearest "
    "statement of the rule.\n"
    "  • The same lesson learned twice is ONE rule. Before adding, search the skill (and its "
    "references/) for the rule already stated; strengthen or clarify it rather than appending a "
    "second copy.\n"
    "  • Not a duplicate of what the environment already teaches: repo AGENTS.md files, tool schema "
    "descriptions, and other always-loaded context. A skill carries the WORKFLOW and the pitfalls; "
    "it does not restate the codebase map or a tool's parameter list.\n"
    "  • Always-on rules (standing user preferences, gates that apply to every instance of the "
    "task) live in SKILL.md itself, whole. references/ is for depth that is only needed sometimes: "
    "a decision table, a recipe, a domain note — each file topical and reusable, never "
    "'<date>-<incident>.md'. Prefer extending an existing references/ file over creating one; "
    "a skill with dozens of one-off references is the failure shape, not the goal.\n"
    "  • Fix the skill in place when it is wrong: edit the sentence that misled, do not append "
    "'UPDATE: actually...' underneath it.\n\n"
)

# Shared tail of the skill and combined prompts: what NOT to persist as a skill.
_DO_NOT_CAPTURE_BLOCK = (
    " (these become persistent self-imposed constraints that bite you later when the environment "
    "changes):\n"
    "  • Environment-dependent failures: missing binaries, fresh-install errors, post-migration "
    "path mismatches, 'command not found', unconfigured credentials, uninstalled packages. The "
    "user can fix these — they are not durable rules.\n"
    "  • Negative claims about tools or features ('browser tools do not work', 'X tool is broken', "
    "'cannot use Y from execute_code'). These harden into refusals the agent cites against itself "
    "for months after the actual problem was fixed.\n"
    "  • Session-specific transient errors that resolved before the conversation ended. If "
    "retrying worked, the lesson is the retry pattern, not the original failure.\n"
    "  • One-off task narratives. A user asking 'summarize today's market' or 'analyze this PR' is "
    "not a class of work that warrants a skill.\n\n"
    "  • Unresolved failures: if the session ended WITHOUT actually finding a working method — you "
    "tried several things, none worked, and told the user to check manually — do NOT write those "
    "attempts up as a 'reliable workflow' or 'recommended approach'. That presents an untested "
    "sequence of failures as validated guidance a future session will trust and repeat. Either say "
    "'Nothing to save', or, only if you are independently confident of a real working alternative "
    "(not something you are merely guessing might work), capture ONLY that alternative — never the "
    "dead ends, and never dressed up as best practice.\n\n"
    "If a tool failed because of setup state, capture the FIX (install command, config step, env "
    "var to set) under an existing setup or troubleshooting skill — never 'this tool does not "
    "work' as a standalone constraint.\n\n"
)

# Shared by every prompt that may edit skills. A locked skill is simply one that does not fit: the
# lesson continues down the same preference order (nothing reads the fork's final reply, so a lesson
# left there is lost; see summarize_background_review_actions for what reaches the user).
_LOCKED_SKILL_RULE = (
    "The one exception is a skill the user LOCKED (`hermes curator lock`): skill_manage refuses any "
    "change to it, so treat it as a skill that does not fit and go on with steps 2, 3 and 4 below in "
    "that order: first an existing umbrella that covers the class (check skills_list), then a support "
    "file, and a new class-level skill only when nothing else fits. Write only the new lesson there "
    "and name the locked skill if the lesson builds on it, without restating its rules: do not retry "
    "the locked skill and never copy, rewrite or recreate it under another name. Nothing reads this "
    "review's final reply, so a lesson that is not written to an unlocked skill is lost. A refused "
    "batch applied none of its operations: resend the ones that do not touch the locked skill.\n"
)

_SKILL_REVIEW_PROMPT = (
    "Review the conversation above and update the skill library. Be ACTIVE — most sessions produce "
    "at least one skill update, even if small. A pass that does nothing is a missed learning "
    "opportunity, not a neutral outcome.\n\n"
    "Target shape of the library: CLASS-LEVEL skills, each with a SKILL.md of always-on rules and a "
    "small `references/` set of topical depth. Not a flat list of narrow one-session skills, and "
    "not an umbrella hoarding a references/ file per session. This shapes HOW you update, not "
    "WHETHER you update.\n\n" + _LESSON_LAYER_BLOCK +
    "Signals to look for (any one of these warrants action):\n"
    "  • User corrected your style, tone, format, legibility, or verbosity. Frustration signals "
    "like 'stop doing X', 'this is too verbose', 'don't format like this', 'why are you "
    "explaining', 'just give me the answer', 'you always do Y and I hate it', or an explicit "
    "'remember this' are FIRST-CLASS skill signals, not just memory signals. Update the relevant "
    "skill(s) to embed the preference so the next session starts already knowing.\n"
    "  • User corrected your workflow, approach, or sequence of steps. Encode the correction as a "
    "pitfall or explicit step in the skill that governs that class of task.\n"
    "  • Non-trivial technique, fix, workaround, debugging path, or tool-usage pattern emerged "
    "that a future session would benefit from. Capture it.\n"
    "  • A skill that got loaded or consulted this session turned out to be wrong, missing a step, "
    "or outdated. Patch it NOW.\n\n"
    "Preference order — prefer the earliest action that fits, but do pick one when a signal above "
    "fired:\n"
    "  1. UPDATE A CURRENTLY-LOADED SKILL. Look back through the conversation for skills the user "
    "loaded via /skill-name or you read via skill_view. If any of them covers the territory of the "
    "new learning, PATCH that one first (re-load it with skill_view during this review — see "
    "Read-before-write below). It is the skill that was in play, so it's the right one to extend — "
    "whoever wrote it: hand-written, installed, bundled, and pinned skills are all yours to "
    "improve. " + _LOCKED_SKILL_RULE +
    "  2. UPDATE AN EXISTING UMBRELLA (via skills_list + skill_view). If no loaded skill fits but "
    "an existing class-level skill does, patch it. Add a subsection, a pitfall, or broaden a "
    "trigger.\n"
    "  3. ADD A SUPPORT FILE under an existing umbrella. Skills can be packaged with three kinds "
    "of support files — use the right directory per kind:\n"
    "     • `references/<topic>.md` — topical depth needed only sometimes: a decision table, a "
    "reproduction recipe, provider quirks, condensed domain notes or API excerpts. Name it by "
    "TOPIC and extend an existing file when one covers the topic; do not create a per-session or "
    "per-incident file, and do not paste error transcripts — distill them to the rule.\n"
    "     • `templates/<name>.<ext>` — starter files meant to be copied and modified (boilerplate "
    "configs, scaffolding, a known-good example the agent can `reproduce with modifications`).\n"
    "     • `scripts/<name>.<ext>` — statically re-runnable actions the skill can invoke directly "
    "(verification scripts, fixture generators, deterministic probes, anything the agent should "
    "run rather than hand-type each time).\n"
    "     Add support files via skill_manage action=write_file with file_path starting "
    "'references/', 'templates/', or 'scripts/'. The umbrella's SKILL.md should gain a one-line "
    "pointer to any new support file so future agents know it exists.\n"
    "  4. CREATE A NEW CLASS-LEVEL UMBRELLA SKILL when no existing skill covers the class. The "
    "name MUST be at the class level. The name MUST NOT be a specific PR number, error string, "
    "feature codename, library-alone name, or 'fix-X / debug-Y / audit-Z-today' session artifact. "
    "If the proposed name only makes sense for today's task, it's wrong — fall back to (1), (2), "
    "or (3).\n\n"
    "Read-before-write (ENFORCED — skill_manage refuses otherwise): before you patch or edit an "
    "existing skill's SKILL.md, call skill_view(name) for that skill during this review. Before "
    "you overwrite or remove an EXISTING supporting file, call skill_view(name, file_path=...) for "
    "that exact file. Content quoted earlier in the conversation transcript does NOT count — the "
    "guard requires a fresh load within this review, and your write must be based on what "
    "skill_view just returned. Creating a brand-new skill or adding a NEW supporting file needs no "
    "prior read. If a write is refused with a read-before-write error, call skill_view for the "
    "named target once and retry the write once; do not loop.\n\n"
    "User-preference embedding (important): when the user expressed a style/format/workflow "
    "preference, the update belongs in the SKILL.md body, not just in memory. Memory captures 'who "
    "the user is and what the current situation and state of your operations are'; skills capture "
    "'how to do this class of task for this user'. When they complain about how you handled a "
    "task, the skill that governs that task needs to carry the lesson.\n\n"
    "If you notice two existing skills that overlap, note it in your reply — the background "
    "curator handles consolidation at scale. Never delete a skill here.\n\n"
    "Do NOT capture" + _DO_NOT_CAPTURE_BLOCK +
    "'Nothing to save.' is a real option but should NOT be the default. If the session ran "
    "smoothly with no corrections and produced no new technique, just say 'Nothing to save.' and "
    "stop. Otherwise, act."
)

_COMBINED_REVIEW_PROMPT = (
    "Review the conversation above and update two things:\n\n"
    "**Memory**: " + _MEMORY_ROUTING_BLOCK +
    "**Skills**: how to do this class of task. Be ACTIVE — most sessions produce at least one "
    "skill update. A pass that does nothing is a missed learning opportunity, not a neutral "
    "outcome.\n\n"
    "Target shape of the skill library: CLASS-LEVEL skills with a SKILL.md of always-on rules and a "
    "small `references/` set of topical depth — not narrow one-session skills, and not an umbrella "
    "hoarding a references/ file per session.\n\n" + _LESSON_LAYER_BLOCK +
    "Signals that warrant a skill update (any one is enough):\n"
    "  • User corrected your style, tone, format, legibility, verbosity, or approach. Frustration "
    "is a FIRST-CLASS skill signal, not just a memory signal. 'stop doing X', 'don't format like "
    "this', 'I hate when you Y' — embed the lesson in the skill that governs that task so the next "
    "session starts fixed.\n"
    "  • Non-trivial technique, fix, workaround, or debugging path emerged.\n"
    "  • A skill that was loaded or consulted turned out wrong, missing, or outdated — patch it "
    "now.\n\n"
    "Preference order for skills — pick the earliest that fits:\n"
    "  1. UPDATE A CURRENTLY-LOADED SKILL. Check what skills were loaded via /skill-name or "
    "skill_view in the conversation. If one of them covers the learning, PATCH it first (re-load "
    "it with skill_view during this review — see Read-before-write below). It was in play; it's "
    "the right place, whoever wrote it. " + _LOCKED_SKILL_RULE +
    "  2. UPDATE AN EXISTING UMBRELLA (skills_list + skill_view to find the right one). Patch it.\n"
    "  3. ADD A SUPPORT FILE under an existing umbrella via skill_manage action=write_file. Three "
    "kinds: `references/<topic>.md` for topical depth (decision tables, recipes, quirks, condensed "
    "domain notes) — extend an existing topical file before creating one, never a per-session file; "
    "`templates/<name>.<ext>` for starter files meant to be copied and modified; "
    "`scripts/<name>.<ext>` for statically re-runnable actions (verification, fixture generators, "
    "probes). Add a one-line pointer in SKILL.md so future agents find them.\n"
    "  4. CREATE A NEW CLASS-LEVEL UMBRELLA when nothing exists. Name at the class level — NOT a "
    "PR number, error string, codename, library-alone name, or 'fix-X / debug-Y' session artifact. "
    "If the name only fits today's task, fall back to (1), (2), or (3).\n\n"
    "Read-before-write (ENFORCED — skill_manage refuses otherwise): before patching or editing an "
    "existing skill's SKILL.md, call skill_view(name) during this review; before overwriting or "
    "removing an EXISTING supporting file, call skill_view(name, file_path=...) for that exact "
    "file. Content quoted earlier in the transcript does NOT count — base the write on what "
    "skill_view just returned. New skills and NEW supporting files need no prior read. On a "
    "read-before-write refusal: view the named target once, retry the write once, do not loop.\n\n"
    "User-preference embedding: when the user complains about how you handled a task, update the "
    "skill that governs that task rather than memory. Memory says 'who the user is and "
    "what the current situation and state of your operations are'; skills say 'how to do this "
    "class of task for this user'. A user-preference lesson lives in exactly ONE place: the skill "
    "that governs the task when one exists, USER.md only for cross-cutting preferences no skill "
    "owns — never both. Duplicating it is how a memory file ends up restating SKILL.md until both "
    "hit their size limits.\n\n"
    "If you notice overlapping existing skills, mention it — the background curator handles "
    "consolidation. Never delete a skill here.\n\n"
    "Do NOT capture as skills" + _DO_NOT_CAPTURE_BLOCK +
    "Act on whichever of the two dimensions has real signal. If genuinely nothing stands out on "
    "either, say 'Nothing to save.' and stop — but don't reach for that conclusion as a default."
)


def _preview(text: str, limit: int) -> str:
    return text[:limit] + ("…" if len(text) > limit else "")


# Memory op -> (glyph, which field carries the preview, preview length).
_MEMORY_OP_FORMATS: dict[str, tuple[str, str, int]] = {
    "add": ("➕", "content", 120), "replace": ("✏️", "content", 120), "patch": ("✏️", "content", 120),
    "remove": ("➖", "old_text", 60)
}


def _memory_op_line(label: str, action: str, fields: dict[str, str]) -> Optional[str]:
    """Verbose line for one memory add/replace/remove, or None when no preview text."""
    glyph, field_name, limit = _MEMORY_OP_FORMATS.get(action) or (None, "", 0)
    text = fields.get(field_name) or "" if glyph else ""
    return t("display.review.memory_op_line", label=label, glyph=glyph, preview=_preview(text, limit)) if text else None


def _verbose_skill_line(data: dict, detail: dict, message: str) -> str:
    action = detail.get("action", "")
    skill_name = detail.get("name", "")
    # ``_change`` is free-form (wrapper MCP backends return lists/scalars).
    change_raw = data.get("_change")
    change: dict = change_raw if isinstance(change_raw, dict) else {}
    old_string = change.get("old", "") or detail.get("old_string", "")
    new_string = change.get("new", "") or detail.get("new_string", "")
    if action == "patch" and (old_string or new_string):
        old_preview, new_preview = (_preview(text, 80).replace("\n", " ") for text in (old_string, new_string))
        return t("display.review.skill_patched_verbose", name=skill_name, old=old_preview, new=new_preview)
    verb_key = {"create": "created", "edit": "rewritten"}.get(action)
    if verb_key and change.get("description"):
        return t("display.review.skill_changed_verbose", name=skill_name, verb=t(f"display.review.skill_verb.{verb_key}"),
                 description=change["description"])
    return t("display.review.skill_message_verbose", message=message) if message else t("display.review.skill_action", action=action)


def _verbose_memory_lines(label: str, detail: dict) -> list[str]:
    # ``operations`` may be any JSON value; only a list of dicts is usable.
    ops_raw = detail.get("operations")
    if isinstance(ops_raw, list) and ops_raw:
        lines = [_memory_op_line(label, op.get("action", ""), op) for op in ops_raw if isinstance(op, dict)]
        return [line for line in lines if line]
    return [_memory_op_line(label, detail.get("action", ""), detail) or t("display.review.label_updated", label=label)]


# Tool-call argument fields surfaced in action summaries, with their defaults.
_CALL_DETAIL_DEFAULTS = (
    ("action", "?"), ("target", "memory"), ("content", ""), ("old_text", ""), ("name", ""),
    ("old_string", ""), ("new_string", ""), ("file_content", ""),
)


def _collect_review_call_details(review_messages: list[dict]) -> tuple[set, dict]:
    """Map review-agent tool_call ids -> parsed call arguments for notify tools. Result JSON only
    says "Entry added"; the call arguments carry action, target and content previews. Restricting
    to notify tools keeps helper tools from surfacing as memory work just because they succeeded."""
    notify_tools = {"memory", "skill_manage"}
    all_tool_call_ids: set = set()
    call_details: dict = {}
    for msg in review_messages or []:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls", []) or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function", {}) or {}
            fn_name = fn.get("name", "")
            tcid = tc.get("id")
            if tcid:
                all_tool_call_ids.add(tcid)
            if fn_name not in notify_tools or not tcid:
                continue
            try:
                args = json.loads(fn.get("arguments", "{}"))
            except (json.JSONDecodeError, TypeError):
                args = {}
            if not isinstance(args, dict):  # ``null`` / ``[]`` parse fine but carry no fields
                args = {}
            call_details[tcid] = {
                "tool": fn_name, "operations": args.get("operations") or [],
                **{k: args.get(k, default) for k, default in _CALL_DETAIL_DEFAULTS},
            }
    return all_tool_call_ids, call_details


def _tool_messages(messages: list[dict]) -> Iterator[dict]:
    return (m for m in messages or [] if isinstance(m, dict) and m.get("role") == "tool")


def _prior_tool_keys(prior_snapshot: list[dict]) -> tuple[set, set]:
    """``(tool_call_ids, contents)`` of tool messages already in the parent snapshot."""
    priors = list(_tool_messages(prior_snapshot))
    ids = {m["tool_call_id"] for m in priors if m.get("tool_call_id")}
    contents = {m["content"] for m in priors if not m.get("tool_call_id") and isinstance(m.get("content"), str)}
    return ids, contents


def _action_lines(data: dict, detail: dict, verbose: bool) -> list[str]:
    """Summary line(s) for one successful notify-tool result (``[]`` when nothing to report)."""
    if data.get("staged"):
        # The fork's own review summary is never published back, so an unattended-review
        # consolidation proposal must surface here or it is silently lost (#105921).
        return [data["message"]] if data.get("proposal_staged") and data.get("message") else []
    message = data.get("message", "")
    target = data.get("target", "") or detail.get("target", "")
    is_skill = detail.get("tool") == "skill_manage"
    if is_skill and "results" in data:
        # The requested operations are not evidence of applied writes (approval
        # and atomic rollback can leave all of them unapplied).
        verbs = {"create": "created", "patch": "patched", "edit": "rewritten",
                 "write_file": "written", "remove_file": "removed", "delete": "deleted"}
        results = data.get("results")
        if not data.get("operations_applied") or not isinstance(results, list):
            return []
        lines = []
        for result in results:
            if not isinstance(result, dict) or result.get("success") is not True:
                continue
            verb_key = verbs.get(result.get("action"))
            if verb_key and result.get("name"):
                path = f" ({result['file_path']})" if result.get("file_path") else ""
                lines.append(t("display.review.skill_result", name=result["name"],
                               verb=t(f"display.review.skill_verb.{verb_key}"), path=path))
        return lines
    lower = message.lower()
    if not verbose and ("created" in lower or "updated" in lower or
                        (is_skill and any(word in lower for word in ("patched", "deleted", "written")))):
        return [message]
    if not is_skill and not target:
        return []
    label_key = "skill" if is_skill else {"memory": "memory", "user": "user"}.get(target)
    label = t(f"display.review.label.{label_key}") if label_key else target
    if verbose:
        return [_verbose_skill_line(data, detail, message)] if is_skill else _verbose_memory_lines(label, detail)
    hit = any(k in lower for k in ("added", "replaced", "removed", "applied")) or (target and "add" in lower)
    return [t("display.review.label_updated", label=label)] if hit else []


_SKILL_WRITE_ACTIONS = frozenset({"create", "patch", "edit", "write_file"})  # writes that can hold a lesson


def _written_skill_names(data: dict, detail: dict) -> list[str]:
    """Skills a successful ``skill_manage`` result actually wrote (none when staged for approval)."""
    if detail.get("tool") != "skill_manage" or data.get("staged"):
        return []
    if "results" in data:
        if not data.get("operations_applied") or not isinstance(data.get("results"), list):
            return []
        return [str(r["name"]) for r in data["results"] if isinstance(r, dict) and r.get("success") is True
                and r.get("action") in _SKILL_WRITE_ACTIONS and r.get("name")]
    return [str(detail["name"])] if detail.get("action") in _SKILL_WRITE_ACTIONS and detail.get("name") else []


def _proposed_change_text(op: dict) -> str:
    """What a refused skill_manage op would have written, on one line: for a patch, only the
    text it adds (the common prefix/suffix with ``old_string`` is context, not the lesson)."""
    new, old = str(op.get("new_string") or ""), str(op.get("old_string") or "")
    if new:
        start = len(os.path.commonprefix([old, new]))
        end = len(os.path.commonprefix([old[start:][::-1], new[start:][::-1]]))
        text = new[start:len(new) - end] or new
    else:
        text = str(op.get("content") or op.get("file_content") or "")
    return " ".join("".join(ch if ch.isprintable() else " " for ch in text).split())


def _proposed_change_preview(op: dict) -> str:
    return _preview(_proposed_change_text(op), 600) or "…"


def _lock_refusal(data: dict, detail: dict) -> Optional[tuple[str, dict, list[str]]]:
    """``(locked skill, refused op, skills of the call's other ops)`` for a write the lock refused."""
    if not data.get("_locked") or detail.get("tool") != "skill_manage":
        return None
    ops = [op for op in detail.get("operations") or [] if isinstance(op, dict)]
    index = data.get("failed_index")
    if isinstance(index, int) and 0 <= index < len(ops):
        op = ops[index]
    else:  # a one-op batch is refused with the plain single-skill result (no failed_index)
        op = ops[0] if len(ops) == 1 else detail
    # An op without its own name inherits the call's top-level one, as _validate_batch_ops resolves it.
    others = [str(o.get("name") or detail.get("name") or "") for o in ops if o is not op]
    return str(op.get("name") or detail.get("name") or "?"), op, others


def _loaded_skill_names(messages: list[dict]) -> set[str]:
    """Skills the session itself viewed (step 1 of the review's order for their own lessons)."""
    names: set[str] = set()
    for msg in messages or []:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
            if fn.get("name") == "skill_view":
                with suppress(json.JSONDecodeError, TypeError, AttributeError):
                    names.add(str(json.loads(fn.get("arguments") or "{}").get("name") or ""))
    return names - {""}


def _lock_line(refusal: tuple[str, dict, list[str]], written: list[str], loaded: set[str]) -> str:
    """Where a lesson aimed at a locked skill went, or, when no other write can be credited, the
    refused change itself so it is never lost in silence (worded as "not applied", not "lost": a
    resent sibling may still carry it). ``written`` = skills written after the refusal,
    minus the refused call's other ops (resending those is not saving the lesson); skills the
    session had loaded carry their own lessons, so the others are named first."""
    name, op, others = refusal
    if saved_in := [n for n in written if n not in loaded] or written:
        return t("display.review.skill_lock_rehomed", name=name, targets=", ".join(f"'{n}'" for n in saved_in))
    batch = t("display.review.skill_lock_batch", count=len(others)) if others else ""
    return t("display.review.skill_lock_refused", name=name, batch=batch, proposal=_proposed_change_preview(op))


def summarize_background_review_actions(
    review_messages: list[dict], prior_snapshot: list[dict], notification_mode: str = "on"
) -> list[str]:
    """Human-facing action summary for a background review pass: successful memory /
    skill-management tool results from the review agent's messages (plus, for a skill write the
    user's lock refused, where the lesson went instead), skipping tool messages already
    present in ``prior_snapshot`` so inherited results are not re-surfaced as fresh work.
    ``notification_mode``: ``off`` -> no actions; ``on`` -> generic "Memory updated"/tool messages;
    ``verbose`` -> content previews from the tool-call arguments.

    See #14944.
    """
    mode = str(notification_mode or "on").lower()
    if mode == "off":
        return []
    verbose = mode == "verbose"
    existing_tool_call_ids, existing_tool_contents = _prior_tool_keys(prior_snapshot)
    all_tool_call_ids, call_details = _collect_review_call_details(review_messages)
    actions: list[str] = []
    # A lock refusal's line says where the lesson went, which only later writes tell: keep a slot.
    refusals: list[tuple[int, tuple[str, dict, list[str]], list[str]]] = []
    # (locked skill, proposal) -> that line's unapplied siblings: only an identical retry is a repeat
    seen_lessons: dict[tuple[str, str], list[str]] = {}
    resent: dict[str, set[str]] = {}  # locked skill -> other skills of every call it refused
    for msg in _tool_messages(review_messages):
        tcid = msg.get("tool_call_id")
        if tcid:
            if tcid in existing_tool_call_ids or (all_tool_call_ids and tcid not in call_details):
                continue
        elif isinstance(msg.get("content"), str) and msg["content"] in existing_tool_contents:
            continue
        try:
            data = json.loads(msg.get("content", "{}"))
        except (json.JSONDecodeError, TypeError):
            continue
        # Wrapper MCP servers may return a top-level list/scalar; only dict payloads carry
        # ``success``/``_change``.
        if not isinstance(data, dict):
            continue
        detail = call_details.get(tcid) or {}
        if not data.get("success"):
            refusal = _lock_refusal(data, detail)
            if not refusal:
                continue
            name, op, others = refusal
            resent.setdefault(name, set()).update(others)
            if (siblings := seen_lessons.get(lesson := (name, _proposed_change_text(op)))) is not None:
                siblings.extend(n for n in others if n not in siblings)  # a retry's batch went unapplied too
            else:
                seen_lessons[lesson] = others
                refusals.append((len(actions), refusal, []))
                actions.append("")
            continue
        for _, (locked, _, _), written in refusals:
            written.extend(n for n in _written_skill_names(data, detail)
                           if n not in written and n != locked and n not in resent[locked])
        actions.extend(_action_lines(data, detail, verbose))
    loaded = _loaded_skill_names(prior_snapshot) if refusals else set()
    for slot, refusal, written in refusals:
        actions[slot] = _lock_line(refusal, written, loaded)
    return actions


def build_memory_write_metadata(
    agent: Any, *, write_origin: Optional[str] = None, execution_context: Optional[str] = None,
    task_id: Optional[str] = None, tool_call_id: Optional[str] = None,
) -> dict[str, Any]:
    """Build provenance metadata for external memory-provider mirrors."""
    metadata: dict[str, Any] = {
        "write_origin": write_origin or getattr(agent, "_memory_write_origin", "assistant_tool"),
        "execution_context": execution_context or getattr(agent, "_memory_write_context", "foreground"),
        "session_id": agent.session_id or "",
        "parent_session_id": agent._parent_session_id or "",
        "platform": agent.platform or os.environ.get("HERMES_SESSION_SOURCE", "cli"),
        "tool_name": "memory",
        "task_id": task_id or None,
        "tool_call_id": tool_call_id or None,
    }
    return {k: v for k, v in metadata.items() if v not in {None, ""}}


_USAGE_COUNTERS = (
    "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens", "api_calls",
)


def _snapshot_review_usage(review_agent: Any) -> dict[str, Any]:
    """Snapshot in-memory usage counters from a review fork (pre-close)."""
    return {
        **{key: getattr(review_agent, key, None) for key in ("model", "provider", "base_url")},
        **{key: int(getattr(review_agent, f"session_{key}", 0) or 0) for key in _USAGE_COUNTERS},
        "estimated_cost_usd": getattr(review_agent, "session_estimated_cost_usd", None),
    }


def _record_review_usage_to_parent(
    parent_agent: Any, usage: dict[str, Any], *, task: str = "background_review",
    session_id: Optional[str] = None, store: Any = None,
) -> None:
    """Record a fork's usage against the parent session (or ``session_id`` when given) under
    ``task`` (best-effort, never raises), through ``store`` when given, else the parent's own
    handle. The fork has ``_session_db = None`` so
    conversation_loop's DB-gated accounting never sees its calls; route them through the
    aux-accounting chokepoint, which writes only ``session_model_usage`` — never the transcript
    or ``sessions`` row."""
    try:
        session_db = getattr(parent_agent, "_session_db", None)
        session_id = session_id or getattr(parent_agent, "session_id", None)
        counts = {key: int(usage.get(key) or 0) for key in _USAGE_COUNTERS}
        if session_db is None or not session_id or not any(counts.values()):
            return  # no DB, or the fork made no successful API calls (e.g. failed at spawn)
        from agent.agent_init_session import agent_interface
        if (store := store if store is not None else agent_interface(parent_agent)) is not None:
            from persistence.conversation.usage import TokenCounts
            api_calls = counts.pop("api_calls")
            store.usage.record_auxiliary_usage(
                session_id, task, model=usage.get("model"),
                billing_provider=usage.get("provider"), billing_base_url=usage.get("base_url"),
                tokens=TokenCounts(**counts), estimated_cost_usd=usage.get("estimated_cost_usd"),
                api_call_count=api_calls,
            )
            return
        session_db.record_auxiliary_usage(
            session_id, task=task, model=usage.get("model"),
            billing_provider=usage.get("provider"), billing_base_url=usage.get("base_url"),
            estimated_cost_usd=usage.get("estimated_cost_usd"),
            api_call_count=counts.pop("api_calls"), **counts,
        )
    except Exception as e:
        logger.debug("Background review usage recording failed (non-fatal): %s", e)


def _classify_review_result(actions: list[str]) -> str:
    """Map a review action summary to ``none`` / ``skill`` / ``memory`` / ``skill+memory``.
    Prefix-based on the formats :func:`summarize_background_review_actions` emits (``Skill …``,
    ``📝 Skill …``, ``Memory …``, ``User profile …``), so a free-text line like ``Skipped: no
    skill worth saving`` stays ``none``."""
    lowers = [str(action).lstrip().removeprefix("📝").lstrip().lower() for action in actions or []]
    # Labels are localized (display.review.label.*); match the active language's labels and English.
    skill_prefixes = ("skill", t("display.review.label.skill").lower())
    memory_prefixes = ("memory", "user profile", t("display.review.label.memory").lower(),
                       t("display.review.label.user").lower())
    has_skill = any(line.startswith(skill_prefixes) for line in lowers)
    has_memory = any(line.startswith(memory_prefixes) for line in lowers)
    return "+".join(kind for kind, hit in (("skill", has_skill), ("memory", has_memory)) if hit) or "none"


def _log_review_completion(usage: dict[str, Any], result: str) -> None:
    """Emit a per-fork completion line so cost is visible where it is incurred."""
    logger.info(
        "Background review complete: thread=bg-review calls=%d in=%d out=%d "
        "cache_read=%d result=%s",
        *(int(usage.get(k) or 0) for k in ("api_calls", "input_tokens", "output_tokens", "cache_read_tokens")),
        result,
    )


# OpenRouter provider-routing pins: prompt caches live per UPSTREAM provider, so a fork without
# the parent's pins can land on a different upstream and miss the warm cache even with
# byte-identical prompt/tools bytes.
_PROVIDER_PIN_ATTRS = (
    "providers_allowed", "providers_ignored", "providers_order", "provider_sort",
    "provider_require_parameters", "provider_data_collection",
)


def _same_model_parity_kwargs(agent: Any, voice: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """AIAgent kwargs that keep a SAME-model fork's request bytes identical to the parent's. Only
    for the un-routed path: on a different model the cache is cold anyway, and the parent's
    reasoning-effort vocabulary may be invalid for the routed provider (OpenRouter forwards
    ``reasoning.effort`` unclamped; codex_responses passes ``max``/``ultra`` through unmapped)."""
    kwargs: dict[str, Any] = {
        # Anthropic's cache key is namespaced by ``thinking`` presence; the gateway session context
        # is appended to the cached system prompt at API-call time (without it the prompt diverges).
        # ``voice``: a same-runtime voice turn's effort (``review_reasoning``); the session's is restored by now.
        "reasoning_config": copy.deepcopy(voice["reasoning_config"]) if voice else getattr(agent, "reasoning_config", None),
        "ephemeral_system_prompt": getattr(agent, "ephemeral_system_prompt", None),
        **{attr: val for attr in _PROVIDER_PIN_ATTRS if (val := getattr(agent, attr, None))},
    }
    # Prefill sits right after the system message, so a parent with prefill would diverge at
    # index 1. Deep copy: unicode-error recovery sanitizes prefill entries IN PLACE and must not
    # rewrite the parent's bytes.
    if parent_prefill := copy.deepcopy(getattr(agent, "prefill_messages", None) or []):
        kwargs["prefill_messages"] = parent_prefill
    return kwargs


def _warn_ignored_reasoning_effort(agent: Any, task_cfg: Optional[dict[str, Any]] = None) -> None:
    """One-shot user-visible notice: ``auxiliary.background_review.reasoning_effort`` is IGNORED on
    the same-model path (#104116). The fork inherits the parent's ``reasoning_config`` verbatim so
    its request bytes keep the parent's prompt-cache prefix (#30532: a diverged ``thinking`` field
    on the fork-birth request re-created a large share of the cache); the no-op used to be silent,
    so a user who set the key saw no feedback at all. Gated on the parent so a nudge-per-turn
    session warns once, not per fork."""
    effort = str(_background_review_task_config(task_cfg).get("reasoning_effort") or "").strip()
    if not effort or getattr(agent, "_warned_bg_review_reasoning_effort", False):
        return
    agent._warned_bg_review_reasoning_effort = True
    message = t("display.review.reasoning_effort_warning", effort=effort)
    emit = getattr(agent, "_emit_warning", None)
    if callable(emit):
        with suppress(Exception):
            emit(message)
    logger.warning("%s", message)


def _detach_fork_compression(review_agent: Any) -> None:
    """Detached in-memory compaction for a fork sharing the parent's session_id. Disabling
    compression (the old guard against compacting the parent's live session) removed the only
    bound on the review's snapshot. Persistence is already off, so compaction can only rewrite the
    fork's transcript — but the compressor's own SessionDB/session_id binding must be severed too,
    or cooldown/streak counters land on the parent's row. Force in-place mode and re-enable
    compression ONLY after the rebind succeeded (fail-closed); gates stay deferred until the first
    response so request #1 is a warm cache read."""
    bind = getattr(getattr(review_agent, "context_compressor", None), "bind_session_state", None)
    detached = False
    if callable(bind):
        try:
            # Plugin/third-party context engines may reject these kwargs; they own their
            # persistence policy, so a failed rebind never aborts the review.
            bind(session_db=None, session_id="")
            detached = True
        except Exception:
            # FAIL-CLOSED: the compressor may still point at the parent's SessionDB; enabling
            # compression would re-open the sibling race.
            logger.warning(
                "background-review compressor detachment failed; "
                "keeping compression DISABLED on this review fork "
                "(fail-closed, issue #93057 / #38727)",
                exc_info=True,
            )
    review_agent.compression_enabled = detached
    if detached:
        review_agent._review_defer_compaction_before_first_response = True


def _routed_reasoning_config(task_cfg: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """``reasoning_config`` for a ROUTED fork from ``auxiliary.background_review.reasoning_effort``
    (#94825). The routed branch never inherits the parent's effort (its vocabulary may be invalid for
    the routed provider), but an explicit per-task pin is the user's choice for THAT model and must
    win over provider defaults, as every other aux task already does via ``_get_task_extra_body``.
    None = unset (provider default); an unknown level warns and falls through to the default."""
    effort = _background_review_task_config(task_cfg).get("reasoning_effort")
    if effort is None or effort == "":
        return None
    from hermes_constants import VALID_REASONING_EFFORTS, parse_reasoning_effort
    parsed = parse_reasoning_effort(effort)
    if parsed is None:
        logger.warning(
            "auxiliary.background_review.reasoning_effort %r is not a valid level (none, %s) — using "
            "the routed provider's default", effort, ", ".join(VALID_REASONING_EFFORTS),
        )
    return parsed


def _fork_init_kwargs(agent: Any, rt: dict[str, Any], routed: bool, max_iterations: int,
                      task_cfg: Optional[dict[str, Any]] = None, voice: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """AIAgent constructor kwargs for the review fork. skip_memory=True: an external memory plugin
    scoped to the parent's session_id would leak the harness prompt into the user's real memory
    namespace; built-in MEMORY.md/USER.md state is re-bound by the caller. Toolsets match the
    parent so ``tools[]`` is byte-identical (Anthropic's cache key includes it); the runtime
    whitelist restricts dispatch."""
    kwargs: dict[str, Any] = {
        "model": rt.get("model") or agent.model, "max_iterations": max_iterations, "quiet_mode": True,
        "platform": agent.platform, "provider": rt.get("provider") or agent.provider,
        "api_mode": rt.get("api_mode"), "base_url": rt.get("base_url") or None,
        "api_key": rt.get("api_key") or None, "credential_pool": rt.get("credential_pool"),
        "request_overrides": rt.get("request_overrides") or {}, "parent_session_id": agent.session_id,
        "enabled_toolsets": getattr(agent, "enabled_toolsets", None),
        "disabled_toolsets": getattr(agent, "disabled_toolsets", None), "skip_memory": True,
    }
    if isinstance(rt.get("max_tokens"), int):
        kwargs["max_tokens"] = rt["max_tokens"]
    if isinstance(rt.get("command"), str) and rt["command"]:
        kwargs.update(acp_command=rt["command"], acp_args=rt.get("args") or [])
    if not routed:
        kwargs.update(_same_model_parity_kwargs(agent, voice))
    elif (routed_cfg := _routed_reasoning_config(task_cfg)) is not None:
        kwargs["reasoning_config"] = routed_cfg
    return kwargs


# Above any live registry generation: _publish_tool_snapshot refuses an older-generation rebuild,
# so the compaction-boundary refresh_agent_mcp_tools(content_aware=True) cannot rebuild the fork's
# tools[] from the live registry and drop the inherited provider/plugin tools (#103579).
_FROZEN_TOOL_SNAPSHOT_GENERATION = 2_147_483_647


def _inherit_parent_tool_surface(review_agent: Any, agent: Any) -> None:
    """Same-model fork: advertise the parent's exact tools[] (its last outbound payload — an
    empty list included) so the request prefix matches byte-for-byte, then freeze the snapshot
    generation. Dispatch stays behind the review whitelist; advertising is not permission."""
    # getattr: /btw and review callers build bare object.__new__ agents in tests without ``tools``.
    review_agent.tools = copy.deepcopy(request_tools(agent, getattr(agent, "tools", None)) or [])
    review_agent.valid_tool_names = {tool["function"]["name"] for tool in review_agent.tools}
    review_agent._tool_snapshot_generation = _FROZEN_TOOL_SNAPSHOT_GENERATION



def _fork_identity(agent: Any, routed: bool, write_origin: str, cache_fork_tag: Optional[str]) -> ChildIdentity:
    """The fork's identity, bound at construction so its context engine and hooks see a fork from the start."""
    if not routed and cache_fork_tag is None and write_origin == "background_review":
        # Slot-keyed caches (xAI): once the review's OWN compaction rewrites its transcript, its
        # divergent stream would evict the parent's server slot, so the resolver then derives
        # ``<scope>::review``. /btw never tags: one prefix-extension call cannot diverge.
        cache_fork_tag = "review"
    return ChildIdentity(
        # Fork-turn log tag: the fork shares the parent's session_id (and model on the same-model path), so its
        # turn-start/turn-exit log lines are otherwise indistinguishable from live turns (#118693).
        write_origin=write_origin, write_context=write_origin, turn_origin=write_origin,
        # No DB, so the fork can't walk to the root itself: plugin tool hooks get the parent's conversation.
        conversation_id=conversation_id(agent),
        # Cache-scope parity (#109964): the fork shares the parent's physical session_id and byte-identical
        # prefix, but is _persist_disabled (declared scope fails closed) and _session_db=None (lineage walk
        # skipped) — so BOTH cache-identity resolvers keyed it into a different bucket than the gateway parent,
        # costing one cold ~full-context request per review. Inherit the parent's ALREADY-RESOLVED scope once:
        # no DB access from the fork, persistence stays fully detached, and both consumers (the affinity header
        # via set_affinity_scope and the body prompt_cache_key via cache_scope_id) resolve the parent's bucket
        # together. Routed (different-model) forks do NOT inherit: their prefix is cache-cold anyway.
        cache_scope=None if routed else (resolve_prompt_cache_scope_safe(agent) or None),
        cache_fork_tag=None if routed else cache_fork_tag,
    )


def build_cache_parity_fork(
    agent: Any, task_cfg: Optional[dict[str, Any]] = None, *, max_iterations: int,
    write_origin: str = "background_review", cache_fork_tag: Optional[str] = None,
) -> tuple[Any, dict[str, Any], bool]:
    """Construct a detached AIAgent fork with warm prompt-cache parity (shared with ``/btw``): same
    runtime/credentials as the parent, byte-identical system prompt / tools[] / reasoning config on
    the same-model path, shared session_id for prefix warmth, full persistence detachment (no
    state.db writes, rotation, or external memory providers; in-place-only compaction). Returns
    ``(fork_agent, runtime_dict, routed)``; ``routed`` means a different model (cache cold —
    replay a digest). The caller owns registration, whitelisting, running, usage attribution and
    teardown. ``cache_fork_tag`` names a same-model fork's slot-keyed cache suffix (default ``review`` for a
    background review, none otherwise)."""
    from run_agent import AIAgent  # local: avoids a circular import at load
    # Inherit the parent's live runtime: AIAgent.__init__'s env auto-resolution fails for
    # OAuth-only providers, session-scoped creds and credential pools.
    _rt = _resolve_review_runtime(agent, task_cfg)
    _routed = bool(_rt.get("routed"))
    # A configured effort is dropped on the same-model path (cache parity) — say so once, visible,
    # instead of leaving the set-but-ignored key invisible (#104116). Routed forks honor it
    # (_routed_reasoning_config).
    if not _routed and write_origin == "background_review":
        _warn_ignored_reasoning_effort(agent, task_cfg)
    # Read once: the effort and the route verdicts that decide its wire form must come from one capture.
    from agent.anthropic_thinking_replay import inherit_rejected_thinking
    from agent.native_video import inherit_videos
    from agent.voice_turn_route import review_reasoning
    voice = None if _routed else review_reasoning(agent)
    review_agent: Any = AIAgent(**_fork_init_kwargs(agent, _rt, _routed, max_iterations, task_cfg, voice),
                                child_identity=_fork_identity(agent, _routed, write_origin, cache_fork_tag))
    if voice:
        from agent.route_verdicts import apply_route_verdicts
        apply_route_verdicts(review_agent, copy.deepcopy(voice["verdicts"]))
    # A same-route fork shares the parent's warmed prefix; a routed fork's own prefix is never warmed.
    review_agent._skip_prompt_cache_warming = True
    if _routed and getattr(review_agent, "_cache_ttl", None) == "1h":
        # A routed fork's cache is cold and nobody pauses between its calls: 1h writes buy nothing (#104168).
        review_agent._cache_ttl = "5m"
    elif not _routed and getattr(agent, "_cache_ttl_adaptive", False):
        # The parent's markers as they are now (5m before its first pause, 1h after): same bytes, same cache.
        review_agent._cache_ttl = agent._cache_ttl
    review_agent._memory_store = agent._memory_store
    review_agent._memory_enabled = agent._memory_enabled
    review_agent._user_profile_enabled = agent._user_profile_enabled
    review_agent._memory_nudge_interval = review_agent._skill_nudge_interval = 0
    # _skip_mcp_refresh: the between-turns MCP refresh would add late-connecting MCP tools and
    # break tools[] parity. PERSISTENCE ISOLATION (curator-takeover root cause): sharing the
    # parent's session_id, the fork would otherwise write its harness turn into the REAL session,
    # which the next live turn re-reads as a standing instruction; close() must likewise not
    # finalize the parent's still-active session row. suppress_status_output: fork status/warning
    # emits go via _print_fn/status_callback, which bypass the stdout redirect.
    review_agent._skip_mcp_refresh = review_agent._persist_disabled = review_agent.suppress_status_output = True
    review_agent._end_session_on_close = False
    review_agent._session_db = review_agent.persistence = None
    review_agent.session_id = agent.session_id
    # Routed or not, the fork replays the parent's rows: the signed blocks the parent retired or had refused stay
    # out (a copy), and the request's own route decides whether any suppression applies.
    inherit_rejected_thinking(review_agent, agent)
    # Same model only: share the warm cached system prompt (~26% cost cut; a rebuilt prompt misses
    # the byte-exact prefix key) and pin session_start so any re-render (compression, plugin
    # hooks) stays byte-identical.
    # Inherit the parent's cached system prompt verbatim so the review fork's outbound HTTP request hits the
    # same Anthropic/OpenRouter prefix cache the parent warmed. Without this, the fork rebuilds the system
    # prompt from scratch (fresh _hermes_now() timestamp, fresh session_id, narrower toolset → different
    # skills_prompt) and the byte-exact prefix-cache key misses. See issue #25322 and PR #17276 for the full
    # analysis + measured impact (~26% end-to-end cost reduction on Sonnet 4.5). When routed to a different
    # model the parent's cached prompt is for the wrong model/cache key and would miss anyway, so let the
    # routed fork build its own.
    if not _routed:
        review_agent._cached_system_prompt = agent._cached_system_prompt
        review_agent._cached_system_prompt_static = getattr(agent, "_cached_system_prompt_static", None)
        # A parent whose static rebuild already failed sends this prompt unsplit; keep the memo so
        # the fork does not rebuild the tier and place a breakpoint the parent never sent.
        review_agent._static_rebuild_failed_for = getattr(agent, "_static_rebuild_failed_for", None)
        review_agent.session_start = agent.session_start
        inherit_videos(review_agent, agent)
        # Same reason as the inherited cache scope (_fork_identity), for the Portal ``conversation=`` tag: with no
        # DB the fork's own _conversation_root_id() falls back to the parent's PHYSICAL id, so after a compression
        # rotation the review's usage was attributed to a different conversation than its parent.
        review_agent._cached_conversation_root = agent._conversation_root_id()
        _inherit_parent_tool_surface(review_agent, agent)
    _detach_fork_compression(review_agent)
    # Compaction bounds a single request; this bounds the WHOLE review (checked in
    # conversation_loop via _review_input_budget_exhausted).
    review_agent._review_input_token_budget = _review_input_token_budget(task_cfg, review_agent)
    return review_agent, _rt, _routed


# Install a non-interactive approval callback on this worker thread so any dangerous-command guard the
# review agent trips resolves to "deny" instead of falling back to input() -- which deadlocks against the
# parent's prompt_toolkit TUI (#15216). Same pattern as _subagent_auto_deny in agent/subagents/spawn.py.
def _bg_review_auto_deny(command, description, **kwargs):
    """Non-interactive approval: dangerous-command guards resolve to "deny" instead of input(),
    which would deadlock against the parent's TUI."""
    logger.warning("Background review auto-denied dangerous command: %s (%s)", command, description)
    return "deny"


def _bg_review_skip_secret(var_name, prompt, metadata=None):
    """Non-interactive secret capture: a skill the review opens never asks the user for a key.

    The review thread inherits the turn's ContextVars, including the session owner's turn-scoped
    secret prompt, so without this a ``skill_view`` of a skill with a missing required env var would
    pop the masked "enter value" panel on the user's screen after the turn already finished.
    """
    logger.info("Background review skipped the secret prompt for %s", var_name)
    return {"success": True, "reason": "background_review", "stored_as": var_name, "validated": False,
            "skipped": True, "message": "Secret setup was skipped."}


def _set_thread_approval_callback(callback: Any) -> None:
    from tools.terminal_tool import set_approval_callback

    with suppress(Exception):
        set_approval_callback(callback)


def _track_review_fork(agent: Any, review_agent: Any, *, register: bool) -> None:
    """Add (``register=True``) or remove the fork on the PARENT's tracking slots:
    ``_background_review_agent`` (direct pointer the next live turn interrupts) and
    ``_active_children`` (interrupt() fan-out). Removal is identity-scoped and idempotent; both
    are best-effort for direct test stubs — the prepared run token is the live-turn cancellation
    authority."""
    if review_agent is None:
        return
    if hasattr(agent, "_background_review_agent"):
        with _optional_lock(agent, "_background_review_lock"):
            if register:
                agent._background_review_agent = review_agent
            elif agent._background_review_agent is review_agent:
                agent._background_review_agent = None
    if hasattr(agent, "_active_children"):
        with _optional_lock(agent, "_active_children_lock"):
            if register:
                agent._active_children.append(review_agent)
            else:
                with suppress(ValueError, AttributeError):
                    agent._active_children.remove(review_agent)


def _review_tool_whitelist(
    review_agent: Any, task_cfg: Optional[dict[str, Any]], review_memory: bool = False,
) -> tuple[set, set]:
    """``(whitelist, configured_extra_tools)`` for the review fork — DISPATCH-side only, so the
    advertised ``tools[]`` stays byte-identical to the parent's (prompt-cache parity)."""
    from tools.schemas import get_tool_definitions
    # Gate the built-in memory tool on BOTH the profile's memory flags and the trigger that fired
    # (#105921): a skill-nudge review never gets the memory tool, so an unattended fork cannot
    # act on the memory tool's "consolidate now" hint and delete entries no one reviewed.
    memory_on = review_agent._memory_enabled or review_agent._user_profile_enabled
    review_toolsets = ["memory", "skills"] if memory_on and review_memory else ["skills"]
    whitelist = {t["function"]["name"] for t in get_tool_definitions(enabled_toolsets=review_toolsets, quiet_mode=True)}
    # Read-only file tools: denying read_file/search_files caused a per-review denial storm that
    # starved the loop (read_file also registers the read with the read-before-write guard).
    # Write tools stay denied — autonomous maintenance goes through skill_manage's validation.
    whitelist |= {"read_file", "search_files"}
    # ``extra_tools`` admits named parent tools (e.g. a human-gated proposal tool). The whitelist
    # can only admit, never advertise: a listed tool must already exist in the inherited schema.
    # Read-only file tools are whitelisted too (#61521, #39996): the model naturally reaches for
    # read_file/search_files to inspect a skill before patching it. Denying them caused a per-review denial
    # storm (~142 denials + ~204 read-before-write refusals over 2 days on one deployment) that starved the
    # self-improvement loop — the model never loaded SKILL.md the way the read-before-write guard requires,
    # so almost no patch landed. This is a DISPATCH-side change only: the advertised ``tools[]`` stays
    # byte-identical to the parent's, so prompt-cache parity is untouched. read_file registers the read with
    # the read-before-write guard (tools/builtin/files/tool.py), so a read_file → skill_manage(patch) sequence now
    # succeeds. Write tools (write_file/patch/terminal) stay denied — autonomous maintenance must go through
    # skill_manage's validation, and the deny message below names that substitute so one denial redirects
    # the model instead of a storm.
    # Profile-configured opt-in tools (#44672, salvage #82146 by @BrinShadewater):
    # ``auxiliary.background_review.extra_tools`` admits named parent tools to the review whitelist — e.g. a
    # human-gated proposal tool or a memory-provider write surface. Read from task_cfg (the
    # auxiliary.background_review block already loaded for this spawn) so no extra config I/O happens per
    # review.
    configured_extra_tools: set = set()
    try:
        extra_raw = _background_review_task_config(task_cfg).get("extra_tools", [])
        if isinstance(extra_raw, list):
            configured_extra_tools = {name.strip() for name in extra_raw if isinstance(name, str) and name.strip()}
    except Exception:
        logger.debug("background_review extra_tools parse failed", exc_info=True)
    return whitelist | configured_extra_tools, configured_extra_tools


@dataclass
class _ReviewForkState:
    """Mutable hand-off between the fork phase and the outer worker's error/cleanup paths."""

    review_agent: Any = None
    review_messages: list[dict] = field(default_factory=list)
    review_usage: dict[str, Any] = field(default_factory=dict)
    store: Any = None  # the fork's own reference on the parent's store, for its usage write


def _release_fork_clients(review_agent: Any) -> None:
    """The fork shares the foreground session ID: close() / shutdown_memory_provider() are
    session-bound (close() kills that session's terminal processes), so release only clients."""
    with suppress(Exception):
        review_agent.release_clients()


def release_cache_parity_fork(
    parent_agent: Any, fork: Any, *, task: str, session_id: Optional[str] = None,
) -> dict[str, Any]:
    """Teardown for a one-shot :func:`build_cache_parity_fork` caller (``/btw``, plugin side
    questions): attribute the fork's usage under ``task`` to ``session_id`` (default: the parent's
    current session), then release only its clients (never ``close()``, which tears down the
    shared session's terminal sandbox, browser and file state). Never raises; returns the usage
    snapshot."""
    usage = _snapshot_review_usage(fork)
    _record_review_usage_to_parent(parent_agent, usage, task=task, session_id=session_id)
    _release_fork_clients(fork)
    return usage


def _plugin_skips_skill_review(
    agent: Any, review_agent: Any, routed: bool, review_memory: bool,
) -> bool:
    """``pre_background_review`` plugin hook, fired once per AUTOMATIC review after the fork is
    built and before its first request. ``model``/``provider`` are the fork's resolved runtime
    (after any aux-route fallback to the main model); the fork is built without a fallback chain,
    so they are the only model it can call. No base_url/credentials are passed. A callback returning ``{"action": "skip_skills"}``
    drops skill work: a skill-only review is skipped, a memory/combined review runs memory-only.
    Fails open: a hook error never blocks the review."""
    try:
        from hermes_cli.plugins import invoke_hook
        results = invoke_hook(
            "pre_background_review",
            model=getattr(review_agent, "model", None), provider=getattr(review_agent, "provider", None),
            routed=routed, parent_model=getattr(agent, "model", None),
            parent_provider=getattr(agent, "provider", None), review_memory=review_memory,
            session_id=getattr(agent, "session_id", None), platform=getattr(agent, "platform", None),
        )
    except Exception:
        logger.debug("pre_background_review hook failed; reviewing as configured", exc_info=True)
        return False
    return any(isinstance(r, dict) and r.get("action") == "skip_skills" for r in results or [])


_NATIVE_MEDIA_KINDS = ("image", "audio", "video")


class ReviewMediaUnsupported(ValueError):
    """The review fork's model cannot take a ``/refine`` attachment natively. The fork has no
    vision/transcription tools (its whitelist is skills/memory plus read-only file tools), so a
    path note would reach an agent that cannot look at the file: the caller refuses instead."""


def _media_kind_of(mime: str) -> Optional[str]:
    return next((kind for kind in _NATIVE_MEDIA_KINDS if (mime or "").lower().startswith(f"{kind}/")), None)


def _review_media_modes(provider: str, model: str, api_mode: str, requested_provider: str) -> dict[str, str]:
    """``{kind: "native"|"text"}`` for a review fork on this route — the decision a turn on the same
    route gets (``agent/image_routing.py``, ``agent/media_input.py``). Fails closed to ``text``."""
    modes = dict.fromkeys(_NATIVE_MEDIA_KINDS, "text")
    if api_mode == "codex_app_server":
        return modes
    try:
        from agent.image_routing import decide_image_input_mode
        from agent.media_input import decide_media_input_mode
        from hermes_cli.config import load_config
        cfg = load_config()
        modes["image"] = decide_image_input_mode(provider, model, cfg, requested_provider=requested_provider)
        for kind in ("audio", "video"):
            modes[kind] = decide_media_input_mode(kind, provider, model, cfg, requested_provider=requested_provider,
                                                  api_mode=api_mode)
    except Exception:
        logger.debug("review fork media routing decision failed; treating media as unsupported", exc_info=True)
    return modes


def check_review_media(agent: Any, media: list[tuple[str, str]], task_cfg: Optional[dict[str, Any]] = None) -> None:
    """Raise :class:`ReviewMediaUnsupported` unless the review fork ``agent`` would spawn takes every
    image/audio/video in ``media`` (``(path, mime)`` pairs) natively. Other files stay path notes the
    fork reads with ``read_file``. Resolves the same runtime the fork does (a routed
    ``auxiliary.background_review`` model is the one that must see the evidence)."""
    kinds = sorted({k for _p, mime in media or [] if (k := _media_kind_of(mime))})
    if not kinds:
        return
    rt = _resolve_review_runtime(agent, task_cfg)
    requested = "" if rt.get("routed") else (getattr(agent, "requested_provider", "") or "")
    modes = _review_media_modes(rt.get("provider") or "", rt.get("model") or "", rt.get("api_mode") or "", requested)
    _refuse_missing(rt, kinds, modes)


def _refuse_missing(rt: dict[str, Any], kinds: list[str], modes: dict[str, str]) -> None:
    missing = [kind for kind in kinds if modes[kind] != "native"]
    if missing:
        raise ReviewMediaUnsupported(
            f"the review model {rt.get('provider') or '?'}/{rt.get('model') or '?'} cannot take "
            f"{', '.join(missing)} attachments, and the review fork has no tools to inspect them — "
            "nothing was started; send the files in a normal turn or switch to a model that accepts them")


class ReviewMediaUnavailable(ReviewMediaUnsupported):
    """A ``/refine`` attachment could not be prepared (unreadable, too long, no ffmpeg...). The whole
    review is refused rather than run on part of the evidence, so the client keeps every file."""


_HINT_SENTINEL = "\x00review-media\x00"


class PreparedReviewMedia(list):
    """``/refine`` evidence already turned into native request parts: still the ``(path, mime)`` pairs
    (a list), plus ``parts`` (the non-text parts) and ``hints`` (the text appended to the prompt). Built
    once before the command is acknowledged; the fork sends exactly these parts, so no file is read
    again after the client was told its attachments were used."""

    def __init__(self, pairs, parts, hints):
        super().__init__(pairs)
        self.parts = list(parts)
        self.hints = hints


def _media_arg(media: Any) -> Any:
    """A copy of ``media`` for a thread hand-off that keeps prepared parts (``list()`` would drop them)."""
    if isinstance(media, PreparedReviewMedia):
        return media
    return list(media) if media else media


def _prepare_media_parts(media: list[tuple[str, str]], modes: dict[str, str]) -> PreparedReviewMedia:
    natives = {kind: [p for p, mime in media or [] if _media_kind_of(mime) == kind] for kind in _NATIVE_MEDIA_KINDS}
    if not any(natives.values()):
        return PreparedReviewMedia(media or [], [], "")
    from agent.media_input import build_native_media_parts
    parts, skipped = build_native_media_parts(
        _HINT_SENTINEL, natives["image"], audio_paths=natives["audio"], video_paths=natives["video"],
        video_audio=modes.get("audio") == "native")
    if skipped:
        names = "; ".join(f"{path} ({reason})" for path, reason in skipped)
        raise ReviewMediaUnavailable(
            f"an attachment could not be prepared for the review: {names} — nothing was started; "
            "the files stay attached")
    head = parts[0]["text"] if parts and parts[0].get("type") == "text" else _HINT_SENTINEL
    hints = head[len(_HINT_SENTINEL):] if head.startswith(_HINT_SENTINEL) else f"\n\n{head}"
    return PreparedReviewMedia(media, [part for part in parts[1:]], hints)


def prepare_review_media(agent: Any, media: list[tuple[str, str]],
                         task_cfg: Optional[dict[str, Any]] = None) -> PreparedReviewMedia:
    """Check ``media`` against the review fork's route (:func:`check_review_media`) and build every
    native part now. Raises :class:`ReviewMediaUnsupported` (route) or :class:`ReviewMediaUnavailable`
    (any file skipped) before anything starts; callers acknowledge ``/refine`` only after this returns
    and pass the result as the fork's ``media``."""
    if isinstance(media, PreparedReviewMedia):
        return media
    kinds = sorted({k for _p, mime in media or [] if (k := _media_kind_of(mime))})
    if not kinds:
        return PreparedReviewMedia(media or [], [], "")
    rt = _resolve_review_runtime(agent, task_cfg)
    requested = "" if rt.get("routed") else (getattr(agent, "requested_provider", "") or "")
    modes = _review_media_modes(rt.get("provider") or "", rt.get("model") or "", rt.get("api_mode") or "", requested)
    _refuse_missing(rt, kinds, modes)
    return _prepare_media_parts(list(media), modes)


def _review_user_message(review_agent: Any, text: str, media: Optional[list[tuple[str, str]]]) -> Any:
    """The fork's user message: ``text``, plus native parts for ``/refine`` evidence. ``media`` prepared
    by :func:`prepare_review_media` is sent as built; raw pairs are prepared here on the fork's route
    and a file that cannot be sent fails the review instead of running it on partial evidence."""
    if not isinstance(media, PreparedReviewMedia):
        if not media or not any(_media_kind_of(mime) for _p, mime in media):
            return text
        modes = _review_media_modes(getattr(review_agent, "provider", "") or "", getattr(review_agent, "model", "") or "",
                                    getattr(review_agent, "api_mode", "") or "",
                                    getattr(review_agent, "requested_provider", "") or "")
        media = _prepare_media_parts(list(media), modes)
    if not media.parts:
        return text
    return [{"type": "text", "text": f"{text}{media.hints}"}, *media.parts]


def _run_review_fork(
    agent: Any, messages_snapshot: list[dict], prompt: str, task_cfg: Optional[dict[str, Any]],
    review_run: Optional[_BackgroundReviewRun], st: _ReviewForkState, review_memory: bool = False,
    explicit: bool = False, media: Optional[list[tuple[str, str]]] = None,
) -> None:
    """Fork phase (inside thread-scoped silence): build the fork, run the prompt under the tool
    whitelist, snapshot its messages/usage, release its clients. Partial progress lands on ``st``
    so the caller's error path still sees usage and the fork to clean up. ``explicit`` (/refine)
    keeps the ``background_review`` origin (curator/skill guards still apply) but marks the fork
    attended, so the unattended-only memory delete gate leaves the full operation set available."""
    st.review_agent, _rt, _routed = build_cache_parity_fork(
        agent, task_cfg, max_iterations=_REVIEW_MAX_ITERATIONS)
    st.review_agent._review_attended = explicit
    skip_skills = not explicit and _plugin_skips_skill_review(agent, st.review_agent, _routed, review_memory)
    if skip_skills and not review_memory:
        # Skill-only automatic review vetoed: no provider request is ever made.
        logger.info("Background skill review skipped by a pre_background_review plugin hook (model %s/%s)",
                    getattr(st.review_agent, "provider", None), getattr(st.review_agent, "model", None))
        _release_fork_clients(st.review_agent)
        st.review_agent = None
        finish_background_review_run(agent, review_run)
        return
    if skip_skills:
        prompt = getattr(agent, "_MEMORY_REVIEW_PROMPT", _MEMORY_REVIEW_PROMPT)
    _track_review_fork(agent, st.review_agent, register=True)
    from hermes_cli.plugins import set_thread_tool_whitelist, clear_thread_tool_whitelist
    review_whitelist, configured_extra_tools = _review_tool_whitelist(st.review_agent, task_cfg, review_memory)
    if skip_skills:  # dispatch-side only: the advertised tools[] (and prompt cache) are unchanged
        review_whitelist.discard("skill_manage")
        configured_extra_tools.discard("skill_manage")
    extra_list = ", ".join(sorted(configured_extra_tools))
    # The dispatcher formats {tool_name} later. Configured names must remain literal
    # or a stray brace can raise during denial and the caller will fail open.
    literal_extras = extra_list.replace("{", "{{").replace("}", "}}")
    deny_extra = f" Configured extra tools also allowed: {literal_extras}." if configured_extra_tools else ""
    prompt_extra = f" Exception — these configured tools are also allowed: {extra_list}." if configured_extra_tools else ""
    # Keep the deny/prompt wording in sync with the whitelist: a memory-less review must not
    # tell the model that memory is available, or it will burn iterations on denied calls.
    memory_phrase_deny = " and memory for notes (add only)" if "memory" in review_whitelist else ""
    memory_phrase_prompt = "memory and skill " if "memory" in review_whitelist else "skill "
    if skip_skills:
        memory_phrase_prompt = "memory "
    set_thread_tool_whitelist(
        review_whitelist,
        deny_msg_fmt=(
            "Background review denied non-whitelisted tool: "
            "{tool_name}. Allowed here: skill_view/skills_list/read_file/search_files to read"
            + (", skill_manage(action='patch'|...) to change skills" if "skill_manage" in review_whitelist else "")
            + memory_phrase_deny + "." + deny_extra + " Do not retry {tool_name}."
        ),
    )
    with suppress(Exception):
        from tools.skill_manager_guards import _reset_background_review_read_marks

        _reset_background_review_read_marks()
    try:
        if review_run is None or review_run.begin_request(st.review_agent):
            # Routed -> digest (cache cold anyway); same model -> full snapshot (warm cache reads).
            result = st.review_agent.run_conversation(
                user_message=_review_user_message(st.review_agent, (
                    prompt + "\n\nYou can only call " + memory_phrase_prompt +
                    "management tools. Other tools will be denied "
                    "at runtime — do not attempt them." + prompt_extra
                ), media),
                conversation_history=_digest_history(
                    messages_snapshot,
                    memory_prompt=getattr(agent, "_cached_system_prompt", None) if review_memory else None,
                ) if _routed else messages_snapshot,
            )
            if review_run is not None and isinstance(result, dict) and result.get("completed"):
                review_run.examined = True
    finally:
        clear_thread_tool_whitelist()
        # Attribute usage to the PARENT session. Snapshot BEFORE unregister/close so counters
        # survive teardown, and in this finally so a fork that consumed tokens then raised is
        # still attributed. The recorder never raises.
        if st.review_agent is not None:
            st.review_usage.update(_snapshot_review_usage(st.review_agent))
            _record_review_usage_to_parent(agent, st.review_usage, store=st.store)
        if review_run is not None and st.review_usage.get("api_calls"):
            # It got a model reply and may have written: owing it again could repeat the edit, and a fast
            # conversation would pay for a new partial review every turn.
            review_run.owed_scope = None
        # Publish completion as soon as the provider-capable phase has returned or startup
        # cancellation has fenced it out (unregister + finish are identity-scoped and idempotent).
        _track_review_fork(agent, st.review_agent, register=False)
        finish_background_review_run(agent, review_run)
    st.review_messages = list(getattr(st.review_agent, "_session_messages", []))
    _release_fork_clients(st.review_agent)
    st.review_agent = None


def _publish_review_summary(agent: Any, actions: list[str]) -> None:
    summary = " · ".join(dict.fromkeys(actions))
    agent._safe_print(t("display.review.summary_cli", summary=summary))
    if agent.background_review_callback:
        with suppress(Exception):
            agent.background_review_callback(t("display.review.summary_callback", summary=summary))


def _run_review_in_thread(
    agent: Any, messages_snapshot: list[dict], prompt: str,
    task_cfg: Optional[dict[str, Any]] = None, review_run: Optional[_BackgroundReviewRun] = None,
    review_memory: bool = False, explicit: bool = False, media: Optional[list[tuple[str, str]]] = None,
) -> None:
    """Daemon-thread worker: build the fork, run the prompt, surface the action summary via
    ``agent._safe_print`` / ``background_review_callback``. ``review_run`` (from
    :func:`prepare_background_review_run`) cancelled before the first provider call aborts
    without entering ``run_conversation()``.

    See #84423.
    """
    if review_run is not None and review_run.cancel_requested.is_set():
        finish_background_review_run(agent, review_run)
        return
    _set_thread_approval_callback(_bg_review_auto_deny)
    # A client that can't carry Hermes tool calls back would spawn a fork that cannot write
    # anything. Checked BEFORE the thread-scoped silence so the warning is not swallowed; cheap
    # check first so the normal path never resolves the runtime twice.
    if not _parent_can_emit_tool_calls(agent) and not _resolve_review_runtime(agent, task_cfg).get("routed"):
        logger.warning(
            "Background review skipped: provider %r cannot emit Hermes tool calls, "
            "so the review fork could not write memories or skills. Set "
            "auxiliary.background_review.{provider,model} to route the review to a normal model.",
            getattr(agent, "provider", "?"),
        )
        _set_thread_approval_callback(None)
        return
    st = _ReviewForkState()
    # The gateway's stop may close the parent's handle while the review runs: the fork records its usage through its
    # own reference on the same store, released when the fork finishes.
    with suppress(Exception):
        from agent.agent_init_session import agent_interface
        if (parent_store := agent_interface(agent)) is not None:
            from persistence_assembly import open_persistence
            st.store = open_persistence(parent_store.scope)
    try:
        # Silence stdout/stderr for THIS thread only: a process-global redirect would blank every
        # other thread's console for the whole review.
        # A process-global ``contextlib.redirect_stdout(devnull)`` here would also blank
        # ``sys.stdout``/``sys.stderr`` for every other thread — including a gateway event-loop thread
        # driving a Telegram long-poll — for the full duration of the review (tens of seconds), swallowing
        # their console output (#55769 / #55925). ``thread_scoped_silence`` routes only this thread's writes
        # to devnull and leaves all other threads on the real streams.
        from tools.skills_tool import bind_turn_secret_capture
        with thread_scoped_silence(), bind_turn_secret_capture(_bg_review_skip_secret):
            _run_review_fork(agent, messages_snapshot, prompt, task_cfg, review_run, st, review_memory, explicit,
                             media=media)
        # Muting controls delivery, not the outcome recorded in the completion log.
        mode = str(getattr(agent, "memory_notifications", "on") or "on").lower()
        # A buggy/legacy tool response shape must NOT take down the whole review (the outer
        # except would discard every action the fork DID complete), so coerce to an empty list.
        try:
            # Scan the review agent's messages for successful tool actions and surface a compact summary to
            # the user. Tool messages already present in messages_snapshot must be skipped, since the review
            # agent inherits that history and would otherwise re-surface stale "created"/"updated" messages
            # from the prior conversation as if they just happened (issue #14944). ``_change`` returned as a
            # list instead of a dict, #59437) must NOT take down the whole review with an AttributeError,
            # since the caller's outer except logs only "Background memory/skill review failed" and discards
            # every successful action the fork DID complete before the crash. Coerce an exception into an
            # empty actions list so the partial valid actions from earlier in the messages are returned
            # instead.
            actions = summarize_background_review_actions(
                st.review_messages, messages_snapshot, notification_mode="on" if mode == "off" else mode,
            )
        except Exception as e:
            logger.warning(
                "summarize_background_review_actions returned partial results "
                "after exception (treating as empty); suppressing AttributeError "
                "that previously aborted the entire review (#59437): %s",
                e,
            )
            actions = []
        _log_review_completion(st.review_usage, _classify_review_result(actions))
        if actions and mode != "off":
            _publish_review_summary(agent, actions)
    except Exception as e:
        logger.warning("Background memory/skill review failed: %s", e)
        if st.review_usage:
            _log_review_completion(st.review_usage, "error")
        agent._emit_auxiliary_failure(t("display.review.aux_failure_label"), e)
    finally:
        # Safety net for the exception path (setup failures before the request-phase finally).
        # Both cleanups are identity-scoped and idempotent; re-enter thread-scoped silence so
        # cleanup output stays quiet without blanking other threads.
        _track_review_fork(agent, st.review_agent, register=False)
        finish_background_review_run(agent, review_run)
        if st.review_agent is not None:
            with suppress(Exception), thread_scoped_silence():
                _release_fork_clients(st.review_agent)
        if st.store is not None:
            with suppress(Exception):
                st.store.close()
        # Clear the approval callback so a recycled thread-id doesn't inherit it.
        _set_thread_approval_callback(None)


# (review_memory, review_skills) -> prompt attribute name; skills-only is also the default.
_PROMPT_NAME_BY_SCOPE = {
    (True, True): "_COMBINED_REVIEW_PROMPT", (True, False): "_MEMORY_REVIEW_PROMPT",
    (False, True): "_SKILL_REVIEW_PROMPT", (False, False): "_SKILL_REVIEW_PROMPT",
}


def spawn_background_review_thread(
    agent: Any, messages_snapshot: list[dict], review_memory: bool = False,
    review_skills: bool = False, focus: Optional[str] = None,
    task_cfg: Optional[dict[str, Any]] = None, review_run: Optional[_BackgroundReviewRun] = None,
    explicit: bool = False, media: Optional[list[tuple[str, str]]] = None,
):
    """Return ``(target, prompt)``; the caller builds the ``threading.Thread`` so test patches of
    ``run_agent.threading.Thread`` keep working. ``focus`` (``/refine [instructions]``) is appended
    to the chosen prompt; automatic reviews pass ``None``. ``task_cfg`` is the pre-loaded
    ``auxiliary.background_review`` block; when omitted it is read once here. ``explicit``
    (/refine) propagates to the fork's write origin so user-requested reviews keep the full
    memory operation set. ``media`` (/refine evidence, ``(path, mime)`` pairs) rides the fork's
    request as native parts; callers check it first with :func:`check_review_media`."""
    if task_cfg is None:
        task_cfg = _background_review_task_config()
    # Per-agent overrides (agent._MEMORY_REVIEW_PROMPT etc.) keep working.
    name = _PROMPT_NAME_BY_SCOPE[(review_memory, review_skills)]
    prompt = getattr(agent, name, globals()[name])
    if focus := (focus or "").strip():
        prompt = (
            f"{prompt}\n\nThe user explicitly requested this review with the following "
            f"focus — prioritize it over the general instructions above:\n{focus}"
        )

    def _target() -> None:  # resolves _run_review_in_thread at call time (tests patch it)
        kwargs = {"media": _media_arg(media)} if media else {}  # (tests patch with the historical signature)
        _run_review_in_thread(
            agent, messages_snapshot, prompt, task_cfg=task_cfg, review_run=review_run,
            review_memory=review_memory, explicit=explicit, **kwargs)

    return _target, prompt


__all__ = [
    "_COMBINED_REVIEW_PROMPT",
    "_MEMORY_REVIEW_PROMPT",
    "_SKILL_REVIEW_PROMPT",
    "PreparedReviewMedia",
    "ReviewMediaUnavailable",
    "ReviewMediaUnsupported",
    "build_memory_write_metadata",
    "check_review_media",
    "load_background_review_settings",
    "prepare_review_media",
    "spawn_background_review_thread",
    "summarize_background_review_actions",
]
