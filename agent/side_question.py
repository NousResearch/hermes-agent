"""Context-aware side questions (``/btw``): answer a question ABOUT the conversation without
touching it (no synthetic turns, no role-alternation risk, no prompt-cache invalidation).

Preferred path: a detached cache-parity fork of the live parent ``AIAgent`` replays its
snapshot verbatim against the warm prefix cache (tools denied at dispatch, persistence
detached, usage attributed to the parent). Fallback (no live parent, e.g. gateway evicted
the agent): a rendered transcript through :func:`agent.oneshot.run_oneshot`.
``auxiliary.side_question.provider``/``.model`` route the fork elsewhere with a compact digest.

Side exchanges are remembered per session for the life of the process, so a follow-up
(``/btw and which test covers that?``) is answered with the earlier side exchanges in view —
appended AFTER the replayed snapshot, never spliced into it, so the warm prefix stays intact.
``/btw clear`` forgets them.
"""

import logging
import threading
from collections import OrderedDict
from typing import Any, Callable, Optional

from agent.background_review import _msg_text
from agent.i18n import t
from hermes_constants import hermes_home_key

logger = logging.getLogger(__name__)

# Free-form auxiliary task name (auxiliary.side_question.*), main-model-first.
SIDE_QUESTION_TASK = "side_question"

# Side exchanges as ``(question, answer)``, oldest first, by (profile home, session id): profiles can
# hold the same session id. In memory only: never a transcript row, never state.db.
_MAX_SIDE_SESSIONS = 64
_MAX_SIDE_EXCHANGES = 8
_side_exchanges: OrderedDict[tuple[str, str], list[tuple[str, str]]] = OrderedDict()
_side_lock = threading.Lock()


# Fork path: the model may waste an iteration on a (denied) tool call first.
_FORK_MAX_ITERATIONS = 3

# Fallback one-shot path: per-message and total character budgets.
_PER_MESSAGE_CHAR_CAP = 2000
_TRANSCRIPT_CHAR_BUDGET = 24000

_FORK_PROMPT = (
    "The user asked a quick SIDE question with /btw while the main work continues in the original "
    "session.\nRules:\n- Answer ONLY the side question, using the conversation above as context. Do not continue, "
    "redo, or critique the main task.\n- Do NOT call any tools — they are disabled for this side question. Answer "
    "directly in text.\n- If the conversation does not contain enough information to answer, say so plainly instead "
    "of guessing.\n- Be concise and direct."
)

_ONESHOT_INSTRUCTIONS = (
    "You are the same AI assistant that is currently working inside the conversation transcribed below. The user "
    "has asked a quick SIDE question with /btw while the main work continues.\nRules:\n- Answer ONLY the side "
    "question. Do not continue, redo, or critique the main task.\n- Use the transcript as your primary context; it "
    "is a snapshot and may not include the very latest activity.\n- If the transcript does not contain enough "
    "information to answer, say so plainly instead of guessing.\n- Be concise and direct."
)

def side_memory(session_id: Optional[str]) -> list[tuple[str, str]]:
    """This profile's live memory of ``session_id``: the pairs, oldest first. A question holds the
    list it started with; ``clear`` (or eviction) drops that list, so a late answer goes nowhere."""
    if not session_id:
        return []
    key = (hermes_home_key(), session_id)
    with _side_lock:
        entries = _side_exchanges.setdefault(key, [])
        _side_exchanges.move_to_end(key)
        while len(_side_exchanges) > _MAX_SIDE_SESSIONS:
            _side_exchanges.popitem(last=False)
        return entries


def record_side_exchange(entries: list[tuple[str, str]], question: str, answer: str) -> None:
    """Remember one exchange; the oldest go once a session passes the count or character budget
    (the newest always stays)."""
    if not answer:
        return
    with _side_lock:
        entries.append((question, answer))
        while len(entries) > _MAX_SIDE_EXCHANGES or (
                len(entries) > 1 and sum(len(q) + len(a) for q, a in entries) > _TRANSCRIPT_CHAR_BUDGET):
            entries.pop(0)


def clear_side_exchanges(session_id: Optional[str], home: Optional[str] = None) -> None:
    with _side_lock:
        _side_exchanges.pop((hermes_home_key(home), session_id or ""), None)


class _ForkFailed(RuntimeError):
    """The fork's turn failed; the message is the failure text the user is shown."""


def _prior_as_messages(prior: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """Earlier exchanges as plain turns. The rules are not in them: they ride on every new question,
    so no eviction or fallback answer can leave a fork without them."""
    return [turn for question, answer in prior for turn in (
        {"role": "user", "content": f"Side question: {question}"}, {"role": "assistant", "content": answer})]


def _prior_as_text(prior: list[tuple[str, str]]) -> str:
    if not prior:
        return ""
    lines = ["Earlier side questions in this session (already answered; the new one may follow up on them):"]
    lines += [f"Q: {question}\nA: {answer}" for question, answer in prior]
    return "\n".join(lines) + "\n\n"


_ROLE_LABELS = {"user": "USER", "assistant": "ASSISTANT", "tool": "TOOL RESULT"}


def trim_snapshot_for_fork(history: Optional[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Drop trailing messages until the snapshot ends with a completed assistant text.

    A mid-turn tail (unresolved ``tool_calls``, tool result, in-flight user message) breaks
    role alternation on strict providers; trimming only the TAIL keeps the warm prefix cache.
    """
    msgs = list(history or [])
    while msgs:
        last = msgs[-1]
        if isinstance(last, dict) and last.get("role") == "assistant" and not last.get("tool_calls"):
            break
        msgs.pop()
    return msgs


def render_history_for_side_question(history: Optional[list[dict[str, Any]]], char_budget: int = _TRANSCRIPT_CHAR_BUDGET) -> str:
    """Plain-text transcript for the fallback path: newest-biased fit to ``char_budget``,
    tool calls summarized by name, tool results truncated, system prompt skipped."""
    lines: list[str] = []
    for msg in history or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        text = _msg_text(msg)
        if role == "assistant" and msg.get("tool_calls"):
            names = [(tc.get("function") or {}).get("name", "?") for tc in msg["tool_calls"] if isinstance(tc, dict)]
            lines.append(f"ASSISTANT [called tools: {', '.join(names)}]")
        label = _ROLE_LABELS.get(role)
        if label and text:
            lines.append(f"{label}: {text[:_PER_MESSAGE_CHAR_CAP]}")

    kept: list[str] = []
    used = 0
    for line in reversed(lines):
        if used + len(line) + 1 > char_budget and kept:
            break
        kept.append(line)
        used += len(line) + 1
    if not kept:
        return "(no prior conversation)"
    prefix = "[...older conversation omitted...]\n" if len(kept) < len(lines) else ""
    return prefix + "\n".join(reversed(kept))


def _side_question_task_config() -> dict[str, Any]:
    """Return ``auxiliary.side_question`` from config (or ``{}``)."""
    try:
        from hermes_cli.config import load_config_readonly
        aux = load_config_readonly().get("auxiliary")
    except Exception:
        return {}
    task = aux.get(SIDE_QUESTION_TASK) if isinstance(aux, dict) else None
    return task if isinstance(task, dict) else {}


def _question_message(fork, prompt: str, paths: list[str]) -> Any:
    """Keep native media on capable routes. For text routes describe only admitted images,
    using the session's existing vision access, never a model-supplied path or URL."""
    from agent.media_input import split_media_paths
    from tui_gateway.side_attachments import side_run_message

    images, audio, video = split_media_paths(paths)
    # Route stills separately: a video frame is also an image_url and cannot prove a still arrived.
    stills = []
    notes = []
    for path in images:
        routed = side_run_message(fork, prompt, [path])
        parts = [p for p in routed if p.get("type") == "image_url"] if isinstance(routed, list) else []
        if parts:
            stills.extend(parts)
        elif "vision_analyze" in getattr(fork, "valid_tool_names", ()):
            description = fork._describe_image_for_anthropic_fallback(path, "user")
            notes.append(description.partition("\n[If you need a closer look,")[0])
        else:
            notes.append(f"[Image at {path} is not visible on this route. Do not infer its contents.]")
    message = side_run_message(fork, "\n\n".join([*notes, prompt]), [*audio, *video])
    if not stills:
        return message
    parts = message if isinstance(message, list) else [{"type": "text", "text": message}]
    return [parts[0], *stills, *parts[1:]]


def _answer_via_fork(parent_agent: Any, question: str, history: Optional[list[dict[str, Any]]],
                     on_fork: Optional[Callable[[Any], None]] = None,
                     attachments: Optional[list[str]] = None,
                     prior: Optional[list[tuple[str, str]]] = None) -> str:
    """Answer via a cache-parity fork of ``parent_agent`` on the calling thread.

    An empty thread-scoped tool whitelist denies every tool call at dispatch: ``tools[]``
    stays byte-identical for cache parity, but the side question can never mutate anything.
    ``on_fork(fork)`` publishes the built fork so an owner can interrupt it, and
    ``on_fork(None)`` follows its teardown.

    Earlier side exchanges (``prior``) are appended after the snapshot as plain user/assistant
    turns: the snapshot prefix stays verbatim and alternation holds.

    Attachments are evidence, never permission to call tools. Only the admitted files can be
    described by the fixed preprocessing step; the fork cannot choose an image path or URL.
    """
    from agent.background_review import _digest_history, build_cache_parity_fork, release_cache_parity_fork
    from hermes_cli.plugins import clear_thread_tool_whitelist, set_thread_tool_whitelist

    files = list(attachments or ())
    fork, _rt, routed = build_cache_parity_fork(parent_agent, _side_question_task_config(),
                                                max_iterations=_FORK_MAX_ITERATIONS,
                                                write_origin="side_question")
    if on_fork is not None:
        on_fork(fork)
    try:
        prompt = f"{_FORK_PROMPT}\n\nSide question: {question}"
        set_thread_tool_whitelist(set(), deny_msg_fmt=(
            "Side question (/btw) denied tool call: {tool_name}. "
            "Tools are disabled here — answer directly from the conversation context."))
        message = _question_message(fork, prompt, files) if files else prompt
        snapshot = trim_snapshot_for_fork(history)
        replay = (_digest_history(snapshot) if routed else snapshot) + _prior_as_messages(prior or [])
        result = fork.run_conversation(user_message=message, conversation_history=replay)
        answer = (result or {}).get("final_response", "") or ""
        if not answer and result and result.get("error"):
            raise RuntimeError(str(result["error"]))
        if answer and (result.get("failed") or result.get("partial") or result.get("interrupted")):
            raise _ForkFailed(answer.strip())
        return answer.strip()
    finally:
        clear_thread_tool_whitelist()
        release_cache_parity_fork(parent_agent, fork, task=SIDE_QUESTION_TASK)
        if on_fork is not None:
            on_fork(None)


def _answer_via_oneshot(question: str, history: Optional[list[dict[str, Any]]],
                        prior: Optional[list[tuple[str, str]]] = None, **run_kwargs: Any) -> str:
    """Fallback: answer from a rendered transcript digest in one aux call."""
    from agent.oneshot import run_oneshot

    user_input = (
        f"Conversation transcript (snapshot):\n-----\n{render_history_for_side_question(history)}\n-----\n\n"
        f"{_prior_as_text(prior or [])}"
        f"Side question: {question}"
    )
    return run_oneshot(instructions=_ONESHOT_INSTRUCTIONS, user_input=user_input, task=SIDE_QUESTION_TASK, **run_kwargs)


def answer_side_question(
    question: str, history: Optional[list[dict[str, Any]]], *, parent_agent: Any = None,
    main_runtime: Optional[dict[str, Any]] = None, max_tokens: int = 2048, temperature: Optional[float] = 0.3,
    timeout: float = 180.0, on_fork: Optional[Callable[[Any], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None, attachments: Optional[list[str]] = None,
    memory: Optional[list[tuple[str, str]]] = None,
) -> str:
    """Fork when ``parent_agent`` is live, else (or on empty answer / failure) the one-shot
    digest. Raises on failure — callers surface the error on their own UI.

    ``on_fork`` receives the fork once built (and ``None`` after its teardown) so the caller can
    interrupt it; ``should_stop()`` true after the fork skips the one-shot fallback.
    ``attachments`` are verified local media paths the caller already admitted.

    Earlier side exchanges of ``main_runtime["session_id"]`` are in view for follow-ups and the new
    one is remembered on success; ``clear`` as the whole question forgets them instead. ``memory`` is
    the session's :func:`side_memory`, from a caller with slow setup to do before this call."""
    question = (question or "").strip()
    if not question:
        raise ValueError("answer_side_question requires a non-empty question")

    session_id = (main_runtime or {}).get("session_id")
    if question.lower() == "clear" and not attachments:
        clear_side_exchanges(session_id)
        return t("gateway.btw.cleared")
    if memory is None:
        memory = side_memory(session_id)
    with _side_lock:
        prior = list(memory)

    answer = ""
    if parent_agent is not None:
        try:
            extra: dict[str, Any] = {"attachments": list(attachments)} if attachments else {}
            if prior:
                extra["prior"] = prior
            answer = (_answer_via_fork(parent_agent, question, history, on_fork, **extra) if on_fork is not None
                      else _answer_via_fork(parent_agent, question, history, **extra))
            if not answer:
                logger.warning("/btw fork returned an empty answer; falling back to one-shot")
        except _ForkFailed as failed:
            return str(failed)  # shown, never remembered as an answer
        except Exception:
            logger.warning("/btw cache-parity fork failed; falling back to one-shot", exc_info=True)
    if not answer:
        if should_stop is not None and should_stop():
            raise RuntimeError("side question stopped")
        if attachments:
            raise RuntimeError("The side question could not read the attachments. Retry with a media-capable model.")
        answer = _answer_via_oneshot(question, history, prior, main_runtime=main_runtime, max_tokens=max_tokens,
                                     temperature=temperature, timeout=timeout)
    if should_stop is None or not should_stop():
        record_side_exchange(memory, question, (answer or "").strip())
    return answer
