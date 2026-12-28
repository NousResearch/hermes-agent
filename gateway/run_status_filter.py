"""Gateway status-line filtering helpers (facade: ``gateway/run.py``'s ``_prepare_gateway_status_message``).

DM-only status lines:
The blocked-overflow warning (context over the compression threshold, compression blocked) tells the reader to
run /new or /compress. In a DM that reader is the owner and can act; in any shared chat (group, supergroup,
forum, channel, thread, guild, ...) those commands are admin-gated and the token counts and block reason leak
internal state to every member (#101003). Only complete, unmodified instances of the emit-site template match,
so similar or user-quoted text is never swallowed.

Compression status regexes (``_TELEGRAM_NOISY_STATUS_RE``, ``_COMPRESSION_PROGRESS_STATUS_RE``) and the DM-only
warning patterns are built from emit-site template constants that live in ``agent.conversation_compression``.
Importing that module drags in its graph (auxiliary_client -> codex_runtime -> display -> tools.results), which
is on the gateway cold-start path while these patterns are only consulted when a status line is filtered, so
both regexes and the templates are materialised on first use (``LazyRegex``).
"""

import re
from typing import Any, Callable

# "" = an unclassified source: keep the warning (the pre-#101003 behaviour) rather than guess it is shared.
_DM_CHAT_TYPES = frozenset({"dm", "private", "direct", ""})
_CANONICAL_COUNT = r"(?:0|[1-9][0-9]{0,2}(?:,[0-9]{3})*)"


class LazyRegex:
    """Compile-on-first-use stand-in for ``re.Pattern``.

    The builder runs on the first match call; every other attribute (``pattern``, ``flags``, ``finditer``, ...)
    is delegated to the compiled pattern. No lock: a racing first call compiles twice, which is harmless.
    """

    __slots__ = ("_build", "_compiled")

    def __init__(self, build: Callable[[], re.Pattern]) -> None:
        self._build = build
        self._compiled = None

    def _pattern(self) -> re.Pattern:
        compiled = self._compiled
        if compiled is None:
            compiled = self._compiled = self._build()
        return compiled

    def search(self, *args: Any, **kwargs: Any) -> Any:
        return self._pattern().search(*args, **kwargs)

    def match(self, *args: Any, **kwargs: Any) -> Any:
        return self._pattern().match(*args, **kwargs)

    def fullmatch(self, *args: Any, **kwargs: Any) -> Any:
        return self._pattern().fullmatch(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        # Guard the slots so an uninitialised instance (copy/pickle protocols) raises AttributeError
        # instead of recursing through __getattr__ forever.
        if name in LazyRegex.__slots__:
            raise AttributeError(name)
        return getattr(self._pattern(), name)


def _status_template_to_regex(template: str) -> str:
    """Compile a compression status template constant into a regex source.

    Literal text is escaped verbatim (wording drift can't diverge from the matcher); ``{field}`` -> numeric."""
    parts = re.split(r"\{[^{}]*\}", template)
    return r"[\d,]+".join(re.escape(part) for part in parts)


def _template_regex(template: str) -> re.Pattern[str]:
    """Full-match regex for one emit-site template: literal text escaped, counts canonical, reason free-form."""
    fields = {
        "{tokens:,}": _CANONICAL_COUNT, "{threshold:,}": _CANONICAL_COUNT, "{reason}": r"[\s\S]+?",
        "{strikes}": _CANONICAL_COUNT, "{floor:,}": _CANONICAL_COUNT, "{calls}": _CANONICAL_COUNT,
    }
    pattern = "(" + "|".join(re.escape(k) for k in fields) + ")"
    return re.compile("".join(fields.get(part) or re.escape(part) for part in re.split(pattern, template)))


# The empty-response ladder's buffered lines (agent/turn_empty_response.py), flushed when the turn ends
# empty: its final reply explains that, and "switching to fallback..." would otherwise be the chat's last
# status even though the switch failed. Chat surfaces drop them like the retry counter.
EMPTY_LADDER_STATUS_PATTERN = (
    r"model\s+returning\s+empty\s+responses\s+[—-]+\s+switching\s+to\s+fallback"
    r"|repeatedly\s+returning\s+empty\s+content\s+[—-]+\s+skipping\s+further\s+retries"
)


def _build_telegram_noisy_status_re() -> re.Pattern[str]:
    """Transient/auxiliary status that should stay in logs, not gateway chats."""
    from agent.conversation_compression import (
        COMPACTION_DONE_STATUS, COMPACTION_HEARTBEAT_STATUS, COMPACTION_STATUS,
        COMPRESSION_REFUSED_WOULD_GROW_WARNING,
    )

    return re.compile(
        r"("  # transient/auxiliary status that should stay in logs, not gateway chats
        r"auxiliary\s+.+\s+failed"
        r"|compression\s+summary\s+failed"
        r"|fallback\s+context\s+marker"
        r"|configured\s+compression\s+model\s+.+\s+failed"
        r"|no\s+auxiliary\s+llm\s+provider\s+configured"
        r"|auto-lowered\s+compression\s+threshold"
        # the auto-lower notice was reworded to "Auto-lowered this session's threshold..." — cover both.
        # See #69332.
        r"|auto-lowered\s+(?:this\s+)?session'?s?\s+threshold"
        r"|configured\s+auxiliary\s+compression\s+provider\s+.+\s+unavailable"
        r"|skipping\s+concurrent\s+compression"
        rf"|{re.escape(COMPACTION_STATUS)}"
        rf"|{re.escape(COMPACTION_HEARTBEAT_STATUS)}"
        r"|resumed\s+after\s+\d+s\s+idle\s+[—-]\s+compacting"
        r"|preflight\s+compression"
        r"|pre[- ]api\s+compression"
        # Retry chatter via _emit_status; ", retrying"/"— compressing" anchors exclude manual /compress feedback.
        r"|context\s+too\s+large\s+\(~[\d,]+\s+tokens\)\s+[—-]+\s+compressing"
        r"|compressed\s+\d[\d,]*\s+(?:→|->)\s+\d[\d,]*\s+messages,\s+retrying"
        r"|compressed\s+~[\d,]+\s+(?:→|->)\s+~[\d,]+\s+tokens,\s+retrying"
        r"|context\s+reduced\s+to\s+[\d,]+\s+tokens\s+\(was\s+[\d,]+\),\s+retrying"
        r"|session\s+compressed\s+\d+\s+times"
        r"|rate\s+limited\.\s+waiting\s+\d"
        rf"|retrying(?:\s+\(\d+/\d+\))?\s+in\s+\d|{EMPTY_LADDER_STATUS_PATTERN}"  # + counted '(1/3) in 6s'
        r"|max\s+retries\s+\(\d+\).*(?:trying\s+fallback|exhausted|invalid\s+responses)"
        r"|stream\s+(?:drop|drop\s+mid\s+tool-call).+retry\s+\d"
        r"|stale\s+connections\s+from\s+a\s+previous\s+provider\s+issue"
        rf"|{re.escape(COMPACTION_DONE_STATUS)}|{re.escape(COMPRESSION_REFUSED_WOULD_GROW_WARNING)}"
        r")",
        re.IGNORECASE | re.DOTALL)


# ROUTINE compression progress statuses, derived from the SAME template constants the emit sites format.
# Used ONLY by the opt-in ``compression.progress_notices`` gate (#52995) to decide which of the noisy
# statuses matched by _TELEGRAM_NOISY_STATUS_RE are compression progress (deliverable when the user opted
# in) versus unrelated aux/retry chatter (always suppressed on chat surfaces). Failure notices and manual
# /compress feedback never match _TELEGRAM_NOISY_STATUS_RE in the first place, so they are unaffected by
# this gate.
def _build_compression_progress_status_re() -> re.Pattern[str]:
    from agent.conversation_compression import (
        COMPACTION_DONE_STATUS, COMPACTION_HEARTBEAT_STATUS, COMPACTION_STATUS,
        COMPRESSION_RETRY_CONTEXT_REDUCED_STATUS_TEMPLATE, COMPRESSION_RETRY_MESSAGES_STATUS_TEMPLATE,
        COMPRESSION_RETRY_TOKENS_STATUS_TEMPLATE, COMPRESSION_RETRY_TOO_LARGE_STATUS_TEMPLATE,
        IDLE_COMPACTION_STATUS_TEMPLATE, PRE_API_COMPRESSION_STATUS_TEMPLATE, PREFLIGHT_COMPRESSION_STATUS_TEMPLATE,
    )

    return re.compile(
        "|".join(
            _status_template_to_regex(_template)
            for _template in (
                COMPACTION_STATUS, COMPACTION_HEARTBEAT_STATUS, COMPACTION_DONE_STATUS,
                PRE_API_COMPRESSION_STATUS_TEMPLATE, PREFLIGHT_COMPRESSION_STATUS_TEMPLATE,
                IDLE_COMPACTION_STATUS_TEMPLATE, COMPRESSION_RETRY_TOO_LARGE_STATUS_TEMPLATE,
                COMPRESSION_RETRY_MESSAGES_STATUS_TEMPLATE, COMPRESSION_RETRY_TOKENS_STATUS_TEMPLATE,
                COMPRESSION_RETRY_CONTEXT_REDUCED_STATUS_TEMPLATE)),
        re.IGNORECASE)


_TELEGRAM_NOISY_STATUS_RE = LazyRegex(_build_telegram_noisy_status_re)
_COMPRESSION_PROGRESS_STATUS_RE = LazyRegex(_build_compression_progress_status_re)


def _dm_only_status_res() -> tuple:
    """Compiled DM-only warning patterns; the templates import is deferred until a status is filtered."""
    from agent.compaction.attempt import RAPID_REFILL_WARNING_TEMPLATE
    from agent.conversation_compression import CONTEXT_OVERFLOW_BLOCKED_WARNING_TEMPLATE

    return (
        _template_regex(CONTEXT_OVERFLOW_BLOCKED_WARNING_TEMPLATE),
        _template_regex(RAPID_REFILL_WARNING_TEMPLATE),
    )


def status_chat_type(source: Any) -> Any:
    """The chat type DM-only statuses are filtered on: a session every participant shares is never a DM,
    even one its adapter keys ``dm`` (a Slack group DM: ``shared_session`` on a ``dm`` source)."""
    return "group" if getattr(source, "shared_session", False) else getattr(source, "chat_type", None)


def is_terminal_failure_status(message: Any) -> bool:
    from gateway.warning_notifications import TerminalFailureText
    return isinstance(message, TerminalFailureText)


def hidden_outside_dm(chat_type: Any, message: str) -> bool:
    """True when ``message`` is a DM-only status and ``chat_type`` is not a DM."""
    kind = str(getattr(chat_type, "value", chat_type) or "").strip().lower()
    if kind in _DM_CHAT_TYPES:
        return False
    return any(pattern.fullmatch(message) for pattern in _dm_only_status_res())
