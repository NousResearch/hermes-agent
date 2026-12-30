"""Gateway status-line filtering helpers (facade: ``gateway/run.py``'s ``_prepare_gateway_status_message``).

DM-only status lines:
The blocked-overflow warning (context over the compression threshold, compression blocked) tells the reader to
run /new or /compress. In a DM that reader is the owner and can act; in any shared chat (group, supergroup,
forum, channel, thread, guild, ...) those commands are admin-gated and the token counts and block reason leak
internal state to every member (#101003). Only complete, unmodified instances of the emit-site template match,
so similar or user-quoted text is never swallowed.
"""

import re
from typing import Any

from agent.compaction.attempt import RAPID_REFILL_WARNING_TEMPLATE
from agent.compaction.conversation_compression import CONTEXT_OVERFLOW_BLOCKED_WARNING_TEMPLATE

# "" = an unclassified source: keep the warning (the pre-#101003 behaviour) rather than guess it is shared.
_DM_CHAT_TYPES = frozenset({"dm", "private", "direct", ""})
_CANONICAL_COUNT = r"(?:0|[1-9][0-9]{0,2}(?:,[0-9]{3})*)"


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

_DM_ONLY_STATUS_RES = (
    _template_regex(CONTEXT_OVERFLOW_BLOCKED_WARNING_TEMPLATE),
    _template_regex(RAPID_REFILL_WARNING_TEMPLATE),
)


def status_chat_type(source: Any) -> Any:
    """The chat type DM-only statuses are filtered on: a session every participant shares is never a DM,
    even one its adapter keys ``dm`` (a Slack group DM: ``shared_session`` on a ``dm`` source)."""
    return "group" if getattr(source, "shared_session", False) else getattr(source, "chat_type", None)


def _outside_dm(chat_type: Any) -> bool:
    return str(getattr(chat_type, "value", chat_type) or "").strip().lower() not in _DM_CHAT_TYPES


def hold_owner_notices(source: Any) -> bool:
    """True when a turn from ``source`` must leave the home's kept startup notices for a later one (#173348):
    they name CLI commands and local state for the owner, and other people read a shared chat. A bot peer
    is never sent a notice, so claiming one on its turn would lose it."""
    from gateway.bot_peer_notices import automatic_notices_allowed
    return _outside_dm(status_chat_type(source)) or not automatic_notices_allowed(source)


def is_terminal_failure_status(message: Any) -> bool:
    from gateway.warning_notifications import TerminalFailureText
    return isinstance(message, TerminalFailureText)


def hidden_outside_dm(chat_type: Any, message: str) -> bool:
    """True when ``message`` is a DM-only status and ``chat_type`` is not a DM."""
    return _outside_dm(chat_type) and any(pattern.fullmatch(message) for pattern in _DM_ONLY_STATUS_RES)
