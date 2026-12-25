"""Gateway status-line filtering helpers (facade: ``gateway/run.py``'s ``_prepare_gateway_status_message``).

DM-only status lines:
The blocked-overflow warning (context over the compression threshold, compression blocked) tells the reader to
run /new or /compress. In a DM that reader is the owner and can act; in any shared chat (group, supergroup,
forum, channel, thread, guild, ...) those commands are admin-gated and the token counts and block reason leak
internal state to every member (#101003). Only complete, unmodified instances of the emit-site template match,
so similar or user-quoted text is never swallowed.
"""

from collections.abc import Callable
from contextlib import suppress
import re
from typing import Any, Optional

from agent.context_compressor_refill import RAPID_REFILL_WARNING_TEMPLATE
from agent.conversation_compression import CONTEXT_OVERFLOW_BLOCKED_WARNING_TEMPLATE
from agent.i18n import t
from agent.session_activity import format_iteration_progress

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


def is_terminal_failure_status(message: Any) -> bool:
    from gateway.warning_notifications import TerminalFailureText
    return isinstance(message, TerminalFailureText)


def hidden_outside_dm(chat_type: Any, message: str) -> bool:
    """True when ``message`` is a DM-only status and ``chat_type`` is not a DM."""
    kind = str(getattr(chat_type, "value", chat_type) or "").strip().lower()
    if kind in _DM_CHAT_TYPES:
        return False
    return any(pattern.fullmatch(message) for pattern in _DM_ONLY_STATUS_RES)


_INTERNAL_ACTIVITY_PROVENANCES = frozenset({
    "agent.compression",
    "agent.compression_timeout",
    "agent.compression_cooldown",
    "agent.compression_turnhold",
})


def _is_internal_activity_provenance(prov: Any) -> bool:
    """Return True if the activity provenance marks internal maintenance (e.g. compression).

    Internal maintenance tasks (context compression, rotation, timeouts) must not
    leak diagnostic descriptions into user-facing heartbeat notifications.
    """
    if not prov:
        return False
    val = getattr(prov, "value", prov)
    if not isinstance(val, str):
        val = str(val)
    val = val.strip().lower()
    return val in _INTERNAL_ACTIVITY_PROVENANCES or val.startswith("agent.compression")


def _heartbeat_status_detail(activity: Any, *, want_iteration_detail: bool) -> str:
    """Format the optional `` — iter, action`` suffix for a working heartbeat.

    Active ``current_tool`` wins; otherwise ``last_activity_desc`` is included only
    when its provenance is user-facing (internal ``agent.compression*`` provenances
    are suppressed).
    """
    if not activity:
        return ""
    with suppress(Exception):
        parts = []
        if want_iteration_detail:
            parts.append(
                format_iteration_progress(activity["api_call_count"], activity["max_iterations"])
            )
        action = activity.get("current_tool")
        if not action:
            prov = activity.get("last_activity_provenance") or activity.get("provenance")
            if not _is_internal_activity_provenance(prov):
                action = activity.get("last_activity_desc")
        if action:
            parts.append(str(action))
        if parts:
            return " — " + ", ".join(parts)
    return ""


def prepare_heartbeat_status_text(
    disp: Any,
    source: Any,
    activity: Any,
    *,
    elapsed_mins: int,
    long_running_mode: str,
    prepare_status_message: Callable[..., Optional[str]],
) -> Optional[str]:
    """Build and sanitize the periodic working-heartbeat message, falling back to the
    terse liveness line when noisy detail (e.g. compression wording under unknown
    provenance) is filtered out.
    """
    want_iter = bool(
        disp.resolve_display_setting(disp.user_config, disp.platform_key, "busy_ack_detail", True)
    )
    detail = _heartbeat_status_detail(activity, want_iteration_detail=want_iter)
    terse_text = (
        disp._generic_status_phrase("status")
        if long_running_mode == "generic"
        else t("gateway.progress.working_heartbeat", minutes=elapsed_mins, detail="")
    )
    raw_text = (
        terse_text
        if long_running_mode == "generic" or not detail
        else t("gateway.progress.working_heartbeat", minutes=elapsed_mins, detail=detail)
    )
    chat_type = status_chat_type(source)
    prepared = prepare_status_message(source.platform, "heartbeat", raw_text, chat_type)
    if not prepared and raw_text != terse_text:
        prepared = prepare_status_message(source.platform, "heartbeat", terse_text, chat_type)
    return prepared
