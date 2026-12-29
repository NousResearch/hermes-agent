"""Read the text and usage of one iteration-limit summary response."""

from __future__ import annotations

import logging

from agent.transports.chat_completions import is_router_timeout_shim
from agent.dsml_markup import strip_dsml_markup
from agent.message_sanitization import PROVIDER_ERROR_FINISH_REASONS
from agent.turn_usage import publish_job_usage

logger = logging.getLogger(__name__)


def _summary_text(agent, response, **normalize_kwargs) -> str:
    publish_job_usage(agent, getattr(response, "usage", None), final=True)
    if is_router_timeout_shim(response):
        # Router failure in a 200 envelope (#68396): an empty summary takes the retry slot.
        logger.warning("Iteration summary returned a router timeout shim; retrying")
        return ""
    normalized = agent._get_transport().normalize_response(response, **normalize_kwargs)
    if normalized.tool_calls:
        # No summary path executes tool calls; log so a tool-only response that falls into the
        # empty-summary retry is diagnosable.
        logger.warning("Iteration summary emitted tool calls; discarding them")
    if getattr(normalized, "finish_reason", None) in PROVIDER_ERROR_FINISH_REASONS:
        return ""
    return strip_dsml_markup(normalized.content or "").strip()
