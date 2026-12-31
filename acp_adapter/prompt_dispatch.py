"""Keep one malformed ``session/prompt`` block from rejecting the whole turn (#181008).

``acp`` validates request params with the generated strict schema *before* the agent sees them and
maps any failure to ``-32602 Invalid params`` for the entire request, so an attachment a lenient
client sent without ``ResourceLink.name`` (Open Design 0.27.4 sends ``{"type": "resource_link",
"uri": ...}``) ended the run ``AGENT_EXECUTION_FAILED`` / non-retryable instead of answering.

The hook below sits on the live connection's dispatcher and retries one ``session/prompt`` whose
strict validation failed, with the blocks the adapter can still read repaired and the rest degraded
to a text note (``acp_adapter.content`` turns a ``resource_link`` into a text note by itself when
its file cannot be read). A request whose own envelope is wrong — no ``sessionId``, ``prompt`` not
a list — is retried unchanged and so still raises ``-32602``, as does every other RPC.
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import TypeAdapter, ValidationError

from acp.meta import AGENT_METHODS
from acp.schema import (
    AudioContentBlock,
    EmbeddedResourceContentBlock,
    ImageContentBlock,
    ResourceContentBlock,
    TextContentBlock,
)

logger = logging.getLogger(__name__)

_PROMPT_METHOD = AGENT_METHODS["session_prompt"]
_ContentBlock = TypeAdapter(
    TextContentBlock | ImageContentBlock | AudioContentBlock | ResourceContentBlock
    | EmbeddedResourceContentBlock
)


def _omitted_note(block: Any) -> dict[str, str]:
    """Text block standing in for a prompt block the SDK's schema rejects."""
    kind = block.get("type") if isinstance(block, dict) else None
    label = f"type={kind}" if isinstance(kind, str) else type(block).__name__
    return {"type": "text", "text": f"[Unsupported ACP content block omitted: {label}]"}


def _repair_block(block: dict[str, Any]) -> dict[str, Any]:
    # ``name`` is required by the schema, but clients omit it; content.py derives the display name
    # from the URI when it is blank, exactly as for a client that sent no name at all.
    if block.get("type") == "resource_link" and not isinstance(block.get("name"), str):
        return {**block, "name": ""}
    return block


def _coerce_block(block: Any) -> Any:
    """``block`` repaired, a text note when it cannot be read, or ``block`` itself when valid."""
    if not isinstance(block, dict):
        return _omitted_note(block)
    repaired = _repair_block(block)
    try:
        _ContentBlock.validate_python(repaired)
    except ValidationError as exc:
        # Metadata only: the block can carry base64 image/audio data or private file paths.
        invalid = sorted({str(err["loc"][0]) for err in exc.errors() if err.get("loc")})
        logger.warning("ACP prompt content block omitted (malformed or unsupported): type=%r keys=%s invalid=%s",
                       str(block.get("type", ""))[:64], sorted(map(str, block)), invalid)
        return _omitted_note(block)
    return repaired


def coerce_prompt_params(params: Any) -> Any:
    """``params`` with unparseable prompt blocks degraded to text notes.

    Returns ``params`` itself (so a caller can tell nothing was repaired) unless a block changed.
    """
    if not isinstance(params, dict):
        return params
    prompt = params.get("prompt")
    if not isinstance(prompt, list):
        return params
    coerced: list[Any] | None = None
    for index, block in enumerate(prompt):
        repaired = _coerce_block(block)
        if repaired is not block:
            if coerced is None:
                coerced = list(prompt)
            coerced[index] = repaired
    return params if coerced is None else {**params, "prompt": coerced}


class LenientPromptDispatch:
    """The connection's handler, with one lenient retry for ``session/prompt``.

    Valid requests take the SDK's unchanged path; only a prompt the strict schema rejected is
    dispatched again with its blocks coerced (and still raises when the request is malformed)."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler

    async def __call__(self, method: Any, params: Any, is_notification: bool) -> Any:
        if is_notification or method != _PROMPT_METHOD:
            return await self._handler(method, params, is_notification)
        try:
            return await self._handler(method, params, is_notification)
        except ValidationError:
            coerced = coerce_prompt_params(params)
            if coerced is params:
                raise
            return await self._handler(method, coerced, is_notification)


def install_lenient_prompt_dispatch(connection: Any) -> None:
    """Wrap the live ``acp`` connection's handler (a test double without one is left alone)."""
    handler = getattr(connection, "_handler", None)
    if callable(handler) and not isinstance(handler, LenientPromptDispatch):
        connection._handler = LenientPromptDispatch(handler)
