"""Session chat message normalization and turn attribution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aiohttp import web


def _session_chat_user_message(body: dict[str, Any], *, param: str = "message") -> tuple[Any, web.Response | None]:
    """Parse and normalize session chat ``message`` / ``input`` like chat completions."""
    from gateway.platforms.api_server import (
        _content_has_visible_payload, _error_response, _multimodal_validation_error,
    )
    from gateway.platforms.api_server_openai_routes import _normalize_with_file_ids

    user_message = body.get("message") or body.get("input")
    if not _content_has_visible_payload(user_message):
        return None, _error_response("Missing 'message' field", 400, code="missing_message")
    try:
        return _normalize_with_file_ids(user_message, allow_audio=True), None
    except ValueError as exc:
        return None, _multimodal_validation_error(exc, param=param)


async def _session_chat_user_message_async(body: dict[str, Any], *, param: str = "message") -> tuple[Any, web.Response | None]:
    """Session-chat message: sync normalize first, then materialize ``__attachment__`` markers.

    ``file_id`` parts normalize to store-backed ``__attachment__`` markers and resolve
    (404 on unknown or cross-profile ids) during materialization here.
    """
    content, err = _session_chat_user_message(body, param=param)
    if err is not None:
        return None, err
    from gateway.platforms.api_server import _multimodal_validation_error
    from gateway.platforms.api_server_attachments import materialize_content
    from gateway.platforms.api_server_files_store import FilesStore
    try:
        return await materialize_content(content, role="user", files_store=FilesStore(), seen={}), None
    except ValueError as exc:
        return None, _multimodal_validation_error(exc, param=param)


def _request_turn_author(body: dict[str, Any]) -> dict[str, Any] | None:
    """Normalized body ``author``, None when absent or null, ValueError when not an object. It only labels memory."""
    raw = body.get("author")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("author must be an object")
    from agent.turn_author import parse_turn_author
    return parse_turn_author(raw)
