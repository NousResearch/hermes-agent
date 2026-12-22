"""Slack Web API wire helpers for the out-of-process sender (``adapter._standalone_send``).

Kept out of the adapter module: response normalization, the ``chat.postMessage`` refusal rule, and
the raw post/upload calls. The adapter re-exports every name, so ``adapter.<name>`` keeps working.
"""

import os
from copy import copy
from typing import Any, Optional

from gateway.platforms._shared import send_error


def _slack_response_payload(response: Any) -> dict[str, Any]:
    """Return a Slack Web API response as a plain dict (``{}`` for unknown shapes).
    ``SlackResponse`` is mapping-like but not a ``dict``, so an ``isinstance(resp, dict)`` gate is
    always False at runtime and silently degrades results; normalize here instead."""
    if isinstance(response, dict):
        return response
    data = getattr(response, "data", None)
    return data if isinstance(data, dict) else {}


# "Wrong workspace token for this channel" errors: worth retrying with the next token.
_WRONG_WORKSPACE_TOKEN_ERRORS = frozenset(
    {
        "invalid_auth", "not_authed", "token_revoked", "account_inactive", "not_in_channel",
        "channel_not_found"})


# Other definite ``chat.postMessage`` refusals: Slack posted nothing, but another workspace token
# would not help, so these never drive the token fallback above.
_DEFINITE_REFUSAL_ERRORS = frozenset(
    {
        "ratelimited", "rate_limited", "is_archived", "restricted_action",
        "restricted_action_read_only_channel", "restricted_action_thread_only_channel",
        "restricted_action_non_threadable_channel"})


def _post_refused(answer: Any) -> bool:
    """A ``chat.postMessage`` answer (or a ``SlackApiError`` carrying one) that refused outright:
    a wrong-workspace token or channel, a rate limit (HTTP 429, whatever its body), an archived
    channel or a posting restriction. Slack posted nothing. Any other failure (``internal_error``,
    ``fatal_error``, no error code) may have acted before failing, so it does not qualify."""
    response = getattr(answer, "response", answer)
    if getattr(response, "status_code", None) == 429:
        return True
    payload = _slack_response_payload(response)
    return payload.get("ok") is False and payload.get("error") in (
        _WRONG_WORKSPACE_TOKEN_ERRORS | _DEFINITE_REFUSAL_ERRORS)


async def _slack_json_post(session, token: str, method: str, payload: dict, req_kw: dict) -> dict:
    """POST ``payload`` to ``https://slack.com/api/<method>`` with a bearer token; JSON body.
    An HTTP 429 is Slack's rate limit refusing the call before acting; its body need not be JSON."""
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    async with session.post(
        f"https://slack.com/api/{method}", headers=headers, json=payload, **req_kw) as resp:
        if getattr(resp, "status", None) == 429:
            return {"ok": False, "error": "ratelimited"}
        return await resp.json()


def _standalone_post_kwargs(
    chat_id: str, text: Any, unfurl_kwargs: dict[str, Any], thread_id: Optional[str]
) -> dict[str, Any]:
    """``chat.postMessage`` kwargs for the standalone senders (key order is the wire order)."""
    kwargs: dict[str, Any] = {"channel": chat_id, "text": text, "mrkdwn": True, **unfurl_kwargs}
    if thread_id:
        kwargs["thread_ts"] = thread_id
    return kwargs


def _post_client(client: Any) -> Any:
    """One SDK transport attempt per message. A retry can mask a lost response with a
    connection refusal. Never change the shared client's handlers for concurrent calls."""
    if not getattr(client, "retry_handlers", None):
        return client
    sender = copy(client)
    sender.retry_handlers = []
    return sender


async def _standalone_post_text(
    client, chat_id: str, text: Any, unfurl_kwargs: dict[str, Any], thread_id: Optional[str]
) -> dict[str, Any]:
    """``chat.postMessage`` via the SDK client; returns the response as a plain dict."""
    kwargs = _standalone_post_kwargs(chat_id, text, unfurl_kwargs, thread_id)
    return _slack_response_payload(await _post_client(client).chat_postMessage(**kwargs))


async def _standalone_upload_file(
    client, chat_id: str, media_path: str, *, initial_comment: str = "",
    thread_id: Optional[str] = None) -> dict[str, Any]:
    """Upload one local file via ``files_upload_v2`` (same API as the live adapter)."""
    kwargs: dict[str, Any] = {
        "channel": chat_id, "file": media_path, "filename": os.path.basename(media_path),
        "initial_comment": initial_comment or ""}
    if thread_id:
        kwargs["thread_ts"] = thread_id
    result = await client.files_upload_v2(**kwargs)
    payload = _slack_response_payload(result)
    if payload.get("ok") is False:
        return send_error(f"Slack API error: {payload.get('error', 'unknown')}")
    # files_upload_v2 responses vary by sdk version; prefer file timestamp when present.
    message_id = None
    if payload:
        file_obj = payload.get("file") or {}
        shares = file_obj.get("shares") or {}
        for share_bucket in shares.values():
            if isinstance(share_bucket, dict):
                for entries in share_bucket.values():
                    if isinstance(entries, list) and entries:
                        message_id = entries[0].get("ts") or message_id
                        break
            if message_id:
                break
        message_id = message_id or file_obj.get("timestamp") or payload.get("ts")
    return {"success": True, "message_id": message_id, "raw": result}
