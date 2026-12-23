"""Post a final reply with files, reconciling lost completion acknowledgements by file ID."""

import asyncio
import logging
import os
import re
from copy import copy
from typing import Any

from gateway.platforms.base import SendResult
from .options import response_payload

logger = logging.getLogger("plugins.platforms.slack.adapter")


def upload_caption(adapter, content: str) -> str | None:
    """Only substitute an initial_comment when it can stand in for the text post."""
    formatted = adapter.format_message(content)
    # Stay within Slack's recommended message budget after mrkdwn escaping.
    if not formatted.strip() or len(formatted) > 4000:
        return None
    blocks = adapter._maybe_blocks(content)
    if not blocks:
        return formatted
    # initial_comment suppresses blocks. A single plain paragraph is equivalent;
    # retain native Markdown syntax, structured sections and feedback controls.
    if len(blocks) != 1:
        return None
    block = blocks[0]
    if block.get("type") == "section" and block.get("text") == {"type": "mrkdwn", "text": formatted}:
        return formatted
    if (block.get("type") == "markdown" and block.get("text") == formatted == content
            and re.fullmatch(r"[\w .,!?;:'’()–—-]+", content) and not re.match(r"(?:-|\d+[.)])\s|---", content)):
        return formatted
    return None


async def _shared(client: Any, file_id: str, channel: str, thread_ts: str | None) -> bool | None:
    """True for this destination, False for a confirmed miss, None for insufficient evidence."""
    try:
        info = response_payload(await client.files_info(file=file_id))
    except Exception as exc:  # health: allow BLE001 -- SDK errors may include private URLs; log only the verdict below
        info = response_payload(getattr(exc, "response", None))
    if info.get("ok") is not True:
        if info.get("error") == "missing_scope":
            logger.warning("[Slack] Cannot reconcile upload without files:read")
        return False if info.get("ok") is False and info.get("error") == "file_not_found" else None
    file = info.get("file")
    if not isinstance(file, dict) or file.get("id") != file_id:
        return None
    shares = file.get("shares")
    if not isinstance(shares, dict) or shares.keys() - {"public", "private"}:
        return None
    for visibility in shares.values():
        if not isinstance(visibility, dict) or not isinstance(entries := visibility.get(channel, []), list):
            return None
        for entry in entries:
            if not isinstance(entry, dict) or not (entry.get("ts") or entry.get("thread_ts")):
                return None
            if thread_ts and not entry.get("thread_ts"):
                return None  # Slack reported a share here but omitted its thread identity.
            if (entry.get("thread_ts") or None) == thread_ts:
                return True
    return False


def _read_uploads(paths: list[str]) -> list[dict[str, Any]]:
    files = []
    for path in paths:
        with open(os.fsencode(path), "rb") as source:
            files.append({"file": source.read(), "filename": os.path.basename(path)})
    return files


async def upload_final(adapter, channel: str, content: str, paths: list[str], thread_ts: str | None,
                       metadata: dict) -> SendResult | None:
    """Return None only when the ordinary text + media path can safely take over."""
    caption = upload_caption(adapter, content)
    if not caption:
        return None
    # Give the SDK bytes, not paths: only a local read failure is known to
    # precede every request. An opaque SDK timeout can also be an OSError.
    try:
        files = await asyncio.to_thread(_read_uploads, paths)
    except (OSError, ValueError):
        return None
    source = files[0] if len(files) == 1 else {"file_uploads": files}
    # Keep SDK encoding, proxy and upload handling. Observe the share boundary on
    # a request-local copy, never patch the client shared with concurrent turns.
    client = adapter._client_for(channel, metadata)
    upload = copy(client)
    preparing = False
    file_ids: list[str] = []

    async def prepare(**kwargs):
        nonlocal preparing
        preparing = True
        return await client.files_getUploadURLExternal(**kwargs)

    async def complete(**kwargs):
        nonlocal preparing
        preparing = False
        file_ids.extend(item["id"] for item in kwargs["files"])
        # Do not let an SDK connection retry replay the share behind our back.
        upload.retry_handlers = []
        return await complete_upload(**kwargs)

    complete_upload = upload.files_completeUploadExternal
    upload.files_getUploadURLExternal = prepare
    upload.files_completeUploadExternal = complete
    try:
        result = await upload.files_upload_v2(channel=channel, **source, initial_comment=caption, thread_ts=thread_ts)
    except Exception as exc:  # health: allow BLE001 -- reconcile all SDK failures without logging the upload body or URL
        if preparing:
            return None  # failed before files.completeUploadExternal
        result = getattr(exc, "response", None)
    payload = response_payload(result)
    if payload.get("ok") is False and payload.get("error"):
        return None
    if payload.get("ok") is not True:
        outcomes = [await _shared(client, file_id, channel, thread_ts) for file_id in file_ids]
        if len(outcomes) == len(files) and all(shared is False for shared in outcomes):
            return None
        if len(outcomes) != len(files) or not all(outcomes):
            error = "Slack upload unconfirmed; suppressing replay: " + ", ".join(file_ids)
            logger.warning("%s", error)
            return SendResult(success=False, error=error, suppress_redelivery=True)
    adapter._record_uploaded_file_thread(channel, thread_ts, metadata)
    return SendResult(success=True, raw_response=result)
