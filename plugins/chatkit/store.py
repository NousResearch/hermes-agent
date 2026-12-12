"""Expose Hermes-owned sessions and transcript rows through ChatKit's Store."""

import base64
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import PurePath
from uuid import uuid4

from chatkit import types as ck
from chatkit.store import AttachmentStore, NotFoundError, Store
from native import GatewayRPCError, Refusal


CLIENT = {"name": "chatkit"}
IMAGE_MIMES = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp"}
# The note Hermes puts before a typed prompt for the model when it admits an image
# (agent/image_routing.py split_image_notes), and the trailing hints of a native image turn.
IMAGE_NOTE = re.compile(r"\[The user (?:sent|attached) an image[\s\S]*?image_url: ([^\n]+?)(?: ~)?\](?:\n\n|$)")
NATIVE_HINTS = re.compile(r"\n\n((?:\[Image attached(?: at)?: [^\n]+\]\n?)+)$")
NATIVE_HINT = re.compile(r"\[Image attached(?: at)?: ([^\n]+)\]")
DEFAULT_IMAGE_CAPTION = "What do you see in this image?"


@dataclass
class Context:
    gateway: object
    submission: str | None = None
    native: str | None = None  # the Hermes submission ID this request sends (input_id)
    snapshot: dict | None = None
    receipt: dict | None = None
    replay_from: int = 0
    rename: bool = False
    widget: ck.WidgetItem | None = None


def timestamp(value):
    return datetime.fromtimestamp(value or 0, timezone.utc)


def metadata(thread_id, info):
    return ck.ThreadMetadata(id=thread_id, title=info.get("title") or None,
                             created_at=timestamp(info.get("started_at")))


def attachment_id(path, mime, name):
    # Hermes keeps the staged image; the ID names it, so a restarted adapter still knows it.
    raw = json.dumps([path, mime, name], separators=(",", ":")).encode()
    return "img_" + base64.urlsafe_b64encode(raw).decode().rstrip("=")


def staged_image(value):
    """(attachment, Hermes path) for an attachment ID this adapter issued, else a refusal."""
    try:
        if not value.startswith("img_"):
            raise ValueError
        raw = value.removeprefix("img_")
        path, mime, name = json.loads(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)))
        if (not all(isinstance(part, str) and part for part in (path, mime, name))
                or mime not in IMAGE_MIMES or not PurePath(path).is_absolute()):
            raise ValueError
    except ValueError:
        raise Refusal(400, "Unknown attachment.") from None
    return ck.FileAttachment(id=value, name=name, mime_type=mime), path


def split_image_notes(text):
    """What the user typed, and the images Hermes noted for the model, from a stored user row."""
    paths, rest = [], text
    while match := IMAGE_NOTE.match(rest):
        paths.append(match[1].strip())
        rest = rest[match.end():]
    if not paths and (hints := NATIVE_HINTS.search(rest)):
        paths = [hit[1].strip() for hit in NATIVE_HINT.finditer(hints[1])]
        rest = rest[:hints.start()]
        if rest.strip() == DEFAULT_IMAGE_CAPTION:
            rest = ""
    return (rest, paths) if paths else (text, [])


def noted_image(path):
    name = PurePath(path).name
    suffix = PurePath(name).suffix.lower().replace(".jpeg", ".jpg")
    mime = next((mime for mime, ext in IMAGE_MIMES.items() if ext == suffix), "image/png")
    return ck.FileAttachment(id=attachment_id(path, mime, name), name=name, mime_type=mime)


def user_message(thread_id, item_id, text, created, attachments=()):
    content = [ck.UserMessageTextContent(text=text)] if text else []
    return ck.UserMessageItem(id=item_id, thread_id=thread_id, created_at=created, content=content,
                              attachments=list(attachments), inference_options=ck.InferenceOptions())


def assistant_message(thread_id, item_id, text, created):
    return ck.AssistantMessageItem(id=item_id, thread_id=thread_id, created_at=created,
                                   content=[ck.AssistantMessageContent(text=text)])


def message_id(row_id):
    return f"msg_{row_id}"


# A retry resubmits its message under "<message's submission ID><RETRY_MARK><retry key hash>", so the
# message keeps one ChatKit item ID however many times its answer is retried.
RETRY_MARK = ".retry-"


def message_key(submission_id):
    return submission_id.split(RETRY_MARK, 1)[0]


def user_item_id(submission_id):
    """The ChatKit ID of the user message a Hermes submission belongs to, the same everywhere it appears."""
    return "user_" + hashlib.sha256(message_key(submission_id).encode()).hexdigest()[:32]


def row_submission(row):
    meta = row.get("display_metadata")
    value = meta.get("submission_id") if isinstance(meta, dict) else None
    return value if isinstance(value, str) and value else None


def transcript_item(thread_id, row):
    row_id, text = row.get("row_id"), row.get("text")
    if not row_id or not isinstance(text, str) or not text or row.get("display_kind") == "hidden":
        return None
    if row.get("role") == "user":
        submission = row_submission(row)
        item_id = user_item_id(submission) if submission else message_id(row_id)
        typed, images = split_image_notes(text)
        return user_message(thread_id, item_id, typed, timestamp(row.get("timestamp")),
                            [noted_image(path) for path in images])
    if row.get("role") == "assistant":
        return assistant_message(thread_id, message_id(row_id), text, timestamp(row.get("timestamp")))
    return None


class HermesStore(Store[Context]):
    def generate_thread_id(self, context):
        return context.snapshot["session_id"]

    def generate_item_id(self, item_type, thread, context):
        return user_item_id(context.native)

    async def info(self, thread_id, context):
        info = await context.gateway.rpc("session.info", session_id=thread_id)
        if info.get("client") != CLIENT or info.get("archived"):
            raise NotFoundError()
        return info

    async def load_thread(self, thread_id, context):
        if context.snapshot and context.snapshot["session_id"] == thread_id:
            info = context.snapshot["info"]
        else:
            info = await self.info(thread_id, context)
        return metadata(thread_id, info)

    async def load_threads(self, limit, after, order, context):
        limit = min(100, max(1, limit))
        results = []
        if after is None or after.startswith("live:"):
            # The native picker splits live conversations from closed ones on disk.
            live = await context.gateway.rpc("session.list", scope="live", limit=200)
            rows = live["sessions"]
            if after:
                seen = after.removeprefix("live:")
                start = next((i + 1 for i, row in enumerate(rows) if row["session_id"] == seen), len(rows))
                rows = rows[start:]
            for row in rows:
                thread = await self.listed_thread(row["session_id"], context)
                if thread is not None:
                    results.append(thread)
                if len(results) == limit:
                    return ck.Page(data=results, has_more=True, after=f"live:{thread.id}")
            after = None
        while True:
            page = await context.gateway.rpc("session.list", scope="stored", limit=limit - len(results),
                                             cursor=after)
            for row in page["sessions"]:
                thread = await self.listed_thread(row["session_id"], context)
                if thread is not None and thread.id not in {item.id for item in results}:
                    results.append(thread)
            after = page.get("next_cursor")
            if not after or len(results) >= limit:
                break
        return ck.Page(data=results, has_more=bool(after), after=after)

    async def listed_thread(self, thread_id, context):
        try:
            return await self.load_thread(thread_id, context)
        except NotFoundError:
            return None
        except GatewayRPCError as exc:
            # A row can close or be retired between the picker list and its metadata lookup.
            if str(exc) in {"not_found", "permission_denied", "session_deleted"}:
                return None
            raise

    async def load_thread_items(self, thread_id, after, limit, order, context):
        await self.info(thread_id, context)
        limit = min(100, max(1, limit))
        results = []
        latest = order == "desc"
        while True:
            page = await context.gateway.rpc("session.transcript", session_id=thread_id,
                                             order="latest" if latest else "oldest",
                                             limit=limit - len(results), cursor=after)
            if page.get("reset") and after:
                raise Refusal(409, "Hermes history changed. Reload this thread.")
            rows = reversed(page["rows"]) if latest else page["rows"]
            results.extend(item for row in rows if (item := transcript_item(thread_id, row)))
            after = page.get("next_cursor")
            if not after or not page["rows"] or len(results) >= limit:
                break
        return ck.Page(data=results, has_more=bool(after and page["rows"]), after=after)

    async def user_row(self, thread_id, item_id, context):
        """The newest transcript row behind the ChatKit user message `item_id`, or None."""
        cursor = None
        for _ in range(100):
            page = await context.gateway.rpc("session.transcript", session_id=thread_id, order="latest",
                                             limit=100, cursor=cursor)
            for row in page["rows"]:
                item = transcript_item(thread_id, row) if row.get("role") == "user" else None
                if item is not None and item.id == item_id:
                    return row
            cursor = page.get("next_cursor")
            if not cursor or not page["rows"]:
                return None
        return None

    async def mutate(self, thread_id, context, operation, payload):
        await self.info(thread_id, context)
        state = await context.gateway.rpc("session.resume", session_id=thread_id, omit_messages=True)
        if operation == "archive" and state["pending"]:
            raise Refusal(409, "Wait for the active turn before removing the thread.")
        await context.gateway.rpc("session.mutate", session_id=thread_id, request_id=uuid4().hex,
                                  expected_revision=state["revision"], operation=operation, payload=payload)

    async def save_thread(self, thread, context):
        if context.rename:
            await self.mutate(thread.id, context, "rename", {"title": thread.title})

    async def delete_thread(self, thread_id, context):
        # The picker drops the thread while Hermes keeps its transcript.
        await self.mutate(thread_id, context, "archive", {"archived": True})

    async def add_thread_item(self, thread_id, item, context):
        # The native admission owns every transcript write. Streamed items are presentation only.
        pass

    save_item = add_thread_item

    async def delete_thread_item(self, thread_id, item_id, context):
        pass

    async def load_item(self, thread_id, item_id, context):
        if context.widget and context.widget.thread_id == thread_id and context.widget.id == item_id:
            return context.widget
        raise NotFoundError()

    async def save_attachment(self, attachment, context):
        # The staged image belongs to Hermes, which retains it when it admits the message.
        pass

    async def load_attachment(self, attachment_id, context):
        return staged_image(attachment_id)[0]

    async def delete_attachment(self, attachment_id, context):
        staged_image(attachment_id)


class StagedImages(AttachmentStore[Context]):
    """Images upload directly to /chatkit/attachments; removing an unsent one leaves Hermes's cache copy."""

    async def create_attachment(self, input, context):
        raise Refusal(400, "Upload images to /chatkit/attachments.")

    async def delete_attachment(self, attachment_id, context):
        staged_image(attachment_id)
