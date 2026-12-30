"""Official ChatKit protocol translated to Hermes native sessions."""

import asyncio
import base64
import hashlib
import re
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from urllib.parse import urlsplit

import anyio
from chatkit import types as ck
from chatkit.actions import ActionConfig
from chatkit.server import ChatKitServer, StreamingResult
from chatkit.store import NotFoundError
from chatkit.widgets import DynamicWidgetRoot
from pydantic import TypeAdapter, ValidationError
from sse_starlette import EventSourceResponse
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from native import GatewayClientError, GatewayRPCError, Refusal
from store import (
    CLIENT, RETRY_MARK, Context, HermesStore, StagedImages, assistant_message, attachment_id, message_id,
    message_key, row_submission, staged_image, user_item_id, user_message,
)


REQUEST = TypeAdapter(ck.ChatKitReq)
SUBMITS = (ck.ThreadsCreateReq, ck.ThreadsAddUserMessageReq)
SUPPORTED = SUBMITS + (ck.ThreadsRetryAfterItemReq, ck.ThreadsGetByIdReq, ck.ThreadsListReq, ck.ItemsListReq,
                       ck.ThreadsUpdateReq, ck.ThreadsDeleteReq, ck.ThreadsCustomActionReq, ck.AttachmentsDeleteReq)
# Hermes admits up to ten PNG, JPEG, GIF or WebP images per message; the Webapp stores up to 25 MB each.
IMAGE_LIMIT = 10
IMAGE_MAX_BYTES = 25 * 1024 * 1024
IMAGE_MAGIC = ((b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"),
               (b"GIF87a", "image/gif"), (b"GIF89a", "image/gif"))
ACTIONS = {"hermes.resume", "hermes.approve", "hermes.stop"}
STATUS = {"queued": "Queued in Hermes", "running": "Hermes is working",
          "waiting_for_approval": "Waiting for tool approval", "stopping": "Stop requested",
          "completed": "Completed", "failed": "Hermes reported that the turn failed.",
          "interrupted": "Hermes interrupted the turn.", "cancelled": "Hermes cancelled the turn.",
          "unknown": "The turn outcome is unknown. Check the gateway before sending again.",
          "idle": "Ready"}


def image_mime(data):
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return next((mime for magic, mime in IMAGE_MAGIC if data.startswith(magic)), None)


def bearer(request):
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    return token if scheme.lower() == "bearer" and token.isascii() else ""


def effect(thread_id, status, admission_id=None, submission=None, *, widget_id=None):
    return ck.ClientEffectEvent(name="hermes.turn", data={
        "thread_id": thread_id, "turn_id": admission_id, "submission_id": submission,
        "status": status, "message": STATUS[status], "approval_id": widget_id,
    })


def approval_id(prompt):
    return f"approval_{prompt['execution_generation']}_{prompt['prompt_id']}"


def approval_widget(thread_id, prompt, created):
    choices = {"once": "Allow once", "deny": "Deny"}
    buttons = [
        {"type": "Button", "label": label,
         "onClickAction": ActionConfig(type="hermes.approve", payload={"choice": choice},
                                      loadingBehavior="container").model_dump()}
        for choice, label in choices.items() if choice in prompt["choices"]
    ]
    return ck.WidgetItem(id=approval_id(prompt), thread_id=thread_id, created_at=created,
                         widget=DynamicWidgetRoot.model_validate({"type": "Card", "children": [
                             {"type": "Title", "value": "Tool approval"},
                             {"type": "Text", "value": prompt.get("description") or prompt.get("command") or ""},
                             {"type": "Row", "children": buttons},
                         ]}))


def stop_id(admission_id):
    return f"stop_{admission_id}"


def stop_widget(thread_id, admission_id, created):
    """The control a viewer uses to stop this one turn, running or queued."""
    button = {"type": "Button", "label": "Stop",
              "onClickAction": ActionConfig(type="hermes.stop", payload={"turn_id": admission_id},
                                            loadingBehavior="container").model_dump()}
    return ck.WidgetItem(id=stop_id(admission_id), thread_id=thread_id, created_at=created,
                         widget=DynamicWidgetRoot.model_validate({"type": "Card", "children": [
                             {"type": "Text", "value": "Hermes is working on this message."},
                             {"type": "Row", "children": [button]},
                         ]}))


def live_widget(thread_id, admission_id, created):
    """The working card a reopened thread shows for a turn still running or queued: follow it live, or stop it."""
    buttons = [
        {"type": "Button", "label": "Show live answer",
         "onClickAction": ActionConfig(type="hermes.resume", payload={"turn_id": admission_id},
                                      loadingBehavior="container").model_dump()},
        {"type": "Button", "label": "Stop",
         "onClickAction": ActionConfig(type="hermes.stop", payload={"turn_id": admission_id},
                                      loadingBehavior="container").model_dump()},
    ]
    return ck.WidgetItem(id=stop_id(admission_id), thread_id=thread_id, created_at=created,
                         widget=DynamicWidgetRoot.model_validate({"type": "Card", "children": [
                             {"type": "Text", "value": "Hermes is still working on this message."},
                             {"type": "Row", "children": buttons},
                         ]}))


def streamed_text(events, thread_id, admission_id):
    """The answer a turn has streamed so far, rebuilt from Hermes's replayed deltas."""
    text, segment, offset = "", None, 0
    for event in events:
        if (event.get("session_id") != thread_id or event.get("admission_id") != admission_id
                or event.get("type") != "message.delta"):
            continue
        payload = event.get("payload") or {}
        if not payload.get("text"):
            continue
        if payload.get("segment") != segment:
            segment, offset = payload.get("segment"), 0
        delta, start = payload["text"], payload.get("offset", offset)
        if start < offset:
            delta = delta[offset - start:]
        offset = max(offset, start + len(payload["text"]))
        text += delta
    return text


REPLAY_TAIL = 256  # Hermes keeps up to 512 recent events per session; this many are safely still there.


async def replay_turn(gateway, thread_id, state, since):
    """Hermes's replayed events after *since*, and whether the start of the answer is missing.

    The replay is bounded: once a long answer has outgrown it, its start is gone until Hermes saves the
    final answer. Then the most recent events Hermes still has are used, so the viewer keeps seeing the
    answer grow instead of nothing."""
    replay = await gateway.rpc("session.events.since", session_id=thread_id,
                               replay_epoch=state["replay_epoch"], last_sequence=since)
    if not replay["snapshot_required"]:
        return replay, False
    tail = max(since, state["last_sequence"] - REPLAY_TAIL)
    replay = await gateway.rpc("session.events.since", session_id=thread_id,
                               replay_epoch=state["replay_epoch"], last_sequence=tail)
    if replay["snapshot_required"]:
        replay = {**replay, "events": []}
    return replay, True


async def live_items(gateway, thread_id):
    """What a reopened thread shows for its turns still in Hermes's queue, oldest first: a queued message,
    the answer streamed so far, a waiting approval, and the working card."""
    state = await gateway.rpc("session.resume", session_id=thread_id, omit_messages=True)
    created = datetime.now(timezone.utc)
    items, replay = [], None
    for admission in state["pending"]:
        if admission.get("status") not in {"started", "queued"} or admission.get("steering"):
            continue
        admission_id = admission["admission_id"]
        if admission["status"] == "queued" and isinstance(admission.get("text"), str) and admission["text"]:
            items.append(user_message(thread_id, user_item_id(admission.get("input_id") or admission_id),
                                      admission["text"], created))
        if admission["status"] == "started":
            if replay is None:
                replay, partial = await replay_turn(gateway, thread_id, state, 0)
            text = streamed_text(replay["events"], thread_id, admission_id)
            if text and partial:
                text = "\u2026" + text  # the start of a long answer has expired from the replay
            if text:
                items.append(assistant_message(thread_id, f"draft_{admission_id}", text, created))
            items.extend(approval_widget(thread_id, prompt, created) for prompt in state["prompts"]
                         if prompt["kind"] == "approval"
                         and prompt["execution_generation"] == admission.get("execution_generation"))
        items.append(live_widget(thread_id, admission_id, created))
    return items


class LiveStore(HermesStore):
    """History plus what Hermes is still working on, so a reopened thread never looks finished early."""

    async def load_thread_items(self, thread_id, after, limit, order, context):
        page = await super().load_thread_items(thread_id, after, limit, order, context)
        newest_page = after is None if order == "desc" else not page.has_more
        if not newest_page:
            return page
        live = await live_items(context.gateway, thread_id)
        if not live:
            return page
        data = [*reversed(live), *page.data] if order == "desc" else [*page.data, *live]
        return ck.Page(data=data, has_more=page.has_more, after=page.after)


def terminal_events(thread_id, admission, payload, *, clear_draft, created, submission):
    status = "interrupted" if payload.get("status") == "interrupted" else payload.get("outcome", "failed")
    status = status if status in STATUS else "failed"
    persisted = payload.get("persisted_turn") or {}
    admission_id = admission["admission_id"]
    if submission is None and (row := persisted.get("user_row_id")) and admission.get("text"):
        user_id = user_item_id(admission["input_id"]) if admission.get("input_id") else message_id(row)
        yield ck.ThreadItemDoneEvent(item=user_message(thread_id, user_id, admission["text"], created))
    row = persisted.get("final_assistant_row_id")
    has_answer = status == "completed" and row and payload.get("text")
    if clear_draft and (has_answer or status != "completed"):
        yield ck.ThreadItemRemovedEvent(item_id=f"draft_{admission_id}")
    if has_answer:
        yield ck.ThreadItemDoneEvent(item=assistant_message(thread_id, message_id(row), payload["text"], created))
    yield effect(thread_id, status, admission_id, submission)
    if status != "completed":
        yield ck.NoticeEvent(level="warning", message=STATUS[status])


def receipt_result(receipt):
    result = receipt.get("result") or {}
    return {"outcome": receipt.get("outcome") or receipt["status"],
            "text": result.get("final_response"), "persisted_turn": result.get("persisted_turn")}


async def final_payload(gateway, thread_id, admission, completion):
    if completion and (completion.get("outcome") != "completed" or (
        completion.get("text") and (completion.get("persisted_turn") or {}).get("final_assistant_row_id")
    )):
        return completion
    receipt = admission if "result" in admission else await gateway.rpc(
        "prompt.receipt", session_id=thread_id, admission_id=admission["admission_id"], include_result=True,
    )
    saved = receipt_result(receipt)
    if completion is None:
        return saved
    return {**completion, "text": saved["text"] or completion.get("text"),
            "persisted_turn": saved["persisted_turn"] or completion.get("persisted_turn")}


async def turn_frames(gateway, thread_id, admission_id, replay):
    for event in replay["events"]:
        if event.get("session_id") == thread_id and event.get("admission_id") == admission_id:
            yield event
    while True:
        yield None  # Let the viewer render a pending approval before waiting on the socket.
        try:
            event = await asyncio.wait_for(gateway.next_event(), timeout=3)
        except TimeoutError:
            receipt = await gateway.rpc("prompt.receipt", session_id=thread_id, admission_id=admission_id)
            if receipt["status"] in {"terminal", "unknown"}:
                return
            continue
        if event.get("type") == "session.replay_gap":
            raise GatewayClientError("The Hermes event subscription expired.")
        if event.get("seq", 0) <= replay["last_sequence"] and event.get("replay_epoch") == replay["replay_epoch"]:
            continue
        if event.get("session_id") == thread_id and event.get("admission_id") == admission_id:
            yield event


class HermesChatKit(ChatKitServer[Context]):
    def get_stream_options(self, thread, context):
        return ck.StreamOptions(allow_cancel=False)

    async def handle_stream_cancelled(self, thread, pending_items, context):
        # Closing a viewer leaves the Hermes-owned admission running.
        pass

    async def prepare(self, parsed, request, context):
        context.rename = isinstance(parsed, ck.ThreadsUpdateReq)
        session_id = getattr(parsed.params, "thread_id", None)
        if isinstance(parsed, ck.ThreadsCustomActionReq):
            action = parsed.params.action.type
            item_id = parsed.params.item_id
            payload = parsed.params.action.payload if isinstance(parsed.params.action.payload, dict) else {}
            if (action not in ACTIONS or (action == "hermes.approve" and not item_id)
                    or (action == "hermes.resume" and item_id and item_id != stop_id(payload.get("turn_id")))
                    or (action == "hermes.stop" and item_id and item_id != stop_id(payload.get("turn_id")))):
                raise Refusal(400, "Unsupported ChatKit action.")
            await self.store.info(session_id, context)
            context.snapshot = await context.gateway.rpc("session.resume", session_id=session_id, omit_messages=True)
            if action == "hermes.stop" and item_id:
                # The Stop card names its own turn; the SDK loads the card as the action's sender.
                context.widget = stop_widget(session_id, payload["turn_id"], datetime.now(timezone.utc))
            if action == "hermes.resume" and item_id:
                # A reopened thread's working card asks to follow its turn live again.
                context.widget = live_widget(session_id, payload["turn_id"], datetime.now(timezone.utc))
            if action == "hermes.approve":
                prompt = next((p for p in context.snapshot["prompts"] if p["kind"] == "approval"
                               and approval_id(p) == parsed.params.item_id), None)
                if prompt is None:
                    raise NotFoundError()
                context.widget = approval_widget(session_id, prompt, datetime.now(timezone.utc))
            return

        if isinstance(parsed, ck.ThreadsRetryAfterItemReq):
            await self.prepare_retry(parsed, request, context)
            return
        if not isinstance(parsed, SUBMITS):
            return
        message = parsed.params.input
        if (message.quoted_text or any(message.inference_options.model_dump().values())
                or any(part.type != "input_text" for part in message.content)):
            raise Refusal(400, "This adapter accepts text messages with images.")
        if len(message.attachments) > IMAGE_LIMIT:
            raise Refusal(400, f"Attach at most {IMAGE_LIMIT} images.")
        images = [staged_image(value) for value in message.attachments]
        text = "\n".join(part.text for part in message.content)
        if not text.strip() and not images:
            raise Refusal(400, "Enter a message.")
        key = request.headers.get("X-Submission-ID", "")
        if not re.fullmatch(r"[!-~]{1,128}", key):
            raise Refusal(400, "Supply an X-Submission-ID for each send.")
        context.submission = key
        native_key = "chatkit-" + hashlib.sha256(key.encode()).hexdigest()
        context.native = native_key
        if session_id is None:
            context.snapshot = await context.gateway.rpc(
                "session.create", source="gui", client=CLIENT, request_id=native_key,
            )
            session_id = context.snapshot["session_id"]
            if context.snapshot["info"].get("archived"):
                raise NotFoundError()
        else:
            await self.store.info(session_id, context)
            context.snapshot = await context.gateway.rpc("session.resume", session_id=session_id, omit_messages=True)
        if all(row["input_id"] != native_key for row in context.snapshot["pending"]):
            context.replay_from = context.snapshot["last_sequence"]
        media = {"attachments": [{"path": path, "mime": item.mime_type} for item, path in images]} if images else {}
        context.receipt = await context.gateway.rpc(
            "prompt.submit", session_id=session_id, input_id=native_key, text=text, **media,
        )

    async def prepare_retry(self, parsed, request, context):
        """Retry: Hermes takes back the message's answer (rewind) and the same text is submitted again.

        A retry carries its own X-Submission-ID, so a resend of a retry joins the turn it started, and a
        new key is a new retry. The resubmission's ID keeps the message's own submission ID in front, so
        the message keeps one ChatKit ID."""
        key = request.headers.get("X-Submission-ID", "")
        if not re.fullmatch(r"[!-~]{1,128}", key):
            raise Refusal(400, "Supply an X-Submission-ID for each retry.")
        session_id, item_id = parsed.params.thread_id, parsed.params.item_id
        await self.store.info(session_id, context)
        gateway = context.gateway
        row = await self.store.user_row(session_id, item_id, context)
        if row is None or not row_submission(row):
            raise NotFoundError()
        native = message_key(row_submission(row)) + RETRY_MARK + hashlib.sha256(key.encode()).hexdigest()[:32]
        context.submission, context.native = key, native
        context.snapshot = await gateway.rpc("session.resume", session_id=session_id, omit_messages=True)
        applied = row_submission(row) == native or any(p["input_id"] == native for p in context.snapshot["pending"])
        if not applied:
            if any(p.get("status") in {"started", "queued"} for p in context.snapshot["pending"]):
                raise Refusal(409, "Hermes is still answering. Retry once it has finished.")
            try:
                await gateway.rpc("session.mutate", session_id=session_id,
                                  request_id="chatkit-rewind-" + hashlib.sha256(native.encode()).hexdigest()[:40],
                                  expected_revision=context.snapshot["revision"],
                                  expected_generation=context.snapshot["execution_generation"], operation="rewind",
                                  payload={"target_message_id": row["row_id"]})
            except GatewayRPCError as exc:
                raise gateway_error(exc) from exc
            context.snapshot = await gateway.rpc("session.resume", session_id=session_id, omit_messages=True)
            context.replay_from = context.snapshot["last_sequence"]
        # Like Hermes's own retry: the row's text is resent as stored. For an image message that text is
        # Hermes's note describing the image, so the model gets the same image again.
        context.receipt = await gateway.rpc("prompt.submit", session_id=session_id, input_id=native,
                                            text=row["text"])

    async def _process_streaming_impl(self, request, context):
        if isinstance(request, ck.ThreadsRetryAfterItemReq):
            # The retried turn was admitted in prepare(); stream it like any send.
            thread = await self.store.load_thread(request.params.thread_id, context=context)
            async for event in self._process_events(thread, context, lambda: self.respond(thread, None, context)):
                yield event
            return
        async for event in super()._process_streaming_impl(request, context):
            yield event

    async def respond(self, thread, input_user_message, context):
        async for event in self.follow(thread.id, context, context.receipt):
            yield event

    async def action(self, thread, action, sender, context):
        state = context.snapshot
        payload = action.payload if isinstance(action.payload, dict) else {}
        turn_id = payload.get("turn_id")
        widget_id = payload.get("approval_id")
        if not isinstance(widget_id, str) or not widget_id.startswith("approval_"):
            widget_id = None
        target = next((row for row in state["pending"] if turn_id is None or row["admission_id"] == turn_id),
                      None)
        if action.type == "hermes.stop":
            if not turn_id or not target:
                if widget_id:
                    yield ck.ThreadItemRemovedEvent(item_id=widget_id)
                if turn_id:
                    yield ck.ThreadItemRemovedEvent(item_id=stop_id(turn_id))
                yield ck.NoticeEvent(level="info", message="That turn has already settled.")
                return
            receipt = await context.gateway.rpc("prompt.cancel", session_id=thread.id, admission_id=turn_id)
            status = receipt.get("outcome") if receipt.get("status") == "terminal" else "stopping"
            yield ck.ThreadItemRemovedEvent(item_id=stop_id(turn_id))
            if widget_id:
                yield ck.ThreadItemRemovedEvent(item_id=widget_id)
            yield effect(thread.id, status if status in STATUS else "stopping", turn_id)
            return
        if action.type == "hermes.approve":
            prompt = next((p for p in state["prompts"] if p["kind"] == "approval"
                           and sender is not None and sender.id == approval_id(p)), None)
            choice = payload.get("choice")
            if not prompt or choice not in {"once", "deny"} or choice not in prompt["choices"]:
                yield ck.ErrorEvent(message="This approval is no longer available.")
                return
            await context.gateway.rpc("approval.respond", session_id=thread.id, prompt_id=prompt["prompt_id"],
                                      execution_generation=prompt["execution_generation"], choice=choice)
            state["prompts"].remove(prompt)
            target = next((row for row in state["pending"]
                           if row.get("execution_generation") == prompt["execution_generation"]), None)
            yield ck.ThreadItemRemovedEvent(item_id=approval_id(prompt))
        if action.type == "hermes.resume" and target is None and isinstance(turn_id, str):
            target = await context.gateway.rpc("prompt.receipt", session_id=thread.id, admission_id=turn_id,
                                               include_result=True)
        if action.type == "hermes.resume" and sender is not None and isinstance(turn_id, str):
            # From a reopened thread's working card: the answer so far is rebuilt by the replay below.
            yield ck.ThreadItemRemovedEvent(item_id=f"draft_{turn_id}")
            yield ck.ThreadItemRemovedEvent(item_id=stop_id(turn_id))
        if target:
            async for event in self.follow(thread.id, context, target, widget_id=widget_id):
                yield event
        else:
            if widget_id:
                yield ck.ThreadItemRemovedEvent(item_id=widget_id)
            yield effect(thread.id, "idle")

    async def follow(self, thread_id, context, admission, *, widget_id=None):
        gateway, state = context.gateway, context.snapshot
        admission_id = admission["admission_id"]
        created = datetime.now(timezone.utc)
        item_id = f"draft_{admission_id}"
        draft = False
        ongoing = None
        status = admission["status"]
        if status not in {"terminal", "unknown"}:
            yield effect(thread_id, "running" if status == "started" else "queued", admission_id, context.submission)
            yield ck.ThreadItemDoneEvent(item=stop_widget(thread_id, admission_id, created))
        try:
            if status not in {"terminal", "unknown"}:
                # An expired replay lacks the answer's start: show the rest as it comes, then the saved answer.
                replay, partial = await replay_turn(gateway, thread_id, state, context.replay_from)
                segment, offset = None, 0
                generation = admission.get("execution_generation")
                approvals = {approval_id(p): p for p in state["prompts"]
                             if p["kind"] == "approval" and p["execution_generation"] == generation}
                async for event in turn_frames(gateway, thread_id, admission_id, replay):
                    if event is None:
                        if widget_id and widget_id not in approvals:
                            yield ck.ThreadItemRemovedEvent(item_id=widget_id)
                            widget_id = None
                        if approvals:
                            if draft:
                                yield ck.ThreadItemRemovedEvent(item_id=item_id)
                            widget = approval_widget(thread_id, next(iter(approvals.values())), created)
                            yield effect(thread_id, "waiting_for_approval", admission_id, context.submission,
                                         widget_id=widget.id)
                            yield ck.ThreadItemDoneEvent(item=widget)
                            return
                        continue
                    kind, payload = event["type"], event["payload"]
                    if kind == "message.start":
                        yield effect(thread_id, "running", admission_id, context.submission)
                    if kind == "message.delta" and payload.get("text"):
                        if payload.get("segment") != segment:
                            segment, offset = payload.get("segment"), 0
                        delta = payload["text"]
                        start = payload.get("offset", offset)
                        if start < offset:
                            delta = delta[offset - start:]
                        offset = max(offset, start + len(payload["text"]))
                        if not delta:
                            continue
                        if not draft:
                            draft = True
                            first = "\u2026" + delta if partial else delta
                            yield ck.ThreadItemAddedEvent(item=assistant_message(thread_id, item_id, first, created))
                        else:
                            yield ck.ThreadItemUpdatedEvent(item_id=item_id,
                                update=ck.AssistantMessageContentPartTextDelta(content_index=0, delta=delta))
                    if kind == "approval.request":
                        approvals[approval_id(payload)] = payload
                    if kind == "approval.settled":
                        approvals.pop(approval_id(payload), None)
                    if kind == "message.complete":
                        ongoing = payload
                        break
            ongoing = await final_payload(gateway, thread_id, admission, ongoing)
            yield ck.ThreadItemRemovedEvent(item_id=stop_id(admission_id))
            if widget_id:
                yield ck.ThreadItemRemovedEvent(item_id=widget_id)
            for event in terminal_events(thread_id, admission, ongoing, clear_draft=draft or context.submission is None,
                                         created=created, submission=context.submission):
                yield event
        except (GatewayClientError, OSError, TimeoutError):
            yield ck.NoticeEvent(level="warning", message="Hermes disconnected. Select Reconnect to recover the turn.")


def gateway_error(exc):
    reason = str(exc) if isinstance(exc, GatewayRPCError) else ""
    if reason in {"not_found", "permission_denied", "session_deleted"}:
        return Refusal(404, "Thread or item not found.")
    if reason in {"invalid_params", "invalid_request"}:
        return Refusal(400, "Hermes rejected the request.")
    if isinstance(exc, GatewayRPCError) and reason:
        return Refusal(409, f"Hermes refused the operation ({reason}).")
    return Refusal(503, "Hermes disconnected. Reconnect to recover the turn.")


async def read_chatkit_request(request):
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > 256_000:
            raise Refusal(413, "ChatKit request is too large.")
    parsed = REQUEST.validate_json(body)
    if not isinstance(parsed, SUPPORTED):
        raise Refusal(400, "This ChatKit operation is disabled.")
    return body, parsed


async def read_image_upload(request):
    """The one image of a ChatKit direct upload: a multipart POST with a ``file`` field."""
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > IMAGE_MAX_BYTES + 64 * 1024:
            raise Refusal(413, "Images can be at most 25 MB.")

    async def receive():
        return {"type": "http.request", "body": bytes(body), "more_body": False}

    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        raise Refusal(400, "Upload the image as multipart form data with a file field.")
    try:
        async with Request(request.scope, receive).form(max_files=1, max_fields=8) as form:
            upload = form.get("file")
            if not isinstance(upload, UploadFile):
                raise Refusal(400, "Upload the image as multipart form data with a file field.")
            data = await upload.read()
            name = (upload.filename or "").replace("\\", "/").rsplit("/", 1)[-1].strip()[:128] or "image"
    except MultiPartException:
        raise Refusal(400, "Upload the image as multipart form data with a file field.") from None
    if len(data) > IMAGE_MAX_BYTES:
        raise Refusal(413, "Images can be at most 25 MB.")
    return name, data


def streaming_response(result, stack):
    async def stream():
        try:
            async for event in result:
                yield event
        finally:
            with anyio.CancelScope(shield=True):
                await stack.aclose()

    return EventSourceResponse(stream(), ping=15, send_timeout=30, background=BackgroundTask(stack.aclose))


def create_app(gateway, *, public_origin="http://127.0.0.1:8765"):
    origin = urlsplit(public_origin)
    if (origin.scheme not in {"http", "https"} or not origin.hostname or origin.username
            or origin.path not in {"", "/"} or origin.query or origin.fragment):
        raise ValueError("The ChatKit public origin must contain only a scheme and hostname with optional port.")
    chat = HermesChatKit(LiveStore(), StagedImages())

    async def chatkit(request):
        if origin.scheme == "https" and request.url.scheme != "https":
            return JSONResponse({"error": "Use the HTTPS ChatKit frontend."}, status_code=403)
        stack = AsyncExitStack()
        streaming = False
        try:
            credential = bearer(request)
            if not credential:
                raise Refusal(401, "A Hermes Webapp credential is required.")
            # Connecting checks the credential with the Webapp, so a refused one never gets its body read.
            client = await stack.enter_async_context(gateway.connect(credential))
            body, parsed = await read_chatkit_request(request)
            context = Context(client)
            await chat.prepare(parsed, request, context)
            result = await chat.process(body, context)
            if isinstance(result, StreamingResult):
                response = streaming_response(result, stack)
                streaming = True
                return response
            return Response(result.json, media_type="application/json", headers={"Cache-Control": "no-store"})
        except ClientDisconnect:
            return Response(status_code=400)
        except NotFoundError:
            return JSONResponse({"error": "Thread or item not found."}, status_code=404)
        except ValidationError:
            return JSONResponse({"error": "Invalid ChatKit request."}, status_code=400)
        except (Refusal, GatewayClientError) as exc:
            failure = exc if isinstance(exc, Refusal) else gateway_error(exc)
            return JSONResponse({"error": str(failure)}, status_code=failure.status)
        finally:
            if not streaming:
                with anyio.CancelScope(shield=True):
                    await stack.aclose()

    async def upload(request):
        if origin.scheme == "https" and request.url.scheme != "https":
            return JSONResponse({"error": "Use the HTTPS ChatKit frontend."}, status_code=403)
        try:
            credential = bearer(request)
            if not credential:
                raise Refusal(401, "A Hermes Webapp credential is required.")
            # The Webapp checks the credential before up to 25 MB of image is read and encoded.
            await gateway.verify(credential)
            name, data = await read_image_upload(request)
            mime = image_mime(data)
            if mime is None:
                raise Refusal(415, "Attach a PNG, JPEG, GIF or WebP image.")
            data_url = f"data:{mime};base64," + base64.b64encode(data).decode()
            path = await gateway.stage_image(credential, name, data_url)
        except ClientDisconnect:
            return Response(status_code=400)
        except Refusal as exc:
            return JSONResponse({"error": str(exc)}, status_code=exc.status)
        attachment = ck.FileAttachment(id=attachment_id(path, mime, name), name=name, mime_type=mime)
        return Response(attachment.model_dump_json(), media_type="application/json",
                        headers={"Cache-Control": "no-store"})

    routes = [Route("/chatkit", chatkit, methods=["POST"]),
              Route("/chatkit/attachments", upload, methods=["POST"])]
    middleware = [Middleware(TrustedHostMiddleware, allowed_hosts=[origin.hostname])]
    return Starlette(routes=routes, middleware=middleware)
