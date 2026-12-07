"""Incremental SSE projection of one client-owned tool inference."""

import asyncio
from contextlib import suppress

from openai import OpenAIError


class ResponseStream:
    """Assign output indices on first sight and retain them through completion."""

    def __init__(self, response, envelope, declared_names):
        self.response = response
        self.envelope = envelope
        self.declared_names = declared_names
        self.items = []
        self.calls = {}
        self.message = None
        self.sequence = 0

    async def event(self, suffix, **data):
        from gateway.platforms.api_server import _sse_frame

        event_type = f"response.{suffix}"
        await self.response.write(_sse_frame(
            {"type": event_type, "sequence_number": self.sequence, **data}, event=event_type,
        ))
        self.sequence += 1

    async def start(self):
        if not self.sequence:
            await self.event("created", response={**self.envelope, "status": "in_progress"})

    async def add(self, item):
        pointer = {"item_id": item["id"], "output_index": len(self.items)}
        self.items.append(item)
        await self.event("output_item.added", output_index=pointer["output_index"], item=item)
        return pointer

    async def text(self, delta):
        if self.message is None:
            self.message = await self.add({
                "id": f'msg_{self.envelope["id"][5:]}', "type": "message", "role": "assistant",
                "status": "in_progress", "content": [],
            })
            await self.event("content_part.added", **self.message, content_index=0,
                             part={"type": "output_text", "text": "", "annotations": []})
        await self.event("output_text.delta", **self.message, content_index=0, delta=delta)

    async def function(self, chunk):
        index = chunk["index"]
        call = self.calls.setdefault(index, {"id": None, "name": None, "arguments": "", "pointer": None})
        for key in ("id", "name"):
            if chunk[key]:
                if call[key] and call[key] != chunk[key]:
                    raise ValueError("Provider changed the identity of an in-flight function call")
                call[key] = chunk[key]
        call["arguments"] += chunk["arguments"]
        if call["pointer"] is None and call["id"] and call["name"]:
            if call["name"] not in self.declared_names:
                raise ValueError("Provider called an undeclared client function")
            call["pointer"] = await self.add({
                "id": f'fc_{self.envelope["id"][5:]}_{index}', "type": "function_call", "status": "in_progress",
                "call_id": call["id"], "name": call["name"], "arguments": "",
            })
            if call["arguments"]:
                await self.event("function_call_arguments.delta", **call["pointer"], delta=call["arguments"])
        elif call["pointer"] and chunk["arguments"]:
            await self.event("function_call_arguments.delta", **call["pointer"], delta=chunk["arguments"])

    async def finish(self, outcome):
        final_items = {(item["type"], item.get("call_id")): item for item in outcome["output"]}
        if len(final_items) != len(self.items) or any(
            (item["type"], item.get("call_id")) not in final_items for item in self.items
        ):
            raise ValueError("Provider completion does not match the streamed output")
        output = []
        for index, initial in enumerate(self.items):
            item = {**final_items[(initial["type"], initial.get("call_id"))], "id": initial["id"]}
            pointer = {"item_id": item["id"], "output_index": index}
            if item["type"] == "function_call":
                await self.event("function_call_arguments.done", **pointer, arguments=item["arguments"])
            else:
                part = item["content"][0]
                await self.event("output_text.done", **pointer, content_index=0, text=part["text"])
                await self.event("content_part.done", **pointer, content_index=0, part=part)
            await self.event("output_item.done", output_index=index, item=item)
            output.append(item)
        await self.event("completed", response={**outcome, "output": output})


async def write_client_stream(adapter, request, envelope, client_input, compute, replay):
    from gateway.platforms.api_server import ThreadSafeAsyncQueue
    from gateway.platforms.api_server_openai_routes import _iter_stream_items

    response = await adapter._prepare_sse_response(request, None, None)
    writer = ResponseStream(response, envelope, {tool["function"]["name"] for tool in client_input.tools})
    queue = ThreadSafeAsyncQueue()
    loop = asyncio.get_running_loop()
    listening = True

    def offer(item):
        if listening:
            queue.put_nowait(item)

    def emit(kind, payload):
        loop.call_soon_threadsafe(offer, (kind, payload))

    task = asyncio.create_task(compute(emit))

    def wake(finished):
        if not finished.cancelled():
            finished.exception()
        offer(None)

    task.add_done_callback(wake)
    handlers = {"text": writer.text, "call": writer.function}
    try:
        async for entry in _iter_stream_items(queue, task, response):
            if entry is None:
                break
            kind, payload = entry
            await writer.start()
            await handlers[kind](payload)
        outcome = await asyncio.shield(task)
        if not writer.sequence:
            for kind, payload in replay(outcome):
                await writer.event(kind, **payload)
        else:
            await writer.finish(outcome)
    except (ValueError, RuntimeError, TimeoutError, OpenAIError):
        with suppress(ConnectionResetError):
            await writer.start()
            await writer.event("failed", response={
                **envelope, "status": "failed", "error": {
                    "code": "server_error", "message": "Client-owned Responses inference failed",
                },
            })
    except ConnectionResetError:
        pass
    finally:
        listening = False
    return response
