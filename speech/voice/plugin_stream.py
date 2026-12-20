"""Authenticated live voice socket. Plugins own transport, Hermes owns session policy."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from typing import Any

from agent.realtime_voice.provider import RealtimeVoiceProvider, RealtimeVoiceSession
from agent.realtime_voice.registry import provider_for
from speech.voice.live_engines import voice_chat_mode
from speech.voice.live_policy import openai_function_tools, realtime_instructions, voice_section

_Read = Callable[[], Awaitable[str]]
_Write = Callable[[str], Awaitable[None]]
_CLIENT_EVENTS = frozenset({
    "input_audio_buffer.append", "conversation.item.create", "conversation.item.truncate",
    "response.create", "response.cancel",
})
_SERVER_EVENTS = frozenset({
    "input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped",
    "conversation.item.input_audio_transcription.completed",
    "conversation.item.input_audio_transcription.updated",
    "response.created", "response.done", "response.output_item.done",
    "response.function_call_arguments.done", "response.audio.delta", "response.audio_transcript.delta",
    "response.output_audio.delta", "response.output_audio_transcript.delta",
})


def _parse(data: str) -> dict[str, Any]:
    if not isinstance(data, str) or len(data) > 1 << 20:
        raise ValueError("Invalid voice frame")
    event = json.loads(data)
    if not isinstance(event, dict):
        raise ValueError("Expected a voice event")
    return event


def _prepare(hello: dict[str, Any]) -> tuple[RealtimeVoiceProvider, str]:
    engine = voice_chat_mode(voice_section())
    provider = provider_for(engine)
    if provider is None or hello.get("engine") != engine or provider.is_available() is not True:
        raise ValueError("Voice plugin unavailable or no longer selected")
    # The dial does not accept a URL, headers, credentials or a client-defined session policy.
    pcm = {"type": "audio/pcm", "rate": 24000}
    session = {
        "type": "realtime",
        "instructions": realtime_instructions(
            {}, "Speak each result from Hermes as it arrives, without adding anything.", hello.get("history"),
        ),
        "tools": openai_function_tools(),
        "output_modalities": ["audio"],
        "audio": {
            "input": {"format": pcm, "turn_detection": {"type": "server_vad", "interrupt_response": True}},
            "output": {"format": pcm},
        },
    }
    return provider, json.dumps({"type": "session.update", "session": session})


async def _upstream(read: _Read, ready: asyncio.Future[RealtimeVoiceSession]) -> None:
    while True:
        frame = await read()
        if not ready.done() or _parse(frame).get("type") not in _CLIENT_EVENTS:
            raise ValueError("Unsupported client event")
        await ready.result().send(frame)


async def _downstream(session: RealtimeVoiceSession, write: _Write) -> None:
    while True:
        try:
            frame = await session.recv()
        except EOFError:
            return
        event = _parse(frame)
        if event.get("type") == "error":
            # A server-VAD turn can win the race with a client response.create. Its existing
            # response still owns the turn. Let it finish instead of closing the entire call.
            error = event.get("error")
            if isinstance(error, dict) and "conversation_already_has_active_response" in (
                error.get("code"), error.get("type"),
            ):
                continue
            raise ValueError("Voice provider error")
        if event.get("type") in _SERVER_EVENTS:
            await write(frame)


async def _open(hello: dict[str, Any], stack: AsyncExitStack) -> RealtimeVoiceSession:
    provider, update = await asyncio.to_thread(_prepare, hello)
    session = await stack.enter_async_context(provider.open_session())
    await session.send(update)
    reply = _parse(await session.recv())
    if reply.get("type") == "session.created":
        reply = _parse(await session.recv())
    if reply.get("type") != "session.updated":
        raise ValueError("Voice setup failed")
    return session


async def run_call(read: _Read, write: _Write) -> None:
    """Watch for hangup even during setup. Either end closing also stops the other."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 12
    async with asyncio.timeout_at(deadline):
        hello = _parse(await read())
    ready: asyncio.Future[RealtimeVoiceSession] = loop.create_future()

    async def serve() -> None:
        # Enter and exit a plugin's context on the same task, even on cancellation.
        async with AsyncExitStack() as stack:
            async with asyncio.timeout_at(deadline):
                session = await _open(hello, stack)
                ready.set_result(session)
                # Never forward an echo of the session instructions or provider configuration.
                await write('{"type":"session.updated"}')
            await _downstream(session, write)

    tasks = {asyncio.create_task(_upstream(read, ready)), asyncio.create_task(serve())}
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
