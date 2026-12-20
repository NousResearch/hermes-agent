"""Telegram auto-voice layout (#145970), through the actual delivery callers."""

import asyncio
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform, PlatformConfig, StreamingConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource, build_session_key
from plugins.platforms.telegram.adapter import TelegramAdapter
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home
from tests.gateway.test_run_progress_topics import _make_runner

ANSWER = "**Status:** run `hermes status` or [read the guide](https://example.com/guide)."


@pytest.fixture
def telegram_turn(monkeypatch, tmp_path):
    import gateway.run as gateway_run
    from tools import tts_tool

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    (home / "config.yaml").write_text("voice:\n  reply_layout: audio_first\n", encoding="utf-8")
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="123:offline", reply_to_mode="first"))
    operations = []

    def record(kind):
        async def send(**kwargs):
            operations.append((kind, kwargs))
            return SimpleNamespace(message_id=100 + len(operations))
        return send

    adapter._bot = SimpleNamespace(
        send_voice=record("voice"), send_message=record("text"),
        edit_message_text=record("edit"), send_chat_action=AsyncMock(),
    )
    adapter._auto_tts_default = True

    def synthesize(*, text, output_path):
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"OggS")  # The recording Bot API never decodes or uploads it.
        return json.dumps({"success": True, "file_path": output_path})

    monkeypatch.setattr(tts_tool, "check_tts_requirements", lambda: True)
    monkeypatch.setattr(tts_tool, "text_to_speech_tool", synthesize)
    monkeypatch.setattr("plugins.platforms.telegram.adapter._probe_voice_duration_seconds", lambda _: None)
    event = MessageEvent(
        text="hello", message_type=MessageType.VOICE, message_id="42", reply_to_message_id="17",
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="123", chat_type="dm", user_id="123"),
    )
    return home, adapter, event, operations


def assert_audio_then_text(adapter, operations, *, anchor=42):
    assert [kind for kind, _ in operations] == ["voice", "text"]
    voice, text = (kwargs for _, kwargs in operations)
    assert voice["caption"] is None
    assert voice["reply_to_message_id"] == anchor
    assert text["text"] == adapter.format_message(ANSWER)
    assert text["parse_mode"] == "MarkdownV2"


@pytest.mark.asyncio
@pytest.mark.parametrize("caller", ["base", "settled"])
@pytest.mark.parametrize("topic", [None, "dm", "group"])
async def test_voice_note_uses_captionless_anchored_voice_and_separate_rich_text(telegram_turn, caller, topic):
    _, adapter, event, operations = telegram_turn
    if topic is not None:
        event.source.chat_type = topic
        event.source.thread_id = "73"
    session_key = build_session_key(event.source)
    if caller == "base":
        async def answer(_event):
            return ANSWER

        adapter.set_message_handler(answer)
        await adapter._process_message_background(event, session_key)
    else:
        from gateway.session_ingress import deliver_response

        assert await deliver_response(adapter, event, session_key, ANSWER)

    assert_audio_then_text(adapter, operations)
    if topic is not None:
        assert all(kwargs["message_thread_id"] == 73 for _, kwargs in operations)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["local", "proxy"])
@pytest.mark.parametrize("voice_mode", ["audio_first", "off", "voice_only", "default", "failed_synthesis"])
async def test_streaming_typed_turn_respects_audio_first_eligibility(telegram_turn, monkeypatch, route, voice_mode):
    import gateway.run as gateway_run

    home, adapter, event, operations = telegram_turn
    event.message_type = MessageType.TEXT
    session_key = build_session_key(event.source)
    runner = _make_runner(adapter)
    runner.config.streaming = StreamingConfig(enabled=True, transport="edit", cursor="", buffer_threshold=1)
    if voice_mode in {"off", "voice_only"}:
        runner._apply_voice_mode(adapter, runner._voice_key_for_source(event.source), event.source.chat_id, voice_mode)
    if voice_mode == "failed_synthesis":
        from tools import tts_tool

        monkeypatch.setattr(tts_tool, "text_to_speech_tool", lambda **_: '{"success":false,"error":"offline fixture"}')

    async def answer(request):
        result = await runner._run_agent(
            message=request.text, context_prompt="", history=[], source=request.source,
            session_id="session-1", session_key=session_key, event_message_id=request.message_id,
            inbound_message_id=request.message_id, message_type=request.message_type,
        )
        assert result["final_response"] == ANSWER
        return await runner._hmwa_deliver_turn_response(
            request, request.source, SimpleNamespace(session_id="session-1"), session_key, None,
            result, result["messages"], ANSWER, "", False,
        )

    adapter.set_message_handler(answer)
    model_reply = Text(ANSWER, chunk_chars=5, delay_per_chunk=0.04)
    with FakeLLMServer([model_reply], aux=[model_reply] if route == "proxy" else None) as server:
        layout = "default" if voice_mode == "default" else "audio_first"
        write_hermes_home(home, server.base_url, extra_config=(
            f"voice:\n  reply_layout: {layout}\n"
            "models_dev:\n  url: http://127.0.0.1:9/api.json\n"
            "updates:\n  check: false\n"
        ))
        if route == "proxy":
            runner._get_proxy_url = lambda: server.base_url.removesuffix("/v1")
        monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {
            "api_key": "sk-fake-e2e", "base_url": server.base_url, "provider": "custom", "api_mode": "chat_completions",
        })
        await adapter._process_message_background(event, session_key)

    if voice_mode == "audio_first":
        assert_audio_then_text(adapter, operations)
    elif voice_mode == "failed_synthesis":
        assert all(kind == "text" for kind, _ in operations)
        assert operations[0][1]["text"] == adapter.format_message(ANSWER)
        assert sum("offline fixture" in kwargs["text"] for _, kwargs in operations) == 1
    else:
        kinds = [kind for kind, _ in operations]
        assert kinds[0] == "text" and "edit" in kinds  # Actually streamed, not just a final send.
        assert kinds.count("voice") == (1 if voice_mode == "default" else 0)


@pytest.mark.asyncio
async def test_busy_voice_note_uses_its_own_request_in_durable_fifo(telegram_turn, monkeypatch, tmp_path):
    from dataclasses import replace

    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_results import execution_result
    from persistence_assembly import close_stores_under
    from tests.waiting import async_wait_until

    _, adapter, first, operations = telegram_turn
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "123")
    first.text = "first"
    second = replace(first, text="second", message_id="43")
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    adapter.gateway_runner, runner.adapters = runner, {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="audio-first")
    runner._wire_adapter_handlers(adapter)
    runner._apply_voice_mode(adapter, runner._voice_key_for_source(first.source), first.source.chat_id, "voice_only")
    started, release = asyncio.Event(), asyncio.Event()
    seen = []

    async def agent_turn(event, _source, quick_key, _generation):
        await runner._mark_durable_active_turn(event, quick_key)
        seen.append((event.text, event.message_id))
        if event.text == "first":
            started.set()
            await asyncio.wait_for(release.wait(), timeout=10)
        execution = execution_result.get()
        assert execution is not None
        execution["result"] = {"final_response": ANSWER, "messages": []}
        return ANSWER

    monkeypatch.setattr(runner, "_handle_message_with_agent", agent_turn)
    try:
        await adapter.handle_message(first)
        await asyncio.wait_for(started.wait(), timeout=10)
        await asyncio.wait_for(adapter.handle_message(second), timeout=10)
        assert second._busy_observed is True
        assert seen == [("first", "42")]
        release.set()
        await async_wait_until(lambda: len(seen) == 2 and not adapter._background_tasks,
                               timeout=15, what="queued Telegram voice reply")
        assert seen == [("first", "42"), ("second", "43")]
        assert len(operations) == 4
        assert_audio_then_text(adapter, operations[:2], anchor=42)
        assert_audio_then_text(adapter, operations[2:], anchor=43)
    finally:
        release.set()
        await asyncio.gather(*adapter._background_tasks, return_exceptions=True)
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["synthesis", "send", "deleted_anchor", "other_request"])
@pytest.mark.parametrize("caller", ["base", "settled"])
async def test_voice_failure_keeps_full_written_answer(telegram_turn, monkeypatch, failure, caller):
    from telegram.error import BadRequest

    from gateway.session_ingress import deliver_response
    from tools import tts_tool

    _, adapter, event, operations = telegram_turn
    if failure == "synthesis":
        monkeypatch.setattr(tts_tool, "text_to_speech_tool", lambda **_: '{"success":false,"error":"offline fixture"}')
    elif failure == "deleted_anchor":
        event.source.thread_id = "73"
        adapter._bot.send_voice = AsyncMock(side_effect=BadRequest("Message to be replied not found"))
    elif failure == "other_request":
        event.ledger_message_id = "43"
    else:
        adapter._bot.send_voice = AsyncMock(side_effect=BadRequest("Voice fixture refused"))

    session_key = build_session_key(event.source)
    if caller == "base":
        adapter.set_message_handler(AsyncMock(return_value=ANSWER))
        await adapter._process_message_background(event, session_key)
    else:
        assert await deliver_response(adapter, event, session_key, ANSWER)

    if failure in {"send", "deleted_anchor"}:
        adapter._bot.send_voice.assert_awaited_once()
        assert adapter._bot.send_voice.await_args_list[0].kwargs["reply_to_message_id"] == 42
    assert [kwargs["text"] for kind, kwargs in operations if kind == "text"].count(adapter.format_message(ANSWER)) == 1
    assert all(kind != "voice" for kind, _ in operations)


async def _deliver_timed_turn(adapter, event, caller, response=ANSWER):
    from gateway.session_ingress import _hand_back_delivery_choice, deliver_response

    session_key = build_session_key(event.source)
    if caller == "settled":
        assert await deliver_response(adapter, event, session_key, response)
        return
    runner = None
    if caller == "runner":
        event.message_type = MessageType.TEXT
        runner = _make_runner(adapter)
        runner._apply_voice_mode(adapter, runner._voice_key_for_source(event.source), event.source.chat_id, "all")

    async def answer(request):
        if runner is None:
            return response
        executed = replace(request)  # the native waiter and authority use distinct events
        result = await runner._hmwa_deliver_turn_response(
            executed, executed.source, SimpleNamespace(session_id="session-1"), session_key,
            None, {}, [], response, "", False,
        )
        _hand_back_delivery_choice(executed, request)
        return result

    adapter.set_message_handler(answer)
    await adapter._process_message_background(event, session_key)


@pytest.mark.asyncio
@pytest.mark.parametrize("caller", ["base", "settled", "runner"])
async def test_audio_first_voice_refusal_warns_once_per_streak_after_text(telegram_turn, caller):
    from telegram.error import BadRequest, TimedOut

    _, adapter, event, operations = telegram_turn
    accept_voice = adapter._bot.send_voice
    outcomes = iter([BadRequest("Voice fixture refused"), TimedOut(), BadRequest("Voice fixture refused"),
                     None, BadRequest("Voice fixture refused")])

    async def upload(**kwargs):
        if error := next(outcomes):
            operations.append(("refused", kwargs))
            raise error
        return await accept_voice(**kwargs)

    adapter._bot.send_voice = upload
    for message_id in range(42, 47):
        await _deliver_timed_turn(adapter, replace(event, message_id=str(message_id)), caller)

    answer = adapter.format_message(ANSWER)
    visible = ["answer" if kwargs["text"] == answer else
               "warning" if "Voice fixture refused" in kwargs["text"] else "unexpected text"
               for kind, kwargs in operations if kind == "text"]
    assert visible == ["answer", "warning", "answer", "answer", "answer", "answer", "warning"]
    assert [kwargs["reply_to_message_id"] for kind, kwargs in operations if kind != "text"] == list(range(42, 47))


@pytest.mark.asyncio
@pytest.mark.parametrize("caller", ["base", "settled"])
async def test_audio_first_voice_flood_recovers_only_written_answer(telegram_turn, monkeypatch, caller):
    import time

    from telegram.error import RetryAfter

    from gateway import delivery_ledger, run_startup
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_ingress import deliver_response
    from persistence_assembly import close_stores_under

    home, adapter, event, operations = telegram_turn
    runner = GatewayRunner(GatewayConfig(sessions_dir=home / "sessions"))
    adapter.gateway_runner, runner.adapters = runner, {Platform.TELEGRAM: adapter}
    runner._running = True  # exercise the timer with an offline runner (no startup or transports)
    upload = adapter._bot.send_voice = AsyncMock(side_effect=RetryAfter(90))
    loop = asyncio.get_running_loop()
    monotonic = loop.time
    elapsed = 0
    monkeypatch.setattr(loop, "time", lambda: monotonic() + elapsed)
    clock = SimpleNamespace(time=lambda: time.time() + elapsed)
    monkeypatch.setattr(delivery_ledger, "time", clock)
    monkeypatch.setattr(run_startup, "time", clock)

    try:
        if caller == "base":
            await _deliver_timed_turn(adapter, event, caller)
        else:
            assert not await deliver_response(adapter, event, build_session_key(event.source), ANSWER)
        assert operations == []  # no text reached the Bot API during the chat-wide flood window
        assert adapter._send_flood_cooldown_remaining(event.source.chat_id) > 0
        assert await runner._redeliver_failed_obligations_for_platform(Platform.TELEGRAM) == 0
        task, = runner._flood_redelivery_tasks.values()

        elapsed = 100  # expire both the adapter's window and the ledger's due time
        runner._schedule_flood_redelivery(Platform.TELEGRAM)
        await asyncio.wait_for(asyncio.shield(task), timeout=5)
        text, = operations
        assert text[0] == "text"
        assert adapter.format_message(ANSWER) in text[1]["text"]
        assert text[1]["parse_mode"] == "MarkdownV2"
        assert not delivery_ledger.pending_retries()
        assert await runner._redeliver_failed_obligations_for_platform(Platform.TELEGRAM) == 0
        upload.assert_awaited_once()
        assert not adapter._background_tasks
    finally:
        tasks = list(getattr(runner, "_flood_redelivery_tasks", {}).values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if flush := adapter.__dict__.get("_telegram_send_cooldown_flush"):
            await flush
        close_stores_under(home)


@pytest.mark.asyncio
@pytest.mark.parametrize("message_type", [MessageType.VOICE, MessageType.TEXT])
@pytest.mark.parametrize("refused", [False, True])
async def test_audio_first_legacy_recursive_drain(telegram_turn, monkeypatch, message_type, refused):
    import gateway.run as gateway_run
    from telegram.error import BadRequest

    from gateway.config import GatewayConfig
    from persistence_assembly import close_stores_under

    home, adapter, opener, operations = telegram_turn
    first = replace(opener, text="First request", message_type=message_type)
    second = replace(opener, text="Second request", message_id="43", message_type=MessageType.TEXT)
    second_answer = "**Second answer:** `complete`."
    runner = gateway_run.GatewayRunner(GatewayConfig(sessions_dir=home / "sessions"))
    runner.adapters = {Platform.TELEGRAM: adapter}
    session_key = runner._session_key_for_source(first.source)
    runner._apply_voice_mode(adapter, runner._voice_key_for_source(first.source), first.source.chat_id,
                             "voice_only" if message_type == MessageType.VOICE else "all")
    if refused:
        async def reject_voice(**kwargs):
            operations.append(("refused", kwargs))
            raise BadRequest("Voice fixture refused")

        adapter._bot.send_voice = reject_voice

    async def answer(request):
        generation = runner._begin_session_run_generation(session_key)
        runner._enqueue_fifo(session_key, second, adapter)
        result = await runner._run_agent(
            message=request.text, context_prompt="", history=[], source=request.source,
            session_id="legacy-audio-first", session_key=session_key, run_generation=generation,
            event_message_id=runner._reply_anchor_for_event(request), inbound_message_id=request.message_id,
            message_type=request.message_type,
        )
        assert result["queued_terminal_inbound_id"] == "43"
        assert result["final_response"] == second_answer
        request.ledger_message_id = result["queued_terminal_inbound_id"]
        return await runner._hmwa_deliver_turn_response(
            request, request.source, SimpleNamespace(session_id="legacy-audio-first"), session_key,
            generation, result, result["messages"], second_answer, "", False,
        )

    adapter.set_message_handler(answer)
    try:
        with FakeLLMServer([Text(ANSWER), Text(second_answer)]) as server:
            write_hermes_home(home, server.base_url, extra_config=(
                "voice:\n  reply_layout: audio_first\n"
                "models_dev:\n  url: http://127.0.0.1:9/api.json\n"
                "updates:\n  check: false\n"
            ))
            monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {
                "api_key": "sk-fake-e2e", "base_url": server.base_url, "provider": "custom", "api_mode": "chat_completions",
            })
            await adapter._process_message_background(first, session_key)
            assert [req["messages"][-1]["content"].split("\n\n", 1)[0]
                    for req in server.main_requests()] == [first.text, second.text]
    finally:
        close_stores_under(home)

    assert [kind for kind, _ in operations] == (["refused", "text", "text", "text"] if refused else ["voice", "text", "text"])
    voice, first_text = (payload for _, payload in operations[:2])
    assert voice["caption"] is None and voice["reply_to_message_id"] == 42
    assert first_text["reply_to_message_id"] == 42
    assert first_text["text"] == adapter.format_message(ANSWER)
    if refused:
        assert "Voice fixture refused" in operations[2][1]["text"]
    assert operations[-1][1]["text"] == adapter.format_message(second_answer)
    assert all(payload["parse_mode"] == "MarkdownV2" for kind, payload in operations if kind == "text")


@pytest.mark.asyncio
@pytest.mark.parametrize("caller", ["base", "settled", "runner"])
@pytest.mark.parametrize("stall", ["synthesis", "upload"])
async def test_audio_first_timeout_keeps_full_written_answer(telegram_turn, monkeypatch, stall, caller):
    from gateway.platforms import base_auto_tts
    from tools import tts_tool

    _, adapter, event, operations = telegram_turn
    monkeypatch.setattr(base_auto_tts, "AUDIO_FIRST_TIMEOUT_SECONDS", 0.25, raising=False)
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
    jobs = []
    submit = ThreadPoolExecutor.submit

    def track_job(pool, fn, /, *args, **kwargs):
        job = submit(pool, fn, *args, **kwargs)
        jobs.append(job)
        return job

    monkeypatch.setattr(ThreadPoolExecutor, "submit", track_job)
    started, release_thread, release_upload = asyncio.Event(), Event(), asyncio.Event()
    release_warning, answer_seen = asyncio.Event(), asyncio.Event()
    paths = []
    make_audio = tts_tool.text_to_speech_tool
    send_voice, send_message = adapter._bot.send_voice, adapter._bot.send_message

    def synthesize(*, text, output_path):
        requested = Path(output_path)
        paths.append(requested)
        if stall == "synthesis":
            loop.call_soon_threadsafe(started.set)
            assert release_thread.wait(10)
            # Model late multipart output and a format sidecar that isn't returned by the tool.
            paths.extend(requested.with_name(f"{requested.stem}{suffix}")
                         for suffix in (".chunk001.ogg", ".part01.ogg", ".mp3"))
            for path in paths[1:]:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"OggS")
        return make_audio(text=text, output_path=output_path)

    async def upload(**kwargs):
        if stall == "upload":
            started.set()
            await release_upload.wait()
        return await send_voice(**kwargs)

    async def send_text(**kwargs):
        if "speech took too long" in kwargs["text"]:
            await release_warning.wait()
        result = await send_message(**kwargs)
        if kwargs["text"] == adapter.format_message(ANSWER):
            answer_seen.set()
        return result

    monkeypatch.setattr(tts_tool, "text_to_speech_tool", synthesize)
    adapter._bot.send_voice = upload
    adapter._bot.send_message = send_text
    delivery = asyncio.create_task(_deliver_timed_turn(adapter, event, caller))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        # Keep speech and its diagnostic stalled until we've observed the written answer.
        try:
            await asyncio.wait_for(answer_seen.wait(), timeout=2)
        except TimeoutError:
            pytest.fail("full written answer was withheld while speech was stalled")
        answers = [kwargs for kind, kwargs in operations if kind == "text"
                   and kwargs["text"] == adapter.format_message(ANSWER)]
        assert len(answers) == 1
        assert answers[0]["parse_mode"] == "MarkdownV2"
    finally:
        release_thread.set()
        release_upload.set()
        release_warning.set()
        await asyncio.wait_for(delivery, timeout=5)
        # Join the actual executor jobs, not their cancelled asyncio waiters.
        await asyncio.wait_for(asyncio.gather(*(asyncio.wrap_future(job) for job in jobs)), timeout=5)
        if adapter._background_tasks:
            await asyncio.wait_for(asyncio.gather(*adapter._background_tasks), timeout=5)
    assert all(kind != "voice" for kind, _ in operations)
    assert sum("speech took too long" in kwargs["text"] for kind, kwargs in operations if kind == "text") == 1
    assert paths and not any(path.exists() for path in paths)


@pytest.mark.asyncio
async def test_audio_first_timeout_before_speech_worker_dispatch(telegram_turn, monkeypatch):
    from gateway.platforms import base_auto_tts
    from tools import tts_tool

    home, adapter, event, operations = telegram_turn
    requested = home / "existing.ogg"
    requested.write_bytes(b"unowned")
    monkeypatch.setattr(base_auto_tts, "AUDIO_FIRST_TIMEOUT_SECONDS", 0.25)
    monkeypatch.setattr(base_auto_tts, "build_auto_tts_output_path", lambda _platform: str(requested))
    make_audio = tts_tool.text_to_speech_tool
    calls = []

    def synthesize(**kwargs):
        calls.append(kwargs)
        return make_audio(**kwargs)

    monkeypatch.setattr(tts_tool, "text_to_speech_tool", synthesize)
    release = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        monkeypatch.setattr(base_auto_tts, "_speech_pool", pool)
        occupier = pool.submit(release.wait, 10)
        try:
            await asyncio.wait_for(_deliver_timed_turn(adapter, event, "base"), timeout=3)
            assert operations[0][1]["text"] == adapter.format_message(ANSWER)
            assert "speech took too long" in operations[1][1]["text"]
            assert not list(home.glob("audio-first-*"))
        finally:
            release.set()
            assert await asyncio.wrap_future(occupier)
    assert not calls
    assert requested.read_bytes() == b"unowned"


@pytest.mark.asyncio
@pytest.mark.parametrize("upload_times_out", [False, True])
async def test_long_answer_stays_complete_with_audio_first(telegram_turn, monkeypatch, upload_times_out):
    from gateway.platforms import base_auto_tts
    from tools import tts_tool

    _, adapter, event, operations = telegram_turn
    # A many-minute spoken answer and enough text to need several Telegram messages.
    words = [f"step{index:04d}" for index in range(1000)]
    response = " ".join(words)
    make_audio = tts_tool.text_to_speech_tool
    spoken = []

    def synthesize(*, text, output_path):
        spoken.extend(text.split())
        path, error = tts_tool._resolve_output_base(output_path, "edge", None, True)
        assert error is None
        return make_audio(text=text, output_path=str(path))

    monkeypatch.setattr(tts_tool, "text_to_speech_tool", synthesize)
    monkeypatch.setattr("plugins.platforms.telegram.adapter._probe_voice_duration_seconds", lambda _: 480)
    if upload_times_out:
        async def stall_upload(**_):
            await asyncio.Event().wait()

        monkeypatch.setattr(base_auto_tts, "AUDIO_FIRST_TIMEOUT_SECONDS", 0.25)
        adapter._bot.send_voice = stall_upload

    await asyncio.wait_for(_deliver_timed_turn(adapter, event, "base", response), timeout=5)
    if adapter._background_tasks:
        await asyncio.wait_for(asyncio.gather(*adapter._background_tasks), timeout=5)
    assert spoken == words
    text = [kwargs["text"] for kind, kwargs in operations if kind == "text" and kwargs["text"].startswith("step")]
    assert len(text) > 1
    assert [word for chunk in text for word in re.sub(r" \\\(\d+/\d+\\\)$", "", chunk).split()] == words
    if upload_times_out:
        assert all(kind != "voice" for kind, _ in operations)
    else:
        kind, voice = operations[0]
        assert kind == "voice" and voice["duration"] == 480 and voice["caption"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("caller", ["base", "runner"])
async def test_default_voice_reply_does_not_use_audio_first_deadline(telegram_turn, monkeypatch, caller):
    from gateway.platforms import base_auto_tts

    home, adapter, event, operations = telegram_turn
    (home / "config.yaml").write_text("voice:\n  reply_layout: default\n", encoding="utf-8")
    monkeypatch.setattr(base_auto_tts, "AUDIO_FIRST_TIMEOUT_SECONDS", 0)
    await _deliver_timed_turn(adapter, event, caller)
    if caller == "base":
        assert [kind for kind, _ in operations] == ["voice"]
        assert operations[0][1]["caption"] == adapter.format_message(ANSWER)
    else:
        assert_audio_then_text(adapter, operations)


@pytest.mark.asyncio
async def test_audio_first_voice_flood_refusal_is_not_deferred(telegram_turn, tmp_path):
    from telegram.error import RetryAfter

    _, adapter, event, operations = telegram_turn
    voice = tmp_path / "narration.ogg"
    voice.write_bytes(b"OggS")
    adapter._bot.send_voice = AsyncMock(side_effect=RetryAfter(90))
    result = await adapter.send_voice(event.source.chat_id, str(voice), reply_to="42",
                                      metadata={"_telegram_audio_first": True})
    assert not result.success
    assert result.retry_after == 90
    assert adapter._send_flood_cooldown_remaining(event.source.chat_id)
    assert not adapter._background_tasks
    assert not operations
