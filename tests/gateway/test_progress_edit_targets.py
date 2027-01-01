"""Moving edit targets across current, closed, overflow and uncertain progress bubbles."""

import asyncio
import queue
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway import plugin_messages
from gateway.platforms.base import SendResult
from gateway.run_turn_progress import GatewayTurnProgressMixin
from plugins.platforms.signal.adapter import SignalAdapter
from tests.gateway.test_run_edit_capabilities import _RecordingSignalAdapter


def _progress(results=(), *, chains=True):
    loop = GatewayTurnProgressMixin()
    loop._ctx = SimpleNamespace(
        source=SimpleNamespace(chat_id="chat"), _progress_metadata={}, _progress_reply_to=None,
        _cleanup_progress=False, _run_still_current=lambda: True, progress_grouping="accumulate",
        agent_holder=[SimpleNamespace(is_interrupted=False)], progress_queue=queue.Queue(),
        last_progress_msg=[None], repeat_count=[0],
    )
    adapter = SimpleNamespace(
        name="fake", EDIT_RESULT_ID_IS_NEXT_TARGET=chains, REQUIRES_EDIT_FINALIZE=False,
        edit_message=AsyncMock(side_effect=results),
        send=AsyncMock(return_value=SendResult(success=True, message_id="new-bubble")),
    )
    st = loop._ProgressEditState(adapter, ["first", "second"], "original", True, len, 4000, False)
    return loop, st


@pytest.mark.asyncio
@pytest.mark.parametrize("grouping", ["accumulate", "latest"])
async def test_shown_uses_the_next_target_so_unchanged_progress_is_not_edited_again(grouping):
    loop, st = _progress([SendResult(success=True, message_id="fresh")])
    loop._ctx.progress_grouping = grouping

    await loop._progress_send_or_edit(st, "second")
    await loop._flush_progress_edit(st)
    if grouping == "latest":
        await loop._progress_send_or_edit(st, "second")

    assert st.shown == ("fresh", "first\nsecond")
    assert st.adapter.edit_message.await_count == 1
    assert st.progress_msg_id == "fresh"


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "flood", "partial", "unconfirmed"])
async def test_closed_bubble_edit_never_retargets_the_current_bubble(outcome):
    result = {
        "success": SendResult(success=True, message_id="closed-fresh"),
        "flood": SendResult(success=False, error="flood_control:5", retry_after=5),
        "partial": SendResult(success=False, message_id="partial", raw_response={
            "partial_overflow": True, "delivered_prefix": "closed text"}),
        "unconfirmed": SendResult(success=False, raw_response={"partial_overflow": True, "ambiguous": True}),
    }[outcome]
    loop, st = _progress([result])
    st.owed_bubbles = [("closed", "closed text")]
    st.progress_msg_id, st.progress_lines = "current", ["current text"]

    await loop._deliver_flood_pending_progress(st)

    assert st.progress_msg_id == "current"
    if outcome in {"flood", "unconfirmed"}:
        assert st.owed_bubbles == [("closed", "closed text")]
    else:
        assert not st.owed_bubbles
    st.adapter.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_closed_bubble_receives_the_target_from_its_last_confirmed_edit():
    loop, st = _progress([
        SendResult(success=True, message_id="fresh"),
        SendResult(success=False, error="flood_control:5", retry_after=5),
        SendResult(success=True, message_id="freshest"),
    ])
    await loop._progress_send_or_edit(st, "second")
    st.progress_lines.append("third")
    await loop._progress_send_or_edit(st, "third")
    loop._reset_progress_bubble(st)
    st.progress_msg_id, st.progress_lines = "current", ["current text"]
    st.flood_until = 0

    await loop._deliver_flood_pending_progress(st)

    assert [c.kwargs["message_id"] for c in st.adapter.edit_message.await_args_list] == [
        "original", "fresh", "fresh"]
    assert st.progress_msg_id == "current"
    assert not st.owed_bubbles


@pytest.mark.asyncio
async def test_overflow_roll_edits_the_fresh_target_then_tracks_the_new_bubble():
    loop, st = _progress([
        SendResult(success=True, message_id="fresh"),
        SendResult(success=True, message_id="rolled-head"),
        SendResult(success=True, message_id="new-fresh"),
    ])
    st.progress_lines = ["head"]
    await loop._progress_send_or_edit(st, "head")
    st._PROGRESS_TEXT_LIMIT = 12
    st.progress_lines += ["new", "long tail"]

    assert await loop._roll_progress_overflow_if_needed(st)
    st.progress_lines.append("end")
    await loop._progress_send_or_edit(st, "end")
    await loop._flush_progress_edit(st)

    assert [c.kwargs["message_id"] for c in st.adapter.edit_message.await_args_list] == [
        "original", "fresh", "new-bubble"]
    assert st.progress_msg_id == "new-fresh"
    assert [c.kwargs["content"] for c in st.adapter.send.await_args_list] == ["long tail"]


@pytest.mark.asyncio
async def test_unconfirmed_edit_retries_the_last_confirmed_target_not_the_failed_result_id():
    loop, st = _progress([
        SendResult(success=True, message_id="fresh"),
        SendResult(success=False, message_id="unconfirmed", raw_response={"partial_overflow": True, "ambiguous": True}),
        SendResult(success=True, message_id="freshest"),
    ])
    await loop._progress_send_or_edit(st, "second")
    st.progress_lines.append("third")
    await loop._progress_send_or_edit(st, "third")
    await loop._deliver_flood_pending_progress(st)
    await loop._flush_progress_edit(st)

    assert [c.kwargs["message_id"] for c in st.adapter.edit_message.await_args_list] == [
        "original", "fresh", "fresh"]
    assert st.shown == ("freshest", "first\nsecond\nthird")
    st.adapter.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_partial_progress_retires_the_head_and_keeps_only_the_unsent_tail():
    partial = SendResult(success=False, message_id="partial-head", raw_response={
        "partial_overflow": True, "delivered_prefix": "first\nsecond", "undelivered_chunks": ["third"]})
    loop, st = _progress([SendResult(success=True, message_id="fresh"), partial])
    st.adapter._resume_partial_send = AsyncMock(return_value=SendResult(success=True, message_id="tail"))
    await loop._progress_send_or_edit(st, "second")
    st.progress_lines.append("third")
    await loop._progress_send_or_edit(st, "third")

    assert st.progress_msg_id is None and not st.progress_lines
    assert st.owed_tail is partial
    await loop._deliver_flood_pending_progress(st)
    assert st.owed_tail is None
    assert st.progress_msg_id is None  # a sent tail does not revive the edited head
    assert [c.kwargs["message_id"] for c in st.adapter.edit_message.await_args_list] == ["original", "fresh"]
    st.adapter._resume_partial_send.assert_awaited_once()
    st.adapter.send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["tick", "flush", "closed", "overflow"])
async def test_signal_missing_edit_timestamp_retires_the_update_without_repeating_it(monkeypatch, path):
    monkeypatch.setenv("SIGNAL_GROUP_ALLOWED_USERS", "")
    adapter = _RecordingSignalAdapter()
    loop, st = _progress()
    loop._ctx.source.chat_id = "+155****4567"
    st.adapter = adapter
    st.progress_msg_id = "1712345678000"

    async def missing_timestamp(method, params, **kwargs):
        if method == "send":
            adapter.rpc_sends.append(dict(params))
        return {}

    adapter._rpc = missing_timestamp
    if path == "closed":
        st.owed_bubbles = [(st.progress_msg_id, "first\nsecond")]
        st.progress_msg_id, st.progress_lines = "1712345678999", ["new text"]
        await loop._deliver_flood_pending_progress(st)
    elif path == "overflow":
        st._PROGRESS_TEXT_LIMIT = 8
        await loop._roll_progress_overflow_if_needed(st)
    elif path == "flush":
        await loop._flush_progress_edit(st)
    else:
        await loop._progress_send_or_edit(st, "second")
    if path != "closed":
        await loop._flush_progress_edit(st)
    for _ in range(6):
        await loop._deliver_flood_pending_progress(st)

    assert sum("editTimestamp" in params for params in adapter.rpc_sends) == 1
    assert sum("editTimestamp" not in params for params in adapter.rpc_sends) == (1 if path == "overflow" else 0)
    assert adapter.rpc_sends[0]["editTimestamp"] == 1712345678000
    assert not st.owed_bubbles


@pytest.mark.asyncio
async def test_signal_oversized_edit_falls_back_once_without_opening_a_retry_window(monkeypatch):
    monkeypatch.setenv("SIGNAL_GROUP_ALLOWED_USERS", "")
    adapter = _RecordingSignalAdapter()
    loop, st = _progress()
    loop._ctx.source.chat_id = "+155****4567"
    st.adapter, st.progress_msg_id = adapter, "1712345678000"
    st.progress_lines = ["old " + "🚀" * 4000, "new line"]

    await loop._progress_send_or_edit(st, "new line")
    await loop._flush_progress_edit(st)
    for _ in range(6):
        await loop._deliver_flood_pending_progress(st)

    assert adapter.rpc_sends == [{"account": adapter.account, "message": "new line", "recipient": ["+155****4567"]}]
    assert not st.can_edit
    assert not st.flood_pending


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_timestamp", [False, True])
async def test_real_signal_heartbeat_chains_three_edits_or_retires_a_lost_handle(monkeypatch, missing_timestamp):
    from contextlib import suppress
    from unittest.mock import MagicMock

    from gateway.config import Platform
    from gateway.run import GatewayRunner
    from gateway.turn_context import TurnContext

    monkeypatch.setenv("SIGNAL_GROUP_ALLOWED_USERS", "")
    monkeypatch.setenv("HERMES_AGENT_NOTIFY_INTERVAL", "0.01")
    runner = object.__new__(GatewayRunner)
    runner._running_agents = {}
    runner._draining = runner._restart_requested = False
    adapter = _RecordingSignalAdapter()
    edited = asyncio.Event()

    async def rpc(method, params, **kwargs):
        if method != "send":
            return {}
        adapter.rpc_sends.append(dict(params))
        if "editTimestamp" in params:
            if missing_timestamp or len(adapter.rpc_sends) == 4:
                edited.set()
            if missing_timestamp:
                return {}
        return {"timestamp": 1712345678000 + len(adapter.rpc_sends)}

    adapter._rpc = rpc
    runner._delivery_adapter_for = lambda source: adapter
    runner._agent_activity_summary = lambda agent: None
    agent = SimpleNamespace()
    runner._running_agents["heartbeat"] = agent
    ctx = TurnContext(source=SimpleNamespace(chat_id="+155****4567", platform=Platform.SIGNAL), session_key="heartbeat")
    ctx.agent_holder[0] = agent
    disp = MagicMock()
    disp._display_surface_mode.return_value = "on"
    disp.resolve_display_setting.return_value = False
    task = asyncio.create_task(runner._run_agent_notify_long_running(disp, ctx, [None]))
    try:
        await asyncio.wait_for(edited.wait(), 5)
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    edits = [params["editTimestamp"] for params in adapter.rpc_sends if "editTimestamp" in params]
    assert edits == ([1712345678001] if missing_timestamp else [1712345678001, 1712345678002, 1712345678003])
    assert sum("editTimestamp" not in params for params in adapter.rpc_sends) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["lands", "refused", "hangs"])
async def test_turn_end_during_an_edit_never_edits_the_old_target_again(monkeypatch, outcome):
    monkeypatch.setattr("gateway.run_turn_progress._CANCELLED_EDIT_WAIT_SECONDS", 0.05)
    loop, st = _progress()
    started, release, targets = asyncio.Event(), asyncio.Event(), []

    async def edit_message(chat_id, message_id, content):
        targets.append((message_id, content))
        started.set()
        await release.wait()
        return SendResult(success=outcome != "refused", message_id=f"fresh-{len(targets)}")

    st.adapter.edit_message = edit_message
    tick = asyncio.create_task(loop._progress_send_or_edit(st, "second"))
    await started.wait()
    tick.cancel()
    if outcome != "hangs":
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await tick
    release.set()
    loop._ctx.progress_queue.put("third")
    await loop._drain_progress_on_cancel(st)

    expected = [("original", "first\nsecond")]
    if outcome == "lands":
        expected.append(("fresh-1", "first\nsecond\nthird"))
    assert targets == expected
    st.adapter.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_overflow_keeps_a_full_bubble_and_edits_the_newest_one_it_has_a_handle_for():
    loop, st = _progress([SendResult(success=True, message_id="newer")])
    st._PROGRESS_TEXT_LIMIT, st.shown = 8, ("original", "first")
    st.progress_lines = ["first", "second", "third"]
    st.adapter.send.side_effect = [SendResult(success=True, message_id=None), SendResult(success=True, message_id="new")]

    await loop._roll_progress_overflow_if_needed(st)
    line = loop._progress_absorb(st, "4")
    await loop._progress_send_or_edit(st, line)

    assert [c.kwargs["content"] for c in st.adapter.send.await_args_list] == ["second", "third"]
    assert [(c.kwargs["message_id"], c.kwargs["content"]) for c in st.adapter.edit_message.await_args_list] == [
        ("new", "third\n4")]


@pytest.mark.asyncio
async def test_overflow_bubbles_without_an_edit_handle_are_not_sent_again():
    loop, st = _progress()
    st.progress_msg_id, st._PROGRESS_TEXT_LIMIT = None, 8
    st.adapter.send.return_value = SendResult(success=True, message_id=None)

    await loop._roll_progress_overflow_if_needed(st)
    line = loop._progress_absorb(st, "third")
    if not await loop._roll_progress_overflow_if_needed(st):
        await loop._progress_send_or_edit(st, line)

    assert [c.kwargs["content"] for c in st.adapter.send.await_args_list] == ["first", "second", "third"]


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_after, wait", [(4, 4.0), (None, 60.0)])
async def test_rate_limited_signal_edit_waits_and_repeats_instead_of_sending(monkeypatch, retry_after, wait):
    monkeypatch.setenv("SIGNAL_GROUP_ALLOWED_USERS", "")
    adapter = _RecordingSignalAdapter()
    replies = [
        {"error": {"code": -5, "message": "Failed to send: [429] rate limited", "data": {"response": {"results": [
            {"type": "RATE_LIMIT_FAILURE", "retryAfterSeconds": retry_after}]}}}},
        {"result": {"timestamp": 1712345678001}},
    ]
    posted = []

    async def post_rpc(_client, _url, payload, _timeout):
        if payload["method"] != "send":
            return {"result": {}}
        posted.append(payload["params"])
        return replies.pop(0)

    monkeypatch.setattr("plugins.platforms.signal.adapter.post_rpc", post_rpc)
    adapter._rpc = SignalAdapter._rpc.__get__(adapter)
    adapter.client = object()
    loop, st = _progress()
    loop._ctx.source.chat_id = "+15550004567"
    st.adapter, st.progress_msg_id = adapter, "1712345678000"

    before = time.monotonic()
    await loop._progress_send_or_edit(st, "second")
    assert st.can_edit and st.flood_pending
    assert st.flood_until - before == pytest.approx(wait, abs=1)
    await loop._deliver_flood_pending_progress(st)
    assert len(posted) == 1  # nothing goes out while the limit holds

    st.flood_until = 0.0
    await loop._deliver_flood_pending_progress(st)
    assert [params["editTimestamp"] for params in posted] == [1712345678000] * 2
    assert st.progress_msg_id == "1712345678001"


@pytest.mark.asyncio
async def test_plugin_edit_that_lost_its_timestamp_is_not_sent_a_second_time(monkeypatch):
    monkeypatch.setenv("SIGNAL_GROUP_ALLOWED_USERS", "")
    adapter = _RecordingSignalAdapter()
    target = plugin_messages.PostTarget(platform="signal", chat_id="+15550004567", adapter=adapter)
    first = await plugin_messages.post(target, "one", plugin_id="p")
    second = await plugin_messages.edit(target, first["message_id"], "two", plugin_id="p")
    assert second["message_id"] not in (None, first["message_id"])

    async def missing_timestamp(method, params, **kwargs):
        if method == "send":
            adapter.rpc_sends.append(dict(params))
        return {}

    adapter._rpc = missing_timestamp
    third = await plugin_messages.edit(target, second["message_id"], "three", plugin_id="p")

    assert third == {"ok": True, "message_id": None, "edited": True}
    assert [params["message"] for params in adapter.rpc_sends] == ["one", "two", "three"]
    assert str(adapter.rpc_sends[-1]["editTimestamp"]) == second["message_id"]
