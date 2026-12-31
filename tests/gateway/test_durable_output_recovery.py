"""Replay contract against real disk owners; every transport is synthetic.

The child interpreter reopens the spool/SQLite and runs the production recovery
sender. No parent-process adapter, pending queue, or ledger connection survives.
"""
import asyncio
from contextlib import ExitStack
import json
import os
import socket
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway import delivery_ledger as dl, shutdown_flush as spool
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from gateway.config import PlatformConfig
from gateway.platforms.base import _IMAGE_EXTS, SendResult
from gateway.platforms.base_delivery_ledger import deliver_adapter_turn_response
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.run_turn_runner import TurnRunner
from persistence.core.errors import StoreContention
from plugins.platforms.telegram.adapter import TelegramAdapter
from tests.gateway.durable_crash import run_crashing_child
from tests.gateway.test_active_turn_recovery import _make_db_store
from tests.gateway.test_durable_batch_transfer import inputs

pytest_plugins = ("tests.gateway.test_durable_batch_transfer",)


@pytest.mark.asyncio
async def test_uncertain_durable_queued_stream_stays_failed(world, tmp_path):
    adapter, source, key = world
    _, batch = inputs(source, key)
    attachment = tmp_path / "file.txt"
    attachment.write_text("deliverable", encoding="utf-8")
    adapter.send_document = AsyncMock(return_value=SendResult(success=True, message_id="file"))
    runner = runner_for(adapter)
    await runner._deliver_queued_first_response(
        f"unconfirmed final\nMEDIA:{attachment}", source, adapter, session_key=key,
        inbound_event=batch, text_already_delivered=True, metadata={},
        stream_consumer=SimpleNamespace(message_id="uncertain", delivery_uncertain=True))
    adapter._send_with_retry.assert_not_awaited()
    adapter.send_document.assert_not_awaited()
    with raw_holder(storage_handle(dl._scope().profile_dir))._read_ctx() as conn:
        rows = conn.execute("SELECT state, last_error FROM delivery_obligations").fetchall()
    assert len(rows) == 1
    assert rows[0][0] == "failed"
    assert "may not have landed" in rows[0][1]


class Crash(BaseException):
    """Simulate process death without being swallowed as a transport exception."""


def refuse_network(*args, **kwargs):
    raise AssertionError("network is forbidden in synthetic replay fixtures")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", refuse_network)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse_network)


def recovery_snapshot(home, simulate_dead_owner):
    os.environ["HERMES_HOME"] = home
    socket.socket.connect = refuse_network
    socket.socket.connect_ex = refuse_network
    sent, documents, images = [], [], []
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fixture", extra={}))

    async def send(chat_id, content, **kwargs):
        sent.append({"chat_id": chat_id, "content": content, **kwargs})
        return SendResult(success=True, message_id="recovery-text")

    async def document(**kwargs):
        if not Path(kwargs["file_path"]).is_file():
            return SendResult(success=False, error="missing attachment")
        documents.append(kwargs)
        return SendResult(success=True, message_id="recovery-file")

    async def send_images(**kwargs):
        images.extend(kwargs["images"])
        return SendResult(success=True, message_id="recovery-image")

    adapter.send_multiple_images = send_images
    adapter.send = send
    adapter._send_with_retry = send
    adapter.send_document = document
    runner = object.__new__(GatewayRunner)
    runner.adapters = {adapter.platform: adapter}
    runner._arm_flood_timers_for_waiting_rows = AsyncMock()
    # The simulated dead producer is still our live pytest parent. Only its
    # liveness probe is replaced; the real atomic claim and sender are exercised.
    if simulate_dead_owner:
        dl._owner_alive = lambda *args: False
    runner.session_store = _make_db_store(Path(home))
    try:
        resumed, ledgered = asyncio.run(runner._recover_unclean_sessions())
        assert not resumed
    finally:
        runner.session_store.close_all_db_handles()
    payloads_before_spool = {}
    if ledgered:
        # Startup must commit the full output before the spool sees the transfer.
        with dl._store() as store, raw_holder(store)._read_ctx() as conn:
            payloads_before_spool = {
                oid: json.loads(payload) if payload else None
                for oid, payload in conn.execute("SELECT obligation_id, output_payload FROM delivery_obligations")
            }
    pending = spool.recover_durable_inbound_events()
    claimed = dl.sweep_recoverable()
    asyncio.run(runner._redeliver_claimed_obligations(claimed))
    with dl._store() as store, raw_holder(store)._read_ctx() as conn:
        rows = [tuple(row) for row in conn.execute("SELECT obligation_id, state FROM delivery_obligations")]
        links = [tuple(row) for row in conn.execute("SELECT inbound_id, obligation_id FROM delivery_input_links")]
    return {"recovery": (resumed, ledgered), "pending": [e.original_inputs() for e in pending], "claimed": claimed,
            "sent": sent, "images": images, "documents": documents, "rows": rows, "links": links,
            "payloads_before_spool": payloads_before_spool}


def restart(home, *, simulate_dead_owner=True):
    code = ("import json,sys; "
            "from tests.gateway.test_durable_output_recovery import recovery_snapshot; "
            "print(json.dumps(recovery_snapshot(sys.argv[1], sys.argv[2] == 'True')))")
    result = subprocess.run([sys.executable, "-c", code, str(home), str(simulate_dead_owner)],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.splitlines()[-1])


def runner_for(adapter):
    runner = object.__new__(GatewayRunner)
    runner._thread_metadata_for_source = lambda *args: {}
    runner._reply_anchor_for_event = lambda event: event.reply_to_message_id
    return runner


def crash_after_stream_obligation_commit(tmp_path, source, key, boundary, fail_lookup=False):
    socket.socket.connect = socket.socket.connect_ex = refuse_network
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fixture", extra={}))
    events, batch = inputs(source, key)
    runner = runner_for(adapter)
    runner.session_store = store = _make_db_store(tmp_path)
    entry = store.get_or_create_session(source)
    assert entry.session_key == key
    runner._reply_is_private = lambda event: False
    assert asyncio.run(runner._mark_durable_active_turn(batch, key))
    assert spool.mark_durable_inbound_output_started(batch) == len(events)
    response = "Here is your plot.<|eos|>" if boundary == "auto-media-eos" else "streamed final"
    if boundary == "document":
        response += f"\nMEDIA:{tmp_path / 'deliverable.txt'}"
    elif boundary in ("image", "legacy-image", "followup", "repeat", "late-steer"):
        response += "\n![plot](https://example.org/plot.png)"
    prompt = {"role": "user", "content": batch.text}
    if boundary not in ("legacy-image", "auto-media", "auto-media-eos"):
        prompt["display_metadata"] = {"original_inputs": batch.original_inputs()}
    store.append_to_transcript(entry.session_id, prompt)
    if boundary in ("auto-media", "auto-media-eos"):
        tool_messages = [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "image-call", "type": "function",
                 "function": {"name": "image_generate", "arguments": '{"prompt":"plot"}'}}]},
            {"role": "tool", "tool_call_id": "image-call", "content": json.dumps({
                "success": True, "image": str(tmp_path / "plot.png")})},
        ]
        for message in tool_messages:
            store.append_to_transcript(entry.session_id, message)
    store.append_to_transcript(entry.session_id, {"role": "assistant", "content": response})
    if boundary in ("auto-media", "auto-media-eos"):
        turn = object.__new__(TurnRunner)
        response = turn._append_auto_media_tags(response, {"messages": tool_messages}, [], set())
        expected_base = "Here is your plot.<|eos|>" if boundary == "auto-media-eos" else "streamed final"
        assert response == f"{expected_base}\nMEDIA:{tmp_path / 'plot.png'}"

    if fail_lookup:
        assert store.latest_assistant_row_id(key) is not None
        store.persistence.messages.latest_row_id = MagicMock(side_effect=StoreContention("busy"))

    def crash_at_transfer(_):
        if fail_lookup:
            store.persistence.messages.latest_row_id.assert_called_once()
        assert bool(list(spool._get_inbound_dir().glob("inbound-*.json"))) == (boundary == "commit")
        assert store.lookup_by_session_key(key).active_turn_token
        if boundary in ("followup", "repeat", "late-steer"):
            # A queued follow-up shares the opener's marker but still needs its own answer.
            if boundary == "late-steer":
                runner._session_state(key).turn.event = batch
                next_event = runner._carry_over_event(key, source, "and again?")
                assert next_event.message_id is None
                assert not any(member["inbound_id"] for member in next_event.original_inputs())
            else:
                next_event = MessageEvent(text="and next?", source=source, message_id="next")
                assert spool.record_durable_inbound_event(key, next_event)
            store.append_to_transcript(entry.session_id, {
                "role": "user", "content": next_event.text,
                "display_metadata": {"original_inputs": None if boundary == "late-steer" else next_event.original_inputs()}})
            store.append_to_transcript(entry.session_id, {
                "role": "assistant", "content": "next answer" if boundary == "followup" else response})
        os._exit(73)

    if boundary == "commit":
        spool.acknowledge_durable_inbound_event = crash_at_transfer
    else:
        dl.mark_attempting = crash_at_transfer  # after spool removal, before attachment dispatch
    asyncio.run(runner._deliver_queued_first_response(
        response, source, adapter, session_key=key, inbound_event=batch,
        text_already_delivered=True, stream_consumer=SimpleNamespace(message_id="stream-receipt")))


@pytest.mark.parametrize("boundary,fail_lookup", [
    ("commit", False), ("document", False), ("image", False), ("legacy-image", False),
    pytest.param("legacy-image", True, id="transient-row-lookup"),
    pytest.param("auto-media", True, id="transient-row-lookup-with-auto-media"),
    pytest.param("auto-media-eos", True, id="transient-row-lookup-with-auto-media-eos"),
])
def test_confirmed_stream_survives_first_obligation_commit(world, tmp_path, boundary, fail_lookup):
    _, source, key = world
    document = tmp_path / "deliverable.txt"
    if boundary == "document":
        document.write_text("synthetic deliverable", encoding="utf-8")
    image = tmp_path / "plot.png"
    if boundary in ("auto-media", "auto-media-eos"):
        image.write_bytes(b"synthetic image")
    run_crashing_child(tmp_path, crash_after_stream_obligation_commit, source, key, boundary, fail_lookup)

    snapshot = restart(tmp_path, simulate_dead_owner=False)
    (oid, state), = snapshot["rows"]
    if boundary in ("auto-media", "auto-media-eos"):
        assert snapshot["images"] == [[image.as_uri(), ""]]
    else:
        assert snapshot["images"] == ([["https://example.org/plot.png", "plot"]] if boundary.endswith("image") else [])
    assert snapshot["sent"] == [], "the first durable commit must already confirm the streamed text"
    assert snapshot["pending"] == []
    assert [item["file_path"] for item in snapshot["documents"]] == ([str(document)] if boundary == "document" else [])
    assert state == "delivered"
    assert len(snapshot["links"]) == 5
    assert dl.resolve_reply_receipt(key, "telegram", source.chat_id, None, "stream-receipt") == {
        "obligation_id": oid, "delivery_state": "delivered", "inbound_ids": sorted(dict(snapshot["links"])),
    }


@pytest.mark.parametrize("boundary", ["followup", "repeat"])
def test_stream_receipt_does_not_settle_a_later_reply_under_the_same_marker(world, tmp_path, boundary):
    _, source, key = world
    run_crashing_child(tmp_path, crash_after_stream_obligation_commit, source, key, boundary)
    snapshot = restart(tmp_path, simulate_dead_owner=False)
    assert snapshot["images"] == [["https://example.org/plot.png", "plot"]]
    expected = "streamed final\n![plot](https://example.org/plot.png)" if boundary == "repeat" else "next answer"
    assert [item["content"] for item in snapshot["sent"]] == [dl.RECOVERED_MARKER + expected]
    assert not snapshot["pending"]
    assert len(snapshot["links"]) == 6


@pytest.mark.parametrize("fail_lookup", [False, True], ids=["row", "fallback"])
def test_confirmed_stream_does_not_settle_identical_late_steer_reply(world, tmp_path, fail_lookup):
    _, source, key = world
    run_crashing_child(tmp_path, crash_after_stream_obligation_commit, source, key, "late-steer", fail_lookup)

    snapshot = restart(tmp_path, simulate_dead_owner=False)
    rows = dict(snapshot["rows"])
    assert len(rows) == 2, "the confirmed opener and eventless /steer each owe a reply"
    assert set(rows.values()) == {"delivered"}
    receipt = dl.resolve_reply_receipt(key, "telegram", source.chat_id, None, "stream-receipt")
    assert {oid for _, oid in snapshot["links"]} == {receipt["obligation_id"]}
    assert not snapshot["pending"]
    (reply,) = snapshot["sent"]
    assert reply["content"] == dl.RECOVERED_MARKER + "streamed final\n![plot](https://example.org/plot.png)"
    assert snapshot["images"] == [["https://example.org/plot.png", "plot"]]


def crash_after_transcript_commit(tmp_path, source, key, streamed, assistant_message):
    store = _make_db_store(tmp_path)
    entry = store.get_or_create_session(source)
    event = MessageEvent(text="send report", source=source, message_id="queued-2")
    assert spool.record_durable_inbound_event(key, event)
    runner = object.__new__(GatewayRunner)
    runner.session_store = store
    runner._reply_is_private = lambda event: False
    assert asyncio.run(runner._mark_durable_active_turn(event, key))
    if streamed:
        assert spool.mark_durable_inbound_output_started(event) == 1
        assert (key, entry.active_turn_token) in spool.durable_output_started_turns()
    store.append_to_transcript(entry.session_id, {
        "role": "user", "content": event.text,
        "display_metadata": {"original_inputs": event.original_inputs()},
    })
    store.append_to_transcript(entry.session_id, {"role": "assistant", **assistant_message})
    if "finish_reason" in assistant_message:
        assert store.load_transcript(entry.session_id)[-1]["finish_reason"] == assistant_message["finish_reason"]
    os._exit(73)


@pytest.mark.parametrize("streamed", [False, True], ids=["unstreamed", "output-started"])
def test_crash_left_media_manifest_survives_inbound_spool_retirement(world, tmp_path, streamed):
    _, source, key = world
    document = tmp_path / "report.txt"
    document.write_text("synthetic report", encoding="utf-8")
    run_crashing_child(tmp_path, crash_after_transcript_commit, source, key, streamed, {
        "content": f"Here is your report.\nMEDIA:{document}",
    })
    (spooled_input,) = spool._get_inbound_dir().glob("inbound-*.json")

    snapshot = restart(tmp_path, simulate_dead_owner=False)
    (oid, state), = snapshot["rows"]
    payload = snapshot["payloads_before_spool"][oid]
    assert payload is not None, "inbound ownership must carry its attachment manifest before retirement"
    (attachment,) = payload["attachments"]
    assert attachment["media_files"] == [[str(document), False]]
    assert not attachment["complete"]
    assert [item["content"] for item in snapshot["sent"]] == [dl.RECOVERED_MARKER + "Here is your report."]
    assert [item["file_path"] for item in snapshot["documents"]] == [str(document)]
    assert state == "delivered"
    assert not snapshot["pending"]
    assert not spooled_input.exists()
    assert not list(spool._get_inbound_dir().glob("indeterminate-inbound-*.json"))


@pytest.mark.parametrize("finish_reason", [
    "verification_required", "verify_hook_continue", "background_completion_pending",
    "kanban_terminal_required", "error", "reasoning_deadline_exceeded",
])
def test_restart_quarantines_inbound_with_only_a_stop_gate_draft(world, tmp_path, finish_reason):
    _, source, key = world
    run_crashing_child(tmp_path, crash_after_transcript_commit, source, key, True, {
        "content": "Draft answer", "finish_reason": finish_reason,
    })
    (spooled_input,) = spool._get_inbound_dir().glob("inbound-*.json")
    payload = json.loads(spooled_input.read_text(encoding="utf-8"))
    assert payload["output_started"]

    snapshot = restart(tmp_path, simulate_dead_owner=False)
    store = _make_db_store(tmp_path)
    try:
        assert store.lookup_by_session_key(key).active_turn_token is None
    finally:
        store.close_all_db_handles()

    assert tuple(snapshot["recovery"]) == (0, 0)
    assert snapshot["rows"] == snapshot["links"] == snapshot["sent"] == snapshot["pending"] == []
    assert not spooled_input.exists()
    (quarantined,) = spool._get_inbound_dir().glob("indeterminate-inbound-*.json")
    assert quarantined.name == f"indeterminate-{spooled_input.name}"
    assert json.loads(quarantined.read_text(encoding="utf-8")) == payload


@pytest.mark.asyncio
@pytest.mark.parametrize("upload_ok", [True, False])
async def test_permanent_text_refusal_does_not_schedule_or_drop_separate_file(world, tmp_path, upload_ok):
    from gateway.session_ingress import deliver_response

    adapter, source, key = world
    _, batch = inputs(source, key)
    document = tmp_path / "deliverable.txt"
    document.write_text("deliverable", encoding="utf-8")
    adapter._send_with_retry.return_value = SendResult(
        success=False, error="unsupported text", raw_response={"permanent": True},
    )
    adapter.send_document = AsyncMock(return_value=SendResult(success=upload_ok, message_id="file"))
    adapter._notify_media_delivery_failure = AsyncMock()
    assert await deliver_response(adapter, batch, key, f"answer\nMEDIA:{document}") is upload_ok
    adapter.send_document.assert_awaited_once()
    assert dl.inbound_transfer_state(key, spool.durable_inbound_obligation_id(batch)) == "abandoned"
    assert dl.sweep_recoverable() == []


def crash_after_text_failure_handoff(tmp_path, source, key):
    socket.socket.connect = socket.socket.connect_ex = refuse_network
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fixture", extra={}))
    _, batch = inputs(source, key)
    document = tmp_path / "deliverable.txt"

    def claim_for_redelivery(platform, profile):
        (row,) = dl.sweep_failed_for_runtime(platform.value, profile=profile, now=time.time() + 31)
        assert row["content"] == "owed final"
        (tmp_path / "claimed").write_text(row["obligation_id"], encoding="utf-8")

    async def live_upload(**kwargs):
        (tmp_path / "live-upload").write_text(kwargs["file_path"], encoding="utf-8")
        os._exit(73)

    adapter.gateway_runner = SimpleNamespace(_schedule_flood_redelivery=claim_for_redelivery)
    adapter._send_with_retry = AsyncMock(return_value=SendResult(success=False, error="text rejected"))
    adapter.send_document = live_upload

    async def deliver():
        with ExitStack() as cleanup:
            await deliver_adapter_turn_response(
                adapter, batch, key, f"owed final\nMEDIA:{document}", is_ephemeral_response=False,
                ephemeral_ttl=0, thread_metadata={}, interrupt_event=asyncio.Event(),
                record_delivery=lambda result: None, anything_sent=lambda: False,
                reply_anchor_fn=lambda event: event.reply_to_message_id, mark_notify_fn=dict,
                cleanup=cleanup, voice_only=False, image_exts=_IMAGE_EXTS,
            )

    asyncio.run(deliver())
    os._exit(73)


def test_live_attachments_stop_at_text_failure_handoff(world, tmp_path):
    _, source, key = world
    document = tmp_path / "deliverable.txt"
    document.write_text("synthetic deliverable", encoding="utf-8")
    run_crashing_child(tmp_path, crash_after_text_failure_handoff, source, key)

    snapshot = restart(tmp_path, simulate_dead_owner=False)
    assert (tmp_path / "claimed").read_text(encoding="utf-8") == snapshot["rows"][0][0]
    assert not (tmp_path / "live-upload").exists(), "live delivery uploaded after recovery claimed the row"
    assert snapshot["pending"] == []
    assert len(snapshot["sent"]) == 1 and snapshot["sent"][0]["content"].endswith("owed final")
    assert [item["file_path"] for item in snapshot["documents"]] == [str(document)]
    assert len(snapshot["rows"]) == 1 and snapshot["rows"][0][1] == "delivered"


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["before_record", "record_failed", "record_before_ack",
                                      "ack_before_send", "send_before_receipt", "after_send", "refused"])
async def test_restart_dispatch_preserves_every_member(world, tmp_path, monkeypatch, boundary):
    adapter, source, key = world
    events, batch = inputs(source, key)
    originals = [dict(member) for member in batch.original_inputs()]
    if boundary == "record_failed":
        monkeypatch.setattr(dl, "record_obligation", lambda **kwargs: (_ for _ in ()).throw(OSError("disk full")))
    if boundary == "record_before_ack":
        monkeypatch.setattr(spool, "acknowledge_durable_inbound_event", lambda event: (_ for _ in ()).throw(Crash()))
    if boundary == "ack_before_send":
        adapter._send_with_retry.side_effect = Crash()
    if boundary == "send_before_receipt":
        adapter._finalize_delivery_obligation = AsyncMock(side_effect=Crash())
    if boundary == "refused":
        adapter._send_with_retry.return_value = SendResult(success=False, error="rejected")
    if boundary != "before_record":
        try:
            await adapter.send_final_ledgered(batch, key, "saved output", {}, reply_to=None)
        except (Crash, OSError):
            assert boundary in {"record_failed", "record_before_ack", "ack_before_send", "send_before_receipt"}
    snapshot = restart(tmp_path)
    if boundary in {"before_record", "record_failed"}:
        assert [m for group in snapshot["pending"] for m in group] == originals
        assert snapshot["links"] == snapshot["rows"] == snapshot["sent"] == []
        adapter._send_with_retry.assert_not_awaited()
    else:
        assert snapshot["pending"] == []
        assert len(snapshot["rows"]) == 1
        oid, state = snapshot["rows"][0]
        assert state == "delivered"
        assert dict(snapshot["links"]) == {m["inbound_id"]: oid for m in originals}
        assert len(snapshot["sent"]) == (0 if boundary == "after_send" else 1)
        if boundary == "send_before_receipt":
            # Accepted transport with no persisted receipt is ambiguous, not
            # an exactly-once guarantee: redelivery carries the restart marker.
            assert snapshot["claimed"][0]["needs_marker"] is True
    fresh = MessageEvent(text=events[0].text, source=source, message_id="intentional-repeat")
    assert spool.record_durable_inbound_event(key, fresh)
    assert "intentional-repeat" in [e.message_id for e in spool.recover_durable_inbound_events()]


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("failure", ["crash_before_media", "refused_media", "missing_file"])
async def test_queued_media_survives_text_success_and_restart(world, tmp_path, streamed, failure):
    adapter, source, key = world
    _, batch = inputs(source, key)
    document = tmp_path / "deliverable.txt"
    document.write_text("synthetic deliverable", encoding="utf-8")
    runner = runner_for(adapter)
    if failure == "crash_before_media":
        adapter.send_document = AsyncMock(side_effect=Crash())
    else:
        adapter.send_document = AsyncMock(return_value=SendResult(success=False, error="refused"))
    if failure == "missing_file":
        document.unlink()
    try:
        await runner._deliver_queued_first_response(
            f"result\nMEDIA:{document}", source, adapter, session_key=key,
            inbound_event=batch, text_already_delivered=streamed,
            stream_consumer=SimpleNamespace(message_id="stream-receipt") if streamed else None,
            metadata={})
    except Crash:
        pass
    snapshot = restart(tmp_path)
    assert snapshot["pending"] == [], "recover the output, never rerun the answered inputs"
    if failure == "missing_file":
        assert snapshot["rows"][0][1] != "delivered", "missing attachment cannot silently complete"
    else:
        assert [item["file_path"] for item in snapshot["documents"]] == [str(document)]
        assert snapshot["sent"] == [], "confirmed text must not be sent twice to recover media"
        assert snapshot["rows"][0][1] == "delivered"


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
async def test_failed_queued_turn_never_uploads_artifacts(world, tmp_path, streamed):
    adapter, source, key = world
    _, batch = inputs(source, key)
    artifact = tmp_path / "not-a-success.txt"
    artifact.write_text("partial", encoding="utf-8")
    adapter.send_document = AsyncMock()
    await runner_for(adapter)._deliver_queued_first_response(
        f"failed\nMEDIA:{artifact}", source, adapter, session_key=key,
        inbound_event=batch, text_already_delivered=streamed, deliver_media=False)
    adapter.send_document.assert_not_awaited()
    assert restart(tmp_path)["documents"] == []


def test_shutdown_flush_keeps_unfinished_originals_and_media(world, tmp_path):
    _, source, key = world
    attachment = tmp_path / "input.txt"
    attachment.write_text("fixture", encoding="utf-8")
    event = MessageEvent(text="unfinished", source=source, message_id="pending-with-file",
                         media_urls=[str(attachment)], media_types=["text/plain"],
                         media_text_inlined=[True], reply_to_message_id="anchor")
    assert spool.record_durable_inbound_event(key, event)
    assert spool.flush_pending_to_file({key: event}) == 0  # already durably owned
    snapshot = restart(tmp_path)
    assert snapshot["pending"] == [event.original_inputs()]
    assert snapshot["rows"] == []
    assert attachment.read_text(encoding="utf-8") == "fixture"


@pytest.mark.asyncio
async def test_recursive_terminal_recovers_only_unconfirmed_attachment(world, tmp_path):
    from gateway.turn_context import TurnContext

    adapter, source, key = world
    _, batch = inputs(source, key)
    first, second = tmp_path / "first.txt", tmp_path / "second.txt"
    for path in (first, second):
        path.write_text("synthetic", encoding="utf-8")
    opening = MessageEvent(text="opening", source=source, message_id="opening")
    assert spool.record_durable_inbound_event(key, opening)
    runner = runner_for(adapter)
    runner._MAX_INTERRUPT_DEPTH = 8
    runner._is_goal_continuation_event = MagicMock(return_value=False)
    runner._session_key_for_source = MagicMock(return_value=key)
    runner._prepare_profile_scoped_inbound_message_text = AsyncMock(return_value="followup")
    runner._delivery_adapter_for = MagicMock(return_value=None)
    runner._is_session_run_current = MagicMock(return_value=True)
    runner._refresh_agent_cache_message_count = AsyncMock()
    runner._pop_post_delivery_callback = MagicMock(return_value=None)
    terminal = {"final_response": f"terminal\nMEDIA:{first}\nMEDIA:{second}", "messages": [],
                "queued_terminal_event": batch, "queued_terminal_inbound_id": batch.message_id}
    runner._run_agent = AsyncMock(return_value=terminal)
    ctx = TurnContext(source=source, session_id="sid", session_key=key,
                      inbound_event=opening, inbound_message_id=opening.message_id,
                      _interrupt_depth=2, history=[])
    result = await runner._run_agent_queued_followup(
        ctx, adapter, "pending", batch, {"final_response": "opening answer"}, {"messages": []}, None)
    assert runner._run_agent.await_args.kwargs["inbound_event"] is batch
    adapter.send_document = AsyncMock(side_effect=[
        SendResult(success=True, message_id="first-file-receipt"),
        SendResult(success=False, error="refused")])
    await runner._deliver_queued_first_response(
        result["final_response"], source, adapter, session_key=key,
        inbound_event=result["queued_terminal_event"], metadata={})
    assert [call.kwargs["file_path"] for call in adapter.send_document.await_args_list] == [str(first), str(second)]
    snapshot = restart(tmp_path)
    assert snapshot["pending"] == []
    assert len(snapshot["rows"]) == 2  # opening output plus ONE terminal output
    assert [item["file_path"] for item in snapshot["documents"]] == [str(second)]
    assert snapshot["sent"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_event_only", [False, True], ids=["live-handoff", "explicit-null-event"])
async def test_live_eventless_steer_dispatches_both_images(world, tmp_path, terminal_event_only):
    from gateway.durable_transfer import apply_queued_terminal_result
    from gateway.turn_context import TurnContext

    adapter, source, key = world
    _, opening = inputs(source, key)
    opening.ledger_message_id = "opener-ledger-id"
    inbound_ids = {member["inbound_id"] for member in opening.original_inputs()}
    runner = runner_for(adapter)
    runner.session_store = store = _make_db_store(tmp_path)
    entry = store.get_or_create_session(source)
    assert entry.session_key == key
    runner._session_state(key).turn.event = opening
    runner._intake_adapter_for = lambda source: None
    runner._delivery_adapter_for = lambda source: adapter
    runner._refresh_agent_cache_message_count = AsyncMock()
    adapter.send_typing = AsyncMock()
    adapter.send_multiple_images = AsyncMock(side_effect=[
        SendResult(success=True, message_id="opener-image"),
        SendResult(success=True, message_id="steer-image"),
    ])
    assert await runner._mark_durable_active_turn(opening, key)
    response = "streamed final\n![plot](https://example.org/plot.png)"
    store.append_to_transcript(entry.session_id, {"role": "user", "content": opening.text})
    store.append_to_transcript(entry.session_id, {"role": "assistant", "content": response})

    async def run_followup(**kwargs):
        store.append_to_transcript(entry.session_id, {"role": "user", "content": kwargs["message"]})
        store.append_to_transcript(entry.session_id, {"role": "assistant", "content": response})
        return {"final_response": response, "already_sent": True, "delivery_message_id": "steer-text"}

    runner._run_agent = run_followup
    ctx = TurnContext(source=source, session_id=entry.session_id, session_key=key,
                      inbound_event=opening, inbound_message_id=opening.message_id, history=[])
    ctx.stream_consumer_holder[0] = SimpleNamespace(message_id="opener-text", final_response_sent=True)
    first = {"final_response": response, "pending_steer": "/help"}
    pending_event, pending = runner._merge_leftover_steer(first, adapter, source, key, None, None)
    assert pending_event is None and pending == "/help"

    try:
        terminal = await runner._run_agent_queued_followup(ctx, adapter, pending, pending_event, first, first, None)
        if terminal_event_only:
            terminal.pop("queued_terminal_inbound_id")
        apply_queued_terminal_result(opening, terminal)
        await runner._hmwa_deliver_turn_response(opening, source, entry, key, None, terminal, [], response, "", False)
    finally:
        store.close_all_db_handles()

    receipts = [dl.resolve_reply_receipt(key, "telegram", source.chat_id, None, text_id)
                for text_id in ("opener-text", "steer-text")]
    with dl._store() as ledger_store, raw_holder(ledger_store)._read_ctx() as conn:
        rows = dict(conn.execute("SELECT obligation_id, state FROM delivery_obligations"))
    assert len(rows) == 2, "the opener and eventless /steer each owe an image"
    assert set(rows.values()) == {"delivered"}
    opener, steer = receipts
    assert {opener["obligation_id"], steer["obligation_id"]} == set(rows)
    assert set(opener["inbound_ids"]) == inbound_ids
    assert steer["inbound_ids"] == []
    assert opening.terminal_event.ledger_message_id != "opener-ledger-id"
    assert [call.kwargs["images"] for call in adapter.send_multiple_images.await_args_list] == [
        [("https://example.org/plot.png", "plot")], [("https://example.org/plot.png", "plot")],
    ]
    adapter._send_with_retry.assert_not_awaited()


def test_crash_left_reply_recovers_retry_exhausted_tool_calls_finish_reason(world):
    adapter, source, _ = world
    runner = runner_for(adapter)
    history = [
        {"role": "user", "content": "Answer", "timestamp": 10.0},
        {"role": "assistant", "content": "Completed answer", "finish_reason": "tool_calls", "timestamp": 11.0},
    ]
    assert runner._crash_left_reply(history, 9.0, source) == "Completed answer"


def test_close_transcript_tail_promotes_verification_fallback_to_stop(world):
    from agent.turn_finalizer import _close_transcript_tail

    adapter, source, _ = world
    runner = runner_for(adapter)
    promoted = [
        {"role": "user", "content": "Answer", "timestamp": 10.0},
        {"role": "assistant", "content": "Verified draft", "finish_reason": "verification_required", "timestamp": 11.0},
    ]
    _close_transcript_tail(
        SimpleNamespace(), promoted, "Verified draft", False, False, preserved_verification_fallback=True,
    )
    assert promoted[-1]["finish_reason"] == "stop"
    assert runner._crash_left_reply(promoted, 9.0, source) == "Verified draft"

    unpromoted = [
        {"role": "user", "content": "Answer", "timestamp": 10.0},
        {"role": "assistant", "content": "Unverified draft", "finish_reason": "verification_required", "timestamp": 11.0},
    ]
    _close_transcript_tail(
        SimpleNamespace(), unpromoted, "Unverified draft", False, False, preserved_verification_fallback=False,
    )
    assert unpromoted[-1]["finish_reason"] == "verification_required"
    assert runner._crash_left_reply(unpromoted, 9.0, source) is None
