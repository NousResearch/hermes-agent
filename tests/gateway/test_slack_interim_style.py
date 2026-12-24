"""Public Slack commentary gets one transport-owned prefix, never the final."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
from plugins.platforms.slack.adapter import SlackAdapter
from plugins.platforms.slack.adapter_message_style import style_public_message
from plugins.platforms.slack.adapter_slash_reply import attach_reply_owner, raw_owner_bound
from tests.gateway._plugin_adapter_loader import load_plugin_adapter


def _client(stream_ts="2.1"):
    return SimpleNamespace(
        chat_postMessage=AsyncMock(
            side_effect=[{"ok": True, "ts": "1.1"}, {"ok": True, "ts": "1.2"}]),
        chat_startStream=AsyncMock(return_value={"ok": True, "ts": stream_ts}),
        chat_appendStream=AsyncMock(return_value={"ok": True}),
        chat_stopStream=AsyncMock(return_value={"ok": True}),
        chat_update=AsyncMock(return_value={"ok": True}),
    )


def _adapter(adapter_class):
    slack = adapter_class(PlatformConfig(
        enabled=True, extra={"interim_speech_balloon": True}))
    client = _client()
    slack._app = SimpleNamespace(client=client)
    slack._team_clients["T1"] = client
    slack.stop_typing = AsyncMock()
    return slack, client


@pytest.fixture
def adapter():
    return _adapter(SlackAdapter)


@pytest.mark.asyncio
async def test_flat_plugin_import_styles_commentary(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "plugins" / "platforms" / "slack"))
    slack, client = _adapter(load_plugin_adapter("slack").SlackAdapter)

    result = await slack.send("CTEST", "Checking.", metadata={
        "_interim_send": True, "_assistant_commentary": True})

    assert result.success
    assert client.chat_postMessage.await_args.kwargs["text"] == "💬 Checking."


@pytest.mark.asyncio
async def test_private_slash_commentary_is_unstyled(adapter, monkeypatch):
    slack, client = adapter
    command = {"response_url": "https://example.invalid/response"}
    attach_reply_owner(command, "U1", "CTEST", "T1")
    ephemeral = AsyncMock(return_value=(1, ""))
    monkeypatch.setattr(slack, "_send_slash_ephemeral", ephemeral)

    with raw_owner_bound(command):
        result = await slack.send("CTEST", "Checking.", metadata={
            "scope_id": "T1", "_interim_send": True, "_assistant_commentary": True})

    assert result.success
    assert ephemeral.await_args.args[1] == ["Checking."]
    client.chat_postMessage.assert_not_awaited()


@pytest.mark.asyncio
async def test_public_commentary_has_automatic_prefix_but_final_does_not(adapter):
    slack, client = adapter
    consumer = GatewayStreamConsumer(
        slack, "CTEST", StreamConsumerConfig(buffer_threshold=1000),
        metadata={"thread_id": "1.0"})
    final = "The service is healthy."
    consumer.on_commentary("I will check the service.")
    consumer.on_delta(final)
    consumer.finish(final)

    await consumer.run()

    assert [c.kwargs["text"] for c in client.chat_postMessage.await_args_list] == [
        "💬 I will check the service.", "The service is healthy."]
    assert consumer.has_delivered_text("I will check the service.")
    assert consumer.delivered_final_matches("The service is healthy.")


@pytest.mark.asyncio
@pytest.mark.parametrize("initial, expected", [
    ("Checking.", "💬 Checking."),
    ("💬 Checking.", "💬 Checking."),
    (":speech_balloon: Checking.", ":speech_balloon: Checking."),
    ("💬💬 Checking.", "💬💬 Checking."),
])
async def test_interim_commentary_adds_a_marker_only_if_missing(adapter, initial, expected):
    slack, client = adapter
    result = await slack.send(
        "CTEST", initial,
        metadata={"_interim_send": True, "_assistant_commentary": True},
    )
    assert result.success
    assert client.chat_postMessage.await_args.kwargs["text"] == expected


@pytest.mark.parametrize("initial, expected", [
    ("💬 Answer", "💬 Answer"),
    (":speech_balloon: Answer", ":speech_balloon: Answer"),
    ("💬💬 Answer", "💬💬 Answer"),
    ("   ", "   "),
    ("    indented text", "    indented text"),
    ("An embedded 💬 stays.", "An embedded 💬 stays."),
    ("`💬` names the emoji.", "`💬` names the emoji."),
])
def test_final_answers_remain_byte_for_byte_canonical(initial, expected):
    metadata = None
    assert style_public_message(initial, metadata, {"interim_speech_balloon": True}) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata", [
    {"_interim_send": True},
    {"_interim_send": True, "notify": True},
    {"_interim_send": True, "is_approval_prompt": True},
    {"expect_edits": True},
])
async def test_non_commentary_interim_messages_are_not_ballooned(adapter, metadata):
    slack, client = adapter
    result = await slack.send("CTEST", "Checking.", metadata=metadata)
    assert result.success
    assert client.chat_postMessage.await_args.kwargs["text"] == "Checking."


@pytest.mark.parametrize(("text", "expected"), [("  Checking.", "💬   Checking."), ("  ", "  ")])
def test_style_preserves_commentary_whitespace(text, expected):
    metadata = {"_interim_send": True, "_assistant_commentary": True}
    assert style_public_message(text, metadata, {"interim_speech_balloon": True}) == expected


@pytest.mark.parametrize("value", [False, None, "false", 0])
def test_style_is_explicit_opt_in(value):
    text = "Checking."
    metadata = {"_interim_send": True, "_assistant_commentary": True}
    assert style_public_message(text, metadata, {"interim_speech_balloon": value}) == text


@pytest.mark.parametrize("value", [True, "true", "1", "yes", "on", 1])
def test_style_accepts_standard_truthy_config_forms(value):
    metadata = {"_interim_send": True, "_assistant_commentary": True}
    assert style_public_message("Checking.", metadata, {"interim_speech_balloon": value}) == "💬 Checking."


@pytest.mark.asyncio
async def test_failed_interim_send_is_not_recorded_as_delivered(adapter):
    slack, client = adapter
    client.chat_postMessage.side_effect = RuntimeError("test transport failure")
    consumer = GatewayStreamConsumer(slack, "CTEST")
    assert await consumer._send_commentary("Checking.") is False
    assert consumer.has_delivered_text("Checking.") is False


@pytest.mark.asyncio
@pytest.mark.parametrize("canonical", ["💬 Answer", ":speech_balloon: Answer", "💬💬 Answer"])
async def test_native_final_preserves_canonical_message(adapter, canonical):
    slack, client = adapter
    metadata = {"thread_id": "1.0", "scope_id": "T1"}
    draft = await slack.send_draft("CTEST", 7, canonical, metadata=metadata)
    assert draft.success

    result = await slack.send("CTEST", canonical, metadata=metadata)

    client.chat_postMessage.assert_not_awaited()
    assert result.success
    assert result.message_id == draft.message_id
    client.chat_startStream.assert_awaited_once_with(
        channel="CTEST", thread_ts="1.0", recipient_team_id="T1", markdown_text=canonical)
    client.chat_stopStream.assert_awaited_once_with(
        channel="CTEST", ts=draft.message_id)
    # Canonical final does not get stripped or rewritten via chat_update
    client.chat_update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("text", ["💬 Answer", ":speech_balloon: Answer", "💬💬 Answer"])
async def test_final_edit_preserves_canonical_text(adapter, enabled, text):
    slack, client = adapter
    slack.config.extra["interim_speech_balloon"] = enabled
    metadata = {"thread_id": "1.0"}
    preview = await slack.send(
        "CTEST", "Starting", metadata={**metadata, "expect_edits": True})
    assert preview.success

    final = await slack.edit_message(
        "CTEST", preview.message_id, text, finalize=True, metadata=metadata)
    assert final.success
    assert final.message_id == preview.message_id
    assert client.chat_update.await_args.kwargs == {
        "channel": "CTEST", "ts": preview.message_id,
        "text": text}


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["_interim_send", "expect_edits"])
@pytest.mark.parametrize("interim_text", ["Answer", "💬 Answer"])
async def test_public_interim_send_cannot_seal_or_rewrite_native_stream(adapter, flag, interim_text):
    slack, client = adapter
    metadata = {"thread_id": "1.0", "scope_id": "T1"}
    other_metadata = {**metadata, "scope_id": "T2"}
    other_client = slack._team_clients["T2"] = _client(stream_ts="3.1")
    canonical = "💬 Answer"
    draft = await slack.send_draft("CTEST", 7, canonical, metadata=metadata)
    other = await slack.send_draft("CTEST", 7, canonical, metadata=other_metadata)
    assert draft.success and other.success
    interim_metadata = {**metadata, flag: True}
    if flag == "_interim_send":
        interim_metadata["_assistant_commentary"] = True
    original_interim_metadata = dict(interim_metadata)

    interim = await slack.send("CTEST", interim_text, metadata=interim_metadata)

    assert interim.success
    assert interim.message_id != draft.message_id
    client.chat_stopStream.assert_not_awaited()
    client.chat_update.assert_not_awaited()
    client.chat_postMessage.assert_awaited_once()
    assert client.chat_postMessage.await_args.kwargs["text"] == (
        "💬 Answer" if flag == "_interim_send" else interim_text)
    other_client.chat_postMessage.assert_not_awaited()
    other_client.chat_stopStream.assert_not_awaited()
    assert interim_metadata == original_interim_metadata

    continued = canonical + " continued"
    assert (await slack.send_draft("CTEST", 7, continued, metadata=metadata)).success
    client.chat_appendStream.assert_awaited_once_with(
        channel="CTEST", ts=draft.message_id, markdown_text=" continued")
    final = await slack.send("CTEST", continued, metadata=metadata)
    assert final.success
    assert final.message_id == draft.message_id
    client.chat_postMessage.assert_awaited_once()  # Only the public interim, never a second final.
    client.chat_stopStream.assert_awaited_once_with(
        channel="CTEST", ts=draft.message_id)
    client.chat_update.assert_not_awaited()

    other_client.chat_stopStream.assert_not_awaited()
    other_final = await slack.send("CTEST", canonical, metadata=other_metadata)
    assert other_final.success
    assert other_final.message_id == other.message_id
    other_client.chat_stopStream.assert_awaited_once_with(channel="CTEST", ts=other.message_id)
    other_client.chat_postMessage.assert_not_awaited()
