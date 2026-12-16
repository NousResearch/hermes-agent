"""Mattermost multi-bot intake contracts; regression for #86925."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from plugins.platforms.mattermost.adapter import MattermostAdapter


def make_adapter(**extra):
    adapter = MattermostAdapter(PlatformConfig(enabled=True, token="test-token", extra=extra))
    adapter._bot_user_id, adapter._bot_username = "own-bot", "hermes-bot"
    adapter.handle_message = AsyncMock()
    adapter._download_attachments = AsyncMock(return_value=([], []))
    adapter.set_authorization_check(lambda *args: True)
    return adapter


def runner_for(adapter, primary=None):
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.MATTERMOST: (primary or adapter).config})
    runner.adapters, runner.pairing_store = {Platform.MATTERMOST: primary or adapter}, None
    runner._profile_adapters = {"secondary": {Platform.MATTERMOST: adapter}}
    return runner


def posted(text, *, channel="listed", user="allowed", kind="O", post="post", root_id=None, props=None, file_ids=None):
    payload = {"id": post, "user_id": user, "channel_id": channel, "message": text}
    if root_id is not None:
        payload["root_id"] = root_id
    if props is not None:
        payload["props"] = props
    if file_ids is not None:
        payload["file_ids"] = file_ids
    return {"event": "posted", "data": {
        "post": json.dumps(payload),
        "channel_type": kind, "sender_name": "@synthetic"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("mention", ["@peer-bot", "@PEER-BOT", "@peer-bot."])
async def test_peer_mentions_strip_bots_preserve_humans_and_cache(mention):
    adapter = make_adapter()
    async def lookup(path):
        username = path.rsplit("/", 1)[-1]
        if username.endswith("."):
            return {}
        return {"username": username, **({"is_bot": True} if username == "peer-bot" else {})}
    adapter._api_get = AsyncMock(side_effect=lookup)
    for index in range(2):
        await adapter._handle_ws_event(posted(
            f"@hermes-bot ask {mention} and @human-user via mail@peer-bot or @here", post=str(index)))
        assert adapter.handle_message.call_args[0][0].text == (
            "ask " + (". " if mention.endswith(".") else "") + "and @human-user via mail@peer-bot or @here")
    assert adapter._api_get.await_count == (3 if mention.endswith(".") else 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [{}, TimeoutError("lookup timed out")])
async def test_failed_peer_lookup_preserves_mention_until_ttl(monkeypatch, failure):
    adapter = make_adapter()
    clock = [100.0]
    monkeypatch.setattr("plugins.platforms.mattermost.adapter.time.monotonic", lambda: clock[0])
    adapter._api_get = AsyncMock(side_effect=[failure, {"username": "peer-bot", "is_bot": True}])
    for index, expected in enumerate(["ask @peer-bot", "ask @peer-bot", "ask"]):
        if index == 2:
            clock[0] += 61
        await adapter._handle_ws_event(posted("@hermes-bot ask @peer-bot", post=str(index)))
        assert adapter.handle_message.call_args[0][0].text == expected
    assert adapter._api_get.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["O", "P", "G"])
async def test_channel_allowlist_gates_intake_and_gateway(monkeypatch, kind):
    adapter = make_adapter(groups={"listed": {"allow_from": ["allowed"]}},
                           dm_policy="allowlist", group_policy="allowlist")
    runner, verdicts = runner_for(adapter), []
    async def receive(event):
        verdicts.append(runner._is_user_authorized(event.source))
    adapter.handle_message.side_effect = receive
    await adapter._handle_ws_event(posted("@hermes-bot hi", user="denied", kind=kind))
    adapter.handle_message.assert_not_awaited()
    await adapter._handle_ws_event(posted("@hermes-bot hi", kind=kind, post="allowed"))
    await adapter._handle_ws_event(posted("@hermes-bot hi", channel="unlisted", kind=kind, post="unlisted"))
    await adapter._handle_ws_event(posted("hi", kind="D", post="dm"))
    assert verdicts == [True, False, False]
    monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "true")
    await adapter._handle_ws_event(posted("@hermes-bot hi", user="denied", kind=kind, post="denied2"))
    assert verdicts == [True, False, False]


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["listed", "*"])
async def test_multiplex_channel_grants_use_receiving_adapter(key):
    secondary = make_adapter()
    runner = runner_for(secondary, make_adapter(groups={key: {"allow_from": ["alice"]}}))
    secondary.set_authorization_check(lambda user, kind, channel: runner._is_user_authorized(
        SessionSource(platform=Platform.MATTERMOST, user_id=user, chat_type=kind,
                      chat_id=channel, profile="secondary")))
    secondary._api_get = AsyncMock()
    await secondary._handle_ws_event(posted("@hermes-bot ask @peer-bot", user="bob"))
    event = secondary.handle_message.call_args[0][0]
    event.source.profile = "secondary"
    assert runner._is_user_authorized(event.source) is False
    secondary._api_get.assert_not_awaited()
    listed = make_adapter(groups={"listed": {"allow_from": ["bob"]}})
    runner = runner_for(listed, make_adapter())
    assert runner._is_user_authorized(event.source) is True


@pytest.mark.parametrize("policy,behavior", [("disabled", "ignore"), ("allowlist", "ignore"), ("pairing", "pair")])
def test_dm_policy_preserves_base_behavior(policy, behavior):
    adapter = make_adapter(dm_policy=policy)
    runner = runner_for(adapter)
    assert runner._get_unauthorized_dm_behavior(Platform.MATTERMOST) == behavior
    assert not runner._is_user_authorized(SessionSource(
        platform=Platform.MATTERMOST, user_id="unknown", chat_id="dm", chat_type="dm"))


@pytest.mark.asyncio
async def test_mention_lookups_bounded_concurrent_and_authorized():
    adapter = make_adapter()
    gate = asyncio.Event()
    async def lookup(path):
        if adapter._api_get.await_count == 4:
            gate.set()
        await asyncio.wait_for(gate.wait(), timeout=2)
        return {}
    adapter._api_get = AsyncMock(side_effect=lookup)
    text = "@hermes-bot " + " ".join(f"@u{i}" + "." * (64 - len(f"u{i}")) for i in range(100))
    adapter.set_authorization_check(lambda *args: None)
    await adapter._handle_ws_event(posted(text))
    adapter._api_get.assert_not_awaited()
    adapter.set_authorization_check(lambda *args: True)
    await adapter._handle_ws_event(posted(text, post="authorized"))
    assert adapter._api_get.await_count == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("exact_bot", [False, True])
async def test_exact_username_precedes_punctuation_fallback(exact_bot):
    adapter = make_adapter()
    async def lookup(path):
        name = path.rsplit("/", 1)[-1]
        return {"username": name, "is_bot": exact_bot if name.endswith(".") else not exact_bot}
    adapter._api_get = AsyncMock(side_effect=lookup)
    for index in range(2):
        await adapter._handle_ws_event(posted("@hermes-bot ask @peer-bot. please", post=str(index)))
        assert adapter.handle_message.call_args[0][0].text == (
            "ask please" if exact_bot else "ask @peer-bot. please")
    adapter._api_get.assert_awaited_once_with("users/username/peer-bot.")


@pytest.mark.asyncio
@pytest.mark.parametrize("literal", [
    "`@peer-bot`", "``@peer-bot ` literal``", "```text\n@peer-bot\n```",
    "~~~text\n@peer-bot\n~~~", "https://example.org/@peer-bot/guide",
    "[guide](https://example.org/@peer-bot/guide)",
    "[guide](/@peer-bot/guide)",
])
async def test_peer_mentions_preserve_code_and_url_destinations(literal):
    adapter = make_adapter()
    adapter._api_get = AsyncMock(return_value={"username": "peer-bot", "is_bot": True})
    await adapter._handle_ws_event(posted(f"@hermes-bot read {literal} then ask @peer-bot please"))
    assert adapter.handle_message.call_args[0][0].text == f"read {literal} then ask please"
    adapter._api_get.assert_awaited_once_with("users/username/peer-bot")


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [json.JSONDecodeError("bad JSON", "", 0), {"username": None}])
async def test_peer_lookup_failure_keeps_delivery_and_drains_siblings(failure):
    adapter = make_adapter()
    sibling_started, sibling_finished = asyncio.Event(), asyncio.Event()
    async def lookup(path):
        if path.endswith("/peer-bot"):
            await sibling_started.wait()
            if isinstance(failure, Exception):
                raise failure
            return failure
        sibling_started.set()
        try:
            return {"username": "other-bot", "is_bot": True}
        finally:
            sibling_finished.set()
    adapter._api_get = AsyncMock(side_effect=lookup)
    event = posted("@hermes-bot ask @peer-bot and @other-bot please")
    await adapter._handle_ws_event(event)
    assert sibling_finished.is_set()
    adapter.handle_message.assert_awaited_once()
    assert adapter.handle_message.call_args[0][0].text == "ask @peer-bot and please"
    await adapter._handle_ws_event(event)
    adapter.handle_message.assert_awaited_once()
    adapter._api_get = AsyncMock(return_value={"username": "next-bot", "is_bot": True})
    await adapter._handle_ws_event(posted("@hermes-bot ask @next-bot please", post="next"))
    assert adapter.handle_message.await_count == 2
    assert adapter.handle_message.call_args[0][0].text == "ask please"


@pytest.mark.asyncio
async def test_peer_mentions_resolve_bot_sender_and_thread_before_cleanup(monkeypatch):
    for key in ("MATTERMOST_ALLOWED_USERS", "GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS",
                "MATTERMOST_ALLOW_ALL_USERS", "MATTERMOST_BOT_USERS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MATTERMOST_ALLOW_BOTS", "all")

    adapter = make_adapter()
    adapter._session = object()
    runner = runner_for(adapter)
    seen_calls = []
    real_check = runner._make_adapter_auth_check(Platform.MATTERMOST)

    def wrapped_check(user_id, chat_type=None, chat_id=None, **kwargs):
        seen_calls.append((user_id, chat_type, chat_id, dict(kwargs)))
        return real_check(user_id, chat_type, chat_id, **kwargs)

    adapter.set_authorization_check(wrapped_check)

    async def lookup(path):
        if path == "users/peer-sender":
            return {"id": "peer-sender", "is_bot": True}
        if path == "users/username/other-bot":
            return {"username": "other-bot", "is_bot": True}
        return {}

    adapter._api_get = AsyncMock(side_effect=lookup)
    await adapter._handle_ws_event(posted(
        "@hermes-bot ask @other-bot please", user="peer-sender", root_id="root-1", post="bot-post"))

    event = adapter.handle_message.call_args[0][0]
    assert event.source.is_bot is True
    assert event.source.thread_id == "root-1"
    assert event.text == "ask please"
    assert ("peer-sender", "channel", "listed", {"is_bot": True, "thread_id": "root-1"}) in seen_calls


@pytest.mark.asyncio
async def test_channel_allowlist_bot_hint_verifies_bot_identity_and_respects_loop_guard(monkeypatch):
    for key in ("MATTERMOST_ALLOWED_USERS", "GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS",
                "MATTERMOST_ALLOW_ALL_USERS", "MATTERMOST_BOT_USERS", "MATTERMOST_ALLOW_BOTS"):
        monkeypatch.delenv(key, raising=False)

    adapter = make_adapter(groups={"listed": {"allow_from": ["bot-sender"]}})
    adapter._session = object()
    runner = runner_for(adapter)
    adapter.set_authorization_check(runner._make_adapter_auth_check(Platform.MATTERMOST))
    adapter._download_attachments = AsyncMock(return_value=(["/tmp/a.pdf"], ["application/pdf"]))

    async def lookup(path):
        if path == "users/bot-sender":
            return {"id": "bot-sender", "is_bot": True}
        if path == "users/username/other-bot":
            return {"username": "other-bot", "is_bot": True}
        return {}

    adapter._api_get = AsyncMock(side_effect=lookup)
    await adapter._handle_ws_event(posted(
        "@hermes-bot ask @other-bot please", user="bot-sender", post="p1",
        props={"from_bot": "true"}, file_ids=["f1"]))

    first = adapter.handle_message.call_args[0][0]
    assert first.source.is_bot is True
    assert first.text == "ask please"
    assert first.media_urls == ["/tmp/a.pdf"]

    # When the bot loop guard is cooling down, neither mention cleanup nor attachment fetch runs.
    monkeypatch.setattr(runner._bot_loop_guard_instance(), "blocked", lambda _conv: True)
    adapter._download_attachments.reset_mock()
    await adapter._handle_ws_event(posted(
        "@hermes-bot ask @third-bot please", user="bot-sender", post="p2",
        props={"from_bot": "true"}, file_ids=["f2"]))

    second = adapter.handle_message.call_args[0][0]
    assert second.source.is_bot is True
    assert second.text == "ask @third-bot please"
    assert second.media_urls == []
    adapter._download_attachments.assert_not_awaited()


@pytest.mark.asyncio
async def test_channel_allowlist_passes_session_authority_native_admission(tmp_path, monkeypatch):
    """Sender authorized only via groups.<channel_id>.allow_from passes SessionAuthority admit_native."""
    from gateway.platforms.base import SendResult
    from gateway.session_authority import initialize_session_authority
    from gateway.session_results import execution_result
    from persistence_assembly import close_stores_under
    from tests.waiting import async_wait_until

    for key in ("MATTERMOST_ALLOWED_USERS", "GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS",
                "MATTERMOST_ALLOW_ALL_USERS", "MATTERMOST_ALLOW_BOTS"):
        monkeypatch.delenv(key, raising=False)

    cfg = PlatformConfig(
        enabled=True, token="test-token",
        extra={"url": "https://mm.example.com", "groups": {"listed": {"allow_from": ["allowed"]}}},
    )
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions", platforms={Platform.MATTERMOST: cfg}))
    adapter = MattermostAdapter(cfg)
    adapter._bot_user_id, adapter._bot_username = "own-bot", "hermes-bot"
    adapter.gateway_runner, runner.adapters = runner, {Platform.MATTERMOST: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="mm-group")
    runner._wire_adapter_handlers(adapter)
    sent, turns = [], []

    async def send(chat_id, content, **_):
        sent.append((chat_id, content))
        return SendResult(success=True, message_id="s")

    async def turn(event, *_args, **_kwargs):
        turns.append((event.source.chat_id, event.source.user_id, event.text))
        execution_result.get()["result"] = {"final_response": "ok", "messages": []}
        return "ok"

    monkeypatch.setattr(adapter, "send", send)
    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
    try:
        await adapter._handle_ws_event(posted("@hermes-bot hello from channel", post="p-ok"))
        await async_wait_until(lambda: len(sent) >= 1, timeout=20, what="reply to channel allow_from post")
        assert sent == [("listed", "ok")]
        assert turns == [("listed", "allowed", "hello from channel")]
        # Excluded user and ambiguous blank chat_type stay denied under allow_adapter_delegation=False.
        assert runner._is_user_authorized(
            SessionSource(platform=Platform.MATTERMOST, user_id="denied", chat_id="listed", chat_type="channel"),
            allow_adapter_delegation=False,
        ) is False
        assert runner._is_user_authorized(
            SessionSource(platform=Platform.MATTERMOST, user_id="allowed", chat_id="listed", chat_type=""),
            allow_adapter_delegation=False,
        ) is False
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


def test_group_sender_allowlist_direct_evaluation_without_delegation(monkeypatch):
    """Per-group allow_from/allowFrom verifies concrete user_id with allow_adapter_delegation=False."""
    for key in ("MATTERMOST_ALLOWED_USERS", "GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS",
                "MATTERMOST_ALLOW_ALL_USERS"):
        monkeypatch.delenv(key, raising=False)
    adapter = make_adapter(groups={
        "MixedCase": {"allowFrom": ["alice"]},
        "*": {"allow_from": ["fallback"]},
    })
    runner = runner_for(adapter)

    def auth(user_id, chat_id, chat_type="channel"):
        return runner._is_user_authorized(
            SessionSource(platform=Platform.MATTERMOST, user_id=user_id, chat_id=chat_id, chat_type=chat_type),
            allow_adapter_delegation=False,
        )

    assert auth("alice", "mixedcase") is True
    assert auth("bob", "mixedcase") is False
    assert auth("fallback", "other-chan") is True
    assert auth("alice", "other-chan") is False
    assert auth("alice", "mixedcase", chat_type="") is False
    monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "true")
    # Non-empty matched group sender list explicitly rejects unlisted user even under GATEWAY_ALLOW_ALL_USERS.
    assert auth("bob", "mixedcase") is False


@pytest.mark.asyncio
async def test_strip_peer_mentions_ellipsis_timeout_cache_and_unclosed_backticks(monkeypatch):
    import time as _time

    adapter = make_adapter()
    seen_paths = []

    async def lookup(path):
        seen_paths.append(path)
        if path == "users/username/peer-bot":
            return {"username": "peer-bot", "is_bot": True}
        return {}

    adapter._api_get = AsyncMock(side_effect=lookup)
    # Ellipsis must skip ".." paths without sending path-traversal lookups or wasting budget.
    cleaned = await adapter._strip_peer_bot_mentions("ask @peer-bot... now")
    assert cleaned == "ask ... now"
    assert all(".." not in path for path in seen_paths)

    # Timeout on a sibling must not overwrite already-cached (True, expiry) peer-bot entries.
    never = asyncio.Event()

    async def slow_lookup(path):
        await never.wait()
        return {}

    adapter._api_get = AsyncMock(side_effect=slow_lookup)
    async def timeout_wait_for(fut, timeout=None):
        fut.cancel()
        raise TimeoutError

    monkeypatch.setattr("plugins.platforms.mattermost.adapter.asyncio.wait_for", timeout_wait_for)
    await adapter._strip_peer_bot_mentions("ask @peer-bot and @slow-bot")
    assert adapter._mention_users["peer-bot"][0] is True
    assert adapter._mention_users["slow-bot"][0] is False

    # Long unclosed backtick run must not backtrack quadratically.
    adapter._api_get = AsyncMock(return_value={})
    started = _time.monotonic()
    unclosed = "`" * 4000 + " hello"
    assert await adapter._strip_peer_bot_mentions(unclosed) == unclosed
    assert _time.monotonic() - started < 0.5
