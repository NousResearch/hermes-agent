"""Exec-approval button cards (legacy attachment actions) for the Mattermost adapter.

Behavior contracts, live-verified against Mattermost 11.9.0 (see the adapter sibling
``plugins/platforms/mattermost/exec_approval.py`` docstrings for the server-side gates
these tests pin): action IDs must match ``[A-Za-z0-9]+``, the card rides in
``props.attachments`` (mm_blocks is stripped when the server flag is off).

Presses follow the shared card contract (``approval.gate.resolve_gateway_approval_card`` +
``gateway.approval_actor``): a press is gated by the platform allowlist like a typed
``/approve``, a card answers only the request it was rendered for, honours
``approvals.approvers``, and stays Deny-only until its card shows the whole command. The
contract tests drive the REAL resolver, not a mock.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.mattermost import approval_server
from plugins.platforms.mattermost.adapter import MattermostAdapter
from plugins.platforms.mattermost.exec_approval import (
    action_response,
    approval_actions_config,
    build_approval_props,
    build_ntfy_escalation,
    deny_only_notice,
    parse_action_payload,
)

_ACTIONS_URL = "http://192.0.2.10:8647"
_ACTIONS_CFG = {"approval_actions_url": _ACTIONS_URL, "approval_actions_secret": "s3cret",
                "approval_actions_port": 0, "approval_escalate_after": 0}  # port 0 = ephemeral bind

# Keys the base adapter passes for a full (non-smart-denied) approval.
_FULL_ACTIONS = [("Approve once", "once", "primary"), ("Approve session", "session", ""),
                 ("Always approve", "always", ""), ("Deny", "deny", "danger")]


class _FakePrompt:
    chat_id, session_key = "chan123", "agent:main:mattermost:dm:abc"
    command, description, smart_denied = "dd if=/dev/zero of=/tmp/x", "destructive", False
    metadata, text = None, "Hermes wants to run a command that needs your OK"
    actions = _FULL_ACTIONS
    request_id = "req-1"


_ADMIT_ALL = object()


def _make_adapter(extra=None, allowed=_ADMIT_ALL, bot_id=""):
    """An adapter wired the way the gateway wires it: the runner's auth callback installed
    (``allowed`` = the user ids the platform allowlist admits; default everyone, ``None`` = no
    callback registered) and the channel lookup answered locally."""
    adapter = MattermostAdapter(PlatformConfig(enabled=True, token="tok",
                                               extra={"url": "https://mm.example.com", **(extra or {})}))
    if allowed is _ADMIT_ALL:
        adapter.set_authorization_check(lambda user_id, chat_type=None, chat_id=None, **kw: True)
    elif allowed is not None:
        admitted = set(allowed)  # type: ignore[call-overload]
        adapter.set_authorization_check(
            lambda user_id, chat_type=None, chat_id=None, **kw: user_id in admitted)

    async def fake_api_get(path):
        return {"type": "O", "team_id": ""} if path.startswith("channels/") else {}

    adapter._api_get = fake_api_get
    adapter._bot_user_id = bot_id
    return adapter


# --- config gate ---------------------------------------------------------------

class TestApprovalActionsConfig:
    def test_buttons_disabled_without_secret(self):
        assert approval_actions_config({"approval_actions_url": "http://x:1"}) is None

    def test_buttons_disabled_without_url(self):
        assert approval_actions_config({"approval_actions_secret": "s"}) is None

    def test_values_parsed(self):
        cfg = approval_actions_config(_ACTIONS_CFG)
        assert cfg["secret"] == "s3cret" and cfg["escalate_after"] == 0 and cfg["port"] == 0


# --- card payload ---------------------------------------------------------------

class TestBuildApprovalProps:
    def test_actions_use_legacy_attachment_format_with_legal_ids(self):
        props = build_approval_props(_FakePrompt(), f"{_ACTIONS_URL}/mattermost/approval/s3cret")
        att = props["attachments"][0]
        assert att["text"] == _FakePrompt.text
        # [A-Za-z0-9]+ only: this Mattermost build's action route rejects IDs with
        # underscores/hyphens at the router (404 "could not find the page").
        for action in att["actions"]:
            assert action["type"] == "button"
            assert action["id"] == action["id"].lower()
            assert action["id"].isalnum()
            assert action["integration"]["url"].endswith("/mattermost/approval/s3cret")

    def test_context_carries_session_choice_request_and_bot(self):
        props = build_approval_props(_FakePrompt(), f"{_ACTIONS_URL}/mattermost/approval/s3cret", "bot-a")
        contexts = [a["integration"]["context"] for a in props["attachments"][0]["actions"]]
        assert [c["choice"] for c in contexts] == ["once", "session", "always", "deny"]
        assert all(c["session_key"] == _FakePrompt.session_key for c in contexts)
        # every button names the one request its card answers, and the bot that posted it
        assert all(c["request_id"] == "req-1" and c["bot_id"] == "bot-a" for c in contexts)


# --- callback validation ----------------------------------------------------------

def _press(user_id="u1", choice="once", request_id: "str | None" = "req-1", session_key="s", **extra):
    context = {"session_key": session_key, "choice": choice}
    if request_id is not None:
        context["request_id"] = request_id
    return {"user_id": user_id, "user_name": "alice", "post_id": "p1", "channel_id": "chan123",
            "context": context, **extra}


class TestParseActionPayload:
    def test_ok_press_carries_request_id(self):
        verdict, fields = parse_action_payload(_press())
        assert verdict == "ok"
        assert fields is not None and fields["choice"] == "once" and fields["request_id"] == "req-1"
        assert fields["channel_id"] == "chan123"

    def test_press_without_request_id_is_stale(self):
        # a card from an older build cannot say which request it answers
        verdict, fields = parse_action_payload(_press(request_id=None))
        assert verdict == "stale" and fields is not None

    def test_invalid_choice_rejected(self):
        assert parse_action_payload(_press(choice="rm -rf /"))[0] == "invalid"

    def test_missing_presser_is_invalid(self):
        assert parse_action_payload(_press(user_id=""))[0] == "invalid"

    def test_non_dict_payload_is_invalid(self):
        assert parse_action_payload("nope")[0] == "invalid"
        assert parse_action_payload({"user_id": "u", "context": "nope"})[0] == "invalid"


class TestActionResponse:
    def test_settled_card_keeps_its_text_and_drops_the_buttons(self):
        """Review on #124063: the outcome used to replace the whole card, losing the command."""
        body = action_response("ok", {"user_name": "alice"}, "once", card_text=_FakePrompt.text)
        assert "Approved once by alice" in body["update"]["message"]
        [att] = body["update"]["props"]["attachments"]
        assert att["text"] == _FakePrompt.text and "actions" not in att  # record kept, no zombie buttons

    def test_untracked_card_settles_to_the_outcome_line(self):
        body = action_response("ok", {"user_name": "alice"}, "once")
        assert body["update"]["props"] == {}

    def test_deny_and_already_wording(self):
        from agent.i18n import t

        assert "Denied by alice" in action_response("ok", {"user_name": "alice"}, "deny")["update"]["message"]
        assert action_response("already", None)["update"]["message"] == t("platform.shared.approval_expired")

    def test_refused_stale_and_invalid_leave_the_card_live(self):
        # ephemeral reply to the presser only — no "update", so the card keeps its buttons
        assert action_response("refused", None, refusal="Only Alice can answer this approval.") == {
            "ephemeral_text": "Only Alice can answer this approval."}
        assert "update" not in action_response("stale", None)
        assert "update" not in action_response("invalid", None)

    def test_wording_goes_through_the_catalog(self, monkeypatch):
        """Review on #124063: the card strings were hard-coded English."""
        from agent import i18n

        monkeypatch.setenv("HERMES_LANGUAGE", "de")
        i18n.reset_language_cache()
        try:
            body = action_response("ok", {"user_name": "alice"}, "deny")
            assert body["update"]["message"] == i18n.t("platform.mattermost.approval.resolved_deny", lang="de",
                                                       user="alice")
            assert "Abgelehnt" in body["update"]["message"]
        finally:
            monkeypatch.delenv("HERMES_LANGUAGE")
            i18n.reset_language_cache()


# --- adapter flow -----------------------------------------------------------------

class TestSendExecApprovalPrompt:
    def test_unconfigured_falls_back_to_text_prompt(self):
        adapter = _make_adapter()
        result = adapter._approval_cfg
        assert result is None  # buttons off unless URL + secret are set

    @pytest.mark.asyncio
    async def test_card_posted_and_tracked(self, monkeypatch):
        adapter = _make_adapter(_ACTIONS_CFG)
        posted = {}

        async def fake_api_post(path, payload):
            posted["payload"] = payload
            return {"id": "post777"}

        monkeypatch.setattr(adapter, "_api_post", fake_api_post)
        prompt = _FakePrompt()
        result = await adapter.send_exec_approval(
            chat_id=prompt.chat_id, command=prompt.command, session_key=prompt.session_key,
            description=prompt.description, metadata=None)
        assert result.success and result.message_id == "post777"
        payload = posted["payload"]
        assert payload["channel_id"] == prompt.chat_id
        assert payload["props"]["attachments"][0]["actions"]  # card, not plain text
        assert adapter._approval_cards["post777"]["session_key"] == prompt.session_key
        await adapter.disconnect()

    @pytest.mark.asyncio
    async def test_resolution_cancels_pending_timers(self, monkeypatch):
        adapter = _make_adapter({**_ACTIONS_CFG, "approval_escalate_after": 300})

        async def fake_api_post(path, payload):
            return {"id": "post777"}

        monkeypatch.setattr(adapter, "_api_post", fake_api_post)
        import gateway.platforms.base_exec_approval as bea
        monkeypatch.setattr(bea, "approval_timeout_seconds", lambda: 600)
        await adapter.send_exec_approval(chat_id="c", command="x",
                                         session_key="agent:main:mattermost:dm:abc")
        card = adapter._approval_cards["post777"]
        assert card["escalate_task"] is not None and card["expire_task"] is not None
        adapter._mark_approval_card_resolved("post777")
        assert card["resolved"]
        await asyncio.sleep(0)  # let cancel() materialize on the tasks
        assert card["escalate_task"].cancelled()
        assert card["expire_task"].cancelled()
        await adapter.disconnect()


# --- ntfy escalation ---------------------------------------------------------------

class TestBuildNtfyEscalation:
    def test_view_action_deep_links_to_card(self):
        message, headers = build_ntfy_escalation("rm -rf /tmp/cache",
                                                 "https://mm.example.com/team/pl/post1")
        assert "rm -rf /tmp/cache" in message
        assert headers["Actions"] == "view, Open in Mattermost, https://mm.example.com/team/pl/post1, clear=true"
        assert headers["Priority"] == "high"

    def test_translated_headers_stay_latin1_safe(self, monkeypatch):
        """A translated title is not Latin-1; it goes RFC 2047-encoded, which ntfy decodes."""
        import base64

        from agent import i18n

        monkeypatch.setenv("HERMES_LANGUAGE", "ja")
        i18n.reset_language_cache()
        try:
            _, headers = build_ntfy_escalation("ls", "https://mm.example.com/team/pl/post1")
        finally:
            monkeypatch.delenv("HERMES_LANGUAGE")
            i18n.reset_language_cache()
        for value in headers.values():
            value.encode("latin-1")  # would raise for raw non-Latin-1 text
        assert headers["Title"].startswith("=?UTF-8?B?")
        decoded = base64.b64decode(headers["Title"][len("=?UTF-8?B?"):-2]).decode("utf-8")
        assert decoded == i18n.t("platform.mattermost.approval.ntfy_title", lang="ja")


# --- shared card contract, against the REAL resolver --------------------------------
# Same fixtures as tests/gateway/test_approval_requester_binding_adapters.py: Alice's turn raised
# the approval; Bob (admitted to the chat) presses. ``approvers: []`` narrows answering to Alice.

from tests.gateway.test_approval_requester_binding import DEFAULT, pending_from, write_approvers

REFUSAL = "Only Alice can answer this approval."
_SK = "agent:main:mattermost:group:chan123"


@pytest.fixture
def _clean_queues():
    from approval import gate as approval_mod

    approval_mod._gateway_queues.clear()
    yield
    approval_mod._gateway_queues.clear()


async def _click(adapter, payload):
    """Drive the real post-action handler the Mattermost server calls on a button press."""
    request = SimpleNamespace(json=lambda: asyncio.sleep(0, result=payload))
    response = await adapter._handle_approval_action(request)
    return json.loads(response.text)


def _alice_pending():
    return pending_from("u-alice", "Alice", _SK, platform="mattermost")


@pytest.mark.usefixtures("_clean_queues")
class TestCardContract:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(("approvers", "allowed"), [(DEFAULT, True), ([], False)])
    async def test_press_honours_approvals_approvers(self, approvers, allowed):
        write_approvers(approvers)
        entry = _alice_pending()
        body = await _click(_make_adapter(_ACTIONS_CFG),
                            _press(user_id="u-bob", session_key=_SK, request_id=entry.data["request_id"]))
        assert entry.event.is_set() is allowed
        if allowed:
            assert entry.result == "once" and body["update"]["props"] == {}
        else:
            assert body == {"ephemeral_text": REFUSAL}  # presser only — Alice's card stays live

    @pytest.mark.asyncio
    async def test_card_of_a_settled_request_never_resolves_the_next_one(self):
        """A session-scoped resolve would let an old card's Approve answer a NEWER request."""
        from agent.i18n import t
        from approval.gate import resolve_gateway_approval

        write_approvers(DEFAULT)
        first, second = _alice_pending(), _alice_pending()
        resolve_gateway_approval(_SK, "deny", request_id=first.data["request_id"])  # typed /deny
        body = await _click(_make_adapter(_ACTIONS_CFG),
                            _press(user_id="u-alice", session_key=_SK, request_id=first.data["request_id"]))
        assert not second.event.is_set()
        assert body["update"]["message"] == t("platform.shared.approval_expired")

    @pytest.mark.asyncio
    async def test_press_without_request_id_resolves_nothing(self):
        write_approvers(DEFAULT)
        entry = _alice_pending()
        body = await _click(_make_adapter(_ACTIONS_CFG),
                            _press(user_id="u-alice", session_key=_SK, request_id=None))
        assert not entry.event.is_set()
        assert "update" not in body and "/approve" in body["ephemeral_text"]

    @pytest.mark.asyncio
    async def test_approve_on_a_deny_only_request_resolves_nothing_and_deny_stays_live(self):
        from approval.gate import restrict_gateway_approval_card_to_deny

        write_approvers(DEFAULT)
        entry = _alice_pending()
        rid = entry.data["request_id"]
        restrict_gateway_approval_card_to_deny(_SK, rid)  # card could not show the whole command
        adapter = _make_adapter(_ACTIONS_CFG)
        body = await _click(adapter, _press(user_id="u-alice", session_key=_SK, request_id=rid))
        assert not entry.event.is_set()
        assert body == {"ephemeral_text": deny_only_notice()}  # card NOT wiped: Deny still answers
        body = await _click(adapter, _press(user_id="u-alice", choice="deny", session_key=_SK, request_id=rid))
        assert entry.result == "deny" and body["update"]["props"] == {}

    @pytest.mark.asyncio
    async def test_rendered_card_lifts_deny_only_and_its_approve_resolves(self, monkeypatch):
        """End to end: the real send path renders a card that shows the whole command, which lifts
        the request's Deny-only mark; that card's own Approve button then resolves it, and the
        settled card keeps the command text."""
        from approval.gate import restrict_gateway_approval_card_to_deny

        write_approvers(DEFAULT)
        entry = _alice_pending()
        rid = entry.data["request_id"]
        restrict_gateway_approval_card_to_deny(_SK, rid)  # every request starts Deny-only
        adapter = _make_adapter(_ACTIONS_CFG)
        posted = {}

        async def fake_api_post(path, payload):
            posted["payload"] = payload
            return {"id": "post777"}

        monkeypatch.setattr(adapter, "_api_post", fake_api_post)
        result = await adapter.send_exec_approval(chat_id="chan123", command="ls /tmp",
                                                  session_key=_SK, request_id=rid)
        assert result.success
        assert entry.card_deny_only is False  # the card showed the whole command
        [pending_att] = posted["payload"]["props"]["attachments"]
        once = next(a["integration"]["context"] for a in pending_att["actions"]
                    if a["integration"]["context"]["choice"] == "once")
        assert once["request_id"] == rid
        body = await _click(adapter, {"user_id": "u-alice", "user_name": "alice", "post_id": "post777",
                                      "channel_id": "chan123", "context": once})
        assert entry.result == "once" and "Approved once by alice" in body["update"]["message"]
        [att] = body["update"]["props"]["attachments"]
        assert att["text"] == pending_att["text"] and "ls /tmp" in att["text"] and "actions" not in att
        assert "post777" not in adapter._approval_cards  # settled → no longer tracked
        await adapter.disconnect()


@pytest.mark.usefixtures("_clean_queues")
class TestPressAllowlist:
    """Review on #124063: a press was never checked against ``MATTERMOST_ALLOWED_USERS``, so under the
    default ``approvers: ["*"]`` anyone who could see the card could approve, including a user the bot
    otherwise ignores. Typed ``/approve`` cannot do that: the inbound message is allowlist-gated."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("choice", ["once", "deny"])
    async def test_off_allowlist_presser_is_refused(self, choice):
        write_approvers(DEFAULT)
        entry = _alice_pending()
        adapter = _make_adapter(_ACTIONS_CFG, allowed={"u-alice", "u-bob"})
        body = await _click(adapter, _press(user_id="u-mallory", choice=choice, session_key=_SK,
                                            request_id=entry.data["request_id"]))
        assert not entry.event.is_set()
        assert body == {"ephemeral_text": REFUSAL}  # presser only; Alice's card stays live

    @pytest.mark.asyncio
    async def test_on_allowlist_presser_still_answers(self):
        write_approvers(DEFAULT)
        entry = _alice_pending()
        adapter = _make_adapter(_ACTIONS_CFG, allowed={"u-alice", "u-bob"})
        await _click(adapter, _press(user_id="u-bob", session_key=_SK, request_id=entry.data["request_id"]))
        assert entry.result == "once"

    @pytest.mark.asyncio
    async def test_allowlist_is_asked_about_the_cards_chat(self):
        write_approvers(DEFAULT)
        entry = _alice_pending()
        adapter = _make_adapter(_ACTIONS_CFG, allowed=None)
        asked = []

        def check(user_id, chat_type=None, chat_id=None, **kw):
            asked.append((user_id, chat_type, chat_id))
            return True

        adapter.set_authorization_check(check)
        await _click(adapter, _press(user_id="u-bob", session_key=_SK, request_id=entry.data["request_id"]))
        assert asked == [("u-bob", "channel", "chan123")] and entry.result == "once"

    @pytest.mark.asyncio
    async def test_no_auth_check_fails_closed_except_for_the_requester(self):
        """No callback registered (or one that raises) is not an admission: a bystander is refused,
        while the requester, who raised the request through the allowlist, still answers."""
        write_approvers(DEFAULT)
        entry = _alice_pending()
        rid = entry.data["request_id"]
        adapter = _make_adapter(_ACTIONS_CFG, allowed=None)
        body = await _click(adapter, _press(user_id="u-bob", session_key=_SK, request_id=rid))
        assert not entry.event.is_set() and body == {"ephemeral_text": REFUSAL}
        await _click(adapter, _press(user_id="u-alice", session_key=_SK, request_id=rid))
        assert entry.result == "once"


@pytest.mark.usefixtures("_clean_queues")
class TestTypingResumes:
    """Review on #124063: typing was paused when the card went out and never resumed after a press."""

    @pytest.mark.asyncio
    async def test_resolving_press_resumes_typing(self):
        write_approvers(DEFAULT)
        entry = _alice_pending()
        adapter = _make_adapter(_ACTIONS_CFG)
        adapter.pause_typing_for_chat("chan123")
        await _click(adapter, _press(user_id="u-alice", session_key=_SK, request_id=entry.data["request_id"]))
        assert entry.result == "once" and "chan123" not in adapter._typing_paused

    @pytest.mark.asyncio
    async def test_refused_press_leaves_typing_paused(self):
        write_approvers([])
        entry = _alice_pending()
        adapter = _make_adapter(_ACTIONS_CFG)
        adapter.pause_typing_for_chat("chan123")
        await _click(adapter, _press(user_id="u-bob", session_key=_SK, request_id=entry.data["request_id"]))
        assert not entry.event.is_set() and "chan123" in adapter._typing_paused


async def _http_press(port: "int | None", payload: dict, secret: str = "s3cret") -> dict:
    import aiohttp

    assert port, "listener not bound"
    async with aiohttp.ClientSession() as session:
        async with session.post(f"http://127.0.0.1:{port}/mattermost/approval/{secret}", json=payload) as resp:
            return {"status": resp.status, **(await resp.json())}


@pytest.mark.usefixtures("_clean_queues")
class TestSharedListener:
    """Review on #124063: each adapter bound its own ``approval_actions_port``, so a second bot in the
    same gateway process could not bind and fell back to text prompts. Bots naming the same port now
    share one listener, and a press reaches the bot whose card it is."""

    @pytest.mark.asyncio
    async def test_two_bots_share_one_listener_and_presses_route_by_bot(self):
        write_approvers(DEFAULT)
        bot_a = _make_adapter(_ACTIONS_CFG, allowed={"u-alice"}, bot_id="bot-a")
        bot_b = _make_adapter(_ACTIONS_CFG, allowed={"u-bob"}, bot_id="bot-b")
        try:
            assert await bot_a._ensure_approval_actions_server()
            assert await bot_b._ensure_approval_actions_server()  # second bot joins instead of failing to bind
            port = approval_server.bound_port(0)
            assert port and len([p for p in approval_server._listeners if p == 0]) == 1

            entry = _alice_pending()
            press = _press(user_id="u-bob", session_key=_SK, request_id=entry.data["request_id"])
            press["context"]["bot_id"] = "bot-b"  # Bob may answer through bot B; bot A ignores him
            body = await _http_press(port, press)
            assert body["status"] == 200 and entry.result == "once"

            other = _alice_pending()
            press = _press(user_id="u-bob", session_key=_SK, request_id=other.data["request_id"])
            press["context"]["bot_id"] = "bot-a"  # same presser through bot A: not admitted there
            body = await _http_press(port, press)
            assert not other.event.is_set() and body["ephemeral_text"] == REFUSAL
        finally:
            await bot_a.disconnect()
            await bot_b.disconnect()

    @pytest.mark.asyncio
    async def test_card_naming_an_unknown_bot_resolves_nothing(self):
        write_approvers(DEFAULT)
        bot_a = _make_adapter(_ACTIONS_CFG, bot_id="bot-a")
        try:
            assert await bot_a._ensure_approval_actions_server()
            entry = _alice_pending()
            press = _press(user_id="u-alice", session_key=_SK, request_id=entry.data["request_id"])
            press["context"]["bot_id"] = "bot-gone"
            body = await _http_press(approval_server.bound_port(0), press)
            assert not entry.event.is_set() and "update" not in body
        finally:
            await bot_a.disconnect()

    @pytest.mark.asyncio
    async def test_wrong_secret_is_404(self):
        bot_a = _make_adapter(_ACTIONS_CFG, bot_id="bot-a")
        try:
            assert await bot_a._ensure_approval_actions_server()
            body = await _http_press(approval_server.bound_port(0), _press(), secret="nope")
            assert body["status"] == 404
        finally:
            await bot_a.disconnect()

    @pytest.mark.asyncio
    async def test_bots_naming_the_same_fixed_port_all_get_buttons(self):
        """The reported failure: with a real port, the second bot's own bind hit EADDRINUSE."""
        import socket

        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        cfg = {**_ACTIONS_CFG, "approval_actions_port": port}
        bots = [_make_adapter(cfg, bot_id=f"bot-{i}") for i in range(3)]
        try:
            for bot in bots:
                assert await bot._ensure_approval_actions_server()
            assert approval_server.bound_port(port) == port
        finally:
            for bot in bots:
                await bot.disconnect()
        assert approval_server.bound_port(port) is None

    @pytest.mark.asyncio
    async def test_listener_outlives_the_first_bot_and_closes_with_the_last(self):
        bot_a = _make_adapter(_ACTIONS_CFG, bot_id="bot-a")
        bot_b = _make_adapter(_ACTIONS_CFG, bot_id="bot-b")
        assert await bot_a._ensure_approval_actions_server()
        assert await bot_b._ensure_approval_actions_server()
        port = approval_server.bound_port(0)
        await bot_a.disconnect()
        assert approval_server.bound_port(0) == port  # bot B still has its listener
        await bot_b.disconnect()
        assert approval_server.bound_port(0) is None


class TestApprovalCardLifecycle:
    """Review on #124063: a pressed card was retained forever, and with ``approvals.timeout: 0`` no
    card was ever reclaimed (the only pop lived in the expiry path)."""

    @pytest.mark.asyncio
    async def test_pressed_card_is_dropped_not_retained(self, monkeypatch):
        adapter = _make_adapter(_ACTIONS_CFG)

        async def fake_api_post(path, payload):
            return {"id": "post777"}

        monkeypatch.setattr(adapter, "_api_post", fake_api_post)
        await adapter.send_exec_approval(chat_id="c", command="x", session_key=_SK)
        assert len(adapter._approval_cards) == 1
        adapter._mark_approval_card_resolved("post777")
        assert adapter._approval_cards == {}
        await adapter.disconnect()

    @pytest.mark.asyncio
    async def test_cards_stay_bounded_when_approvals_never_expire(self, monkeypatch):
        import gateway.platforms.base_exec_approval as bea
        import plugins.platforms.mattermost.adapter as mm

        monkeypatch.setattr(bea, "approval_timeout_seconds", lambda: 0)  # timeout 0 → no expiry task
        monkeypatch.setattr(mm, "_APPROVAL_CARDS_MAX", 3)
        adapter = _make_adapter(_ACTIONS_CFG)
        ids = iter(range(10))

        async def fake_api_post(path, payload):
            return {"id": f"post{next(ids)}"}

        monkeypatch.setattr(adapter, "_api_post", fake_api_post)
        for _ in range(10):
            await adapter.send_exec_approval(chat_id="c", command="x", session_key=_SK)
        assert list(adapter._approval_cards) == ["post7", "post8", "post9"]  # newest kept
        await adapter.disconnect()  # resolving pops during disconnect: must not raise
        assert adapter._approval_cards == {}


@pytest.mark.usefixtures("_clean_queues")
class TestTimersBindToTheirOwnRequest:
    """Review on #124063: the escalation guard used the session-wide ``has_blocking_approval`` and the
    expiry patch never checked the card's request. With A settled outside the card while B is pending
    in the same session, A's timers must neither ring ntfy for B nor stamp A "timed out / NOT run"."""

    async def _card_for(self, monkeypatch, entry, post_id="postA"):
        import gateway.platforms.base_exec_approval as bea

        monkeypatch.setattr(bea, "approval_timeout_seconds", lambda: 600)
        adapter = _make_adapter({**_ACTIONS_CFG, "approval_escalate_after": 300})
        patches = []

        async def fake_api_post(path, payload):
            return {"id": post_id}

        async def fake_api(method, path, payload=None):
            patches.append((method, path, payload))
            return {}

        monkeypatch.setattr(adapter, "_api_post", fake_api_post)
        monkeypatch.setattr(adapter, "_api", fake_api)
        prompt = SimpleNamespace(**{k: getattr(_FakePrompt, k) for k in dir(_FakePrompt) if not k.startswith("_")})
        prompt.session_key, prompt.request_id = _SK, entry.data["request_id"]
        assert (await adapter._send_exec_approval_prompt(prompt)).success
        return adapter, adapter._approval_cards[post_id], patches

    @staticmethod
    def _ntfy_recorder(adapter, monkeypatch):
        monkeypatch.setenv("NTFY_TOPIC", "approvals")
        sent = []

        class _Resp:
            status = 200

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

        adapter._session = SimpleNamespace(post=lambda url, **kw: sent.append(url) or _Resp(), closed=True)
        return sent

    @pytest.mark.asyncio
    async def test_escalation_ignores_another_pending_request(self, monkeypatch):
        from approval.gate import resolve_gateway_approval

        a, b = _alice_pending(), _alice_pending()
        adapter, card, _ = await self._card_for(monkeypatch, a)
        sent = self._ntfy_recorder(adapter, monkeypatch)
        resolve_gateway_approval(_SK, "once", request_id=a.data["request_id"])  # host/typed approve of A
        await adapter._escalate_approval(card, 0)
        assert sent == [] and not b.event.is_set()
        await adapter.disconnect()

    @pytest.mark.asyncio
    async def test_escalation_still_rings_for_its_own_pending_request(self, monkeypatch):
        a = _alice_pending()
        adapter, card, _ = await self._card_for(monkeypatch, a)
        sent = self._ntfy_recorder(adapter, monkeypatch)
        monkeypatch.setattr(adapter, "_team_name_for_channel", lambda chat_id: asyncio.sleep(0, result="team"))
        await adapter._escalate_approval(card, 0)
        assert len(sent) == 1
        await adapter.disconnect()

    @pytest.mark.asyncio
    async def test_expiry_never_stamps_timeout_on_a_settled_request(self, monkeypatch):
        from gateway.platforms.base_exec_approval import format_approval_timed_out_notice
        from approval.gate import resolve_gateway_approval

        a, _b = _alice_pending(), _alice_pending()
        adapter, card, patches = await self._card_for(monkeypatch, a)
        resolve_gateway_approval(_SK, "once", request_id=a.data["request_id"])
        await adapter._expire_approval_card(card, 0)
        await asyncio.sleep(0)
        assert len(patches) == 1
        message = patches[0][2]["message"]
        assert format_approval_timed_out_notice(600) not in message and "answered elsewhere" in message
        [att] = patches[0][2]["props"]["attachments"]
        assert att["text"] == _FakePrompt.text and "actions" not in att  # buttons gone, command kept
        assert "postA" not in adapter._approval_cards
        await adapter.disconnect()

    @pytest.mark.asyncio
    async def test_expiry_still_times_out_its_own_pending_request(self, monkeypatch):
        from gateway.platforms.base_exec_approval import format_approval_timed_out_notice

        a = _alice_pending()
        adapter, card, patches = await self._card_for(monkeypatch, a)
        await adapter._expire_approval_card(card, 0)
        assert format_approval_timed_out_notice(0) in patches[-1][2]["message"]
        assert "actions" not in patches[-1][2]["props"]["attachments"][0]
        await adapter.disconnect()

    @pytest.mark.asyncio
    async def test_settle_of_its_request_retires_the_card_promptly(self, monkeypatch):
        a, b = _alice_pending(), _alice_pending()
        adapter, card, patches = await self._card_for(monkeypatch, a)
        assert len(a.observers) == 1 and b.observers == []  # observes ITS request only
        a.observers[0]("resolved")  # what the waiter does when A settles via any surface
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert card["resolved"] and "postA" not in adapter._approval_cards
        assert card["escalate_task"].done() and card["expire_task"].done()  # timers stopped (they swallow CancelledError)
        assert "answered elsewhere" in patches[-1][2]["message"]
        await adapter.disconnect()
