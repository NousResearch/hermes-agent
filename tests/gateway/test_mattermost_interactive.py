"""Unit tests for the Mattermost interactive layer.

Covers the pure payload/gating helpers behind the native button cards (exec approvals, model
picker, clarify), the slash-confirm card, and the slash-bridge autocomplete registration.
Listener-level behaviour (an aiohttp callback receiving taps) is exercised in the acceptance
run against a live server, not here.

The adapter lives in a plugin module, so it is loaded by path rather than imported as a package.
"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

_ADAPTER_PATH = Path(__file__).resolve().parents[2] / "plugins" / "platforms" / "mattermost" / "adapter.py"


def _load_adapter():
    spec = importlib.util.spec_from_file_location("mm_adapter_under_test", _ADAPTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mm = _load_adapter()


@pytest.fixture()
def adapter(monkeypatch):
    """An adapter instance with hermetic config lookup.

    ``_extra_or_secret`` is replaced with a plain dict lookup so the gating tests assert the
    gating logic itself, not the platform-config resolution (covered by its own tests upstream).
    """
    monkeypatch.setattr(
        mm, "_extra_or_secret",
        lambda extra, key, env_name, default="", **_: extra.get(key, default),
    )
    inst = mm.MattermostAdapter.__new__(mm.MattermostAdapter)
    inst._bot_username = "jarvis"
    inst._bot_user_id = "bot-user-id"
    inst._cb_host, inst._cb_port, inst._cb_secret = "127.0.0.1", 18766, "test-secret"
    inst._cb_rate = {}
    inst._cb_peer_nets = None
    inst._cb_peer_pending = False
    inst._cb_peer_retry = None
    inst._cb_runner = None
    inst._cb_pending = {}
    inst._mm_pickers = {}
    inst._mm_clarifies = {}
    inst._mm_confirms = {}
    inst.config = SimpleNamespace(extra={})
    return inst


# --- payload helpers -------------------------------------------------------

def test_with_mentions_disabled_merges_existing_props():
    payload = mm._with_mentions_disabled({"props": {"attachments": []}})
    assert payload["props"] == {"attachments": [], "disable_mentions": True}


def test_with_mentions_disabled_creates_props_when_absent():
    assert mm._with_mentions_disabled({})["props"] == {"disable_mentions": True}


def test_channel_id_set_parses_csv_and_list():
    assert mm._channel_id_set(" a , b ,, c ") == {"a", "b", "c"}
    assert mm._channel_id_set(["x", " y "]) == {"x", "y"}
    assert mm._channel_id_set("") == set()


def test_update_response_uses_native_update_and_strips_buttons():
    resp = mm.MattermostAdapter._mm_update_response("✅ Approved")
    assert resp == {"update": {"message": "✅ Approved", "props": {}}}


def test_error_response_uses_error_message():
    resp = mm.MattermostAdapter._mm_error_response("⌛ expired")
    assert resp == {"error": {"message": "⌛ expired"}}


def test_picker_action_id_is_alphanumeric_and_context_carries_routing(adapter):
    action = adapter._picker_action("Approve Once", "sc", "once")
    assert action["id"].isalnum(), "Mattermost's do-action route matches [A-Za-z0-9]+ only"
    assert action["type"] == "button"
    assert action["integration"]["context"] == {"pk": "sc", "v": "once"}
    assert action["integration"]["url"].endswith("/mm-callback/test-secret")


def test_picker_action_truncates_long_labels(adapter):
    action = adapter._picker_action("x" * 500, "cl", 1)
    assert len(action["name"]) <= 100


# --- channel gating -------------------------------------------------------

def test_gating_drops_ambient_channel_chatter(adapter):
    assert adapter._apply_channel_gating("chan", "hello there") is None


def test_gating_strips_mention(adapter):
    assert adapter._apply_channel_gating("chan", "@jarvis what time is it") == "what time is it"


def test_gating_strips_id_form_mention(adapter):
    assert adapter._apply_channel_gating("chan", "@bot-user-id /status") == "/status"


def test_gating_accepts_slash_command_without_mention(adapter):
    # Slash-bridge posts arrive exactly as typed, with no @mention to satisfy the gate.
    assert adapter._apply_channel_gating("chan", "/model") == "/model"
    assert adapter._apply_channel_gating("chan", "/model deepseek-flash") == "/model deepseek-flash"


def test_gating_still_drops_unknown_slash_names(adapter):
    assert adapter._apply_channel_gating("chan", "/definitely-not-a-command") is None


def test_gating_allowed_channels_is_a_whitelist(adapter, monkeypatch):
    monkeypatch.setattr(
        mm, "_extra_or_secret",
        lambda extra, key, env_name, default="", **_: {"allowed_channels": "other"}.get(key, default),
    )
    assert adapter._apply_channel_gating("chan", "/model") is None
    assert adapter._apply_channel_gating("other", "/model") == "/model"


def test_gating_free_response_channel_skips_mention(adapter, monkeypatch):
    monkeypatch.setattr(
        mm, "_extra_or_secret",
        lambda extra, key, env_name, default="", **_: {"free_response_channels": "chan"}.get(key, default),
    )
    assert adapter._apply_channel_gating("chan", "ambient chatter") == "ambient chatter"


def test_gating_require_mention_false_accepts_plain_text(adapter, monkeypatch):
    monkeypatch.setattr(
        mm, "_extra_or_secret",
        lambda extra, key, env_name, default="", **_: {"require_mention": "false"}.get(key, default),
    )
    assert adapter._apply_channel_gating("chan", "hello") == "hello"


# --- slash-command recognition -------------------------------------------

@pytest.mark.parametrize("text", ["/model", "/MODEL", "/model deepseek-flash", "/reset", "/help skills"])
def test_slash_command_recognition_accepts_registered_names(text):
    assert mm._is_registered_slash_command(text) is True


@pytest.mark.parametrize("text", ["hello", "/", "", "see /model in the docs", "/not-a-real-command"])
def test_slash_command_recognition_rejects_other_text(text):
    assert mm._is_registered_slash_command(text) is False


# --- forged-tap defenses (PR #165395 review feedback) -----------------------
#
# Mattermost signs nothing on an integration-action callback and the callback URL ships
# inside the card's props, so the handler treats the body as a SELF-REPORT: identity is
# only honoured once re-read from the server (_tapper_verified) and the tap is bound to
# the registry's own card state. These exercise that chain at the handler level.

import json as _json
import time as _time


class _FakeRequest:
    """Minimal aiohttp.web.Request stand-in for _handle_mm_callback."""

    def __init__(self, payload, secret="test-secret", remote="203.0.113.7", headers=None):
        self.match_info = {"secret": secret}
        self.remote = remote
        self._payload = payload
        # Mattermost's server-side relay: JSON content type, NO Origin, NO Sec-Fetch-Site.
        self.headers = {"Content-Type": "application/json"} if headers is None else headers

    async def json(self):
        return self._payload


def _stub_mm_api(inst, members_ok):
    """Mattermost API stand-in: channel-membership lookups answer per `members_ok`."""

    async def fake_get(path):
        parts = path.split("/")
        if len(parts) == 4 and parts[0] == "channels" and parts[2] == "members":
            if not members_ok:
                return {}  # 404 from Mattermost: not a member (or the API is down) -> fail closed
            return {"channel_id": parts[1], "user_id": parts[3]}
        return {"type": "O"}

    inst._api_get = fake_get


def _approval_entry():
    return {"req1": {"post_id": "post-1", "channel_id": "chan-1", "session_key": "s",
                     "request_id": "req1", "created": _time.monotonic()}}


def test_rate_limiter_blocks_over_quota_per_ip(adapter):
    for _ in range(60):
        assert adapter._cb_rate_limited("1.2.3.4") is False
    assert adapter._cb_rate_limited("1.2.3.4") is True, "61st hit in the window is refused"
    assert adapter._cb_rate_limited("5.6.7.8") is False, "budget is per source ip"


@pytest.mark.asyncio
async def test_tapper_verified_is_fail_closed(adapter):
    _stub_mm_api(adapter, members_ok=True)
    assert await adapter._tapper_verified("u1", "c1") is True
    assert await adapter._tapper_verified("", "c1") is False, "no claimed identity"
    assert await adapter._tapper_verified("u1", "") is False, "no channel to check against"
    _stub_mm_api(adapter, members_ok=False)
    assert await adapter._tapper_verified("u1", "c1") is False, "non-member / API failure refuses"


@pytest.mark.asyncio
async def test_forged_tap_by_channel_non_member_is_refused_and_card_stays_live(adapter):
    """The exact review scenario: a channel member NOT on the allowlist forges user_id."""
    adapter._cb_pending = _approval_entry()
    _stub_mm_api(adapter, members_ok=False)
    monkey = adapter  # silence the sender gate: the refusal must come from identity, not it
    monkey._is_sender_authorized = lambda *a, **k: True
    payload = {"user_id": "whoever", "user_name": "whoever", "post_id": "post-1",
               "channel_id": "chan-1", "context": {"rid": "req1", "ch": "once"}}
    resp = await adapter._handle_mm_callback(_FakeRequest(payload))
    body = _json.loads(resp.text)
    assert "error" in body and "update" not in body, "refusal must not settle the card"
    assert "req1" in adapter._cb_pending and not adapter._cb_pending["req1"].get("settled")


@pytest.mark.asyncio
async def test_forged_tap_with_mismatched_post_is_refused(adapter):
    """A live rid paired with some other card's post_id cannot borrow its way through."""
    adapter._cb_pending = _approval_entry()
    _stub_mm_api(adapter, members_ok=True)
    payload = {"user_id": "u1", "user_name": "u1", "post_id": "OTHER-post",
               "channel_id": "chan-1", "context": {"rid": "req1", "ch": "always"}}
    resp = await adapter._handle_mm_callback(_FakeRequest(payload))
    body = _json.loads(resp.text)
    assert "error" in body and "update" not in body
    assert "req1" in adapter._cb_pending and not adapter._cb_pending["req1"].get("settled")


@pytest.mark.asyncio
async def test_callback_rate_limit_enforced_at_the_handler(adapter):
    adapter._cb_pending = {}
    payload = {"user_id": "u1", "context": {"rid": "nope", "ch": "once"}}
    for _ in range(60):
        resp = await adapter._handle_mm_callback(_FakeRequest(payload))
        assert resp.status in (200, 400), "unknown rid answers with an error, not a refusal"
    resp = await adapter._handle_mm_callback(_FakeRequest(payload))
    assert resp.status == 429


@pytest.mark.asyncio
async def test_clarify_tap_from_non_member_stays_out(adapter):
    adapter._mm_clarifies = {"p1": {"post_id": "p1", "chat_id": "c1", "clarify_id": "cl1",
                                    "session_key": "s", "choices": ["a", "b"],
                                    "created": _time.monotonic()}}
    _stub_mm_api(adapter, members_ok=False)
    resp = await adapter._handle_mm_clarify_tap("p1", "0", "attacker", "attacker")
    body = _json.loads(resp.text)
    assert "error" in body and "update" not in body
    assert "p1" in adapter._mm_clarifies, "refused taps never consume the card"


@pytest.mark.asyncio
async def test_confirm_tap_from_non_member_stays_out(adapter):
    adapter._mm_confirms = {"p1": {"post_id": "p1", "chat_id": "c1", "confirm_id": "cf1",
                                   "session_key": "s", "created": _time.monotonic()}}
    _stub_mm_api(adapter, members_ok=False)
    resp = await adapter._handle_mm_confirm_tap("p1", "always", "attacker", "attacker")
    body = _json.loads(resp.text)
    assert "error" in body and "update" not in body
    assert "p1" in adapter._mm_confirms, "a forged Always-Approve must not persist"


@pytest.mark.asyncio
async def test_picker_tap_from_non_member_stays_out(adapter):
    adapter._mm_pickers = {"p1": {"post_id": "p1", "chat_id": "c1", "providers": [],
                                  "model_list": ["m"], "on_model_selected": lambda *a, **k: None}}
    _stub_mm_api(adapter, members_ok=False)
    resp = await adapter._handle_mm_picker_tap("p1", "mm", "0", "attacker", "attacker")
    body = _json.loads(resp.text)
    assert "error" in body and "update" not in body
    assert "p1" in adapter._mm_pickers


# --- sender-allowlist parity (review round 2, P1: any channel member answers) ---
#
# A TAP bypasses the message path, so it must run the same default-deny allowlist gate the
# typed answer would hit: a verified channel member whose messages the gateway would ignore
# cannot settle a card by tapping it. Refusals come WITHOUT claiming, so the card stays
# live for an authorized user either way.

def _stub_sender_gate(inst, authorized):
    """Sender-gate stand-in: the allowlist verdict is the test variable, not the config."""
    inst._is_sender_authorized = lambda *a, **k: authorized


@pytest.mark.asyncio
async def test_clarify_tap_by_member_off_allowlist_refused_card_stays_live(adapter):
    adapter._mm_clarifies = {"p1": {"post_id": "p1", "chat_id": "c1", "clarify_id": "cl1",
                                    "session_key": "s", "choices": ["a", "b"],
                                    "created": _time.monotonic()}}
    _stub_mm_api(adapter, members_ok=True)  # a genuine channel member...
    _stub_sender_gate(adapter, False)       # ...but off the Hermes allowlist
    resp = await adapter._handle_mm_clarify_tap("p1", "0", "teammate", "teammate")
    body = _json.loads(resp.text)
    assert "error" in body and "update" not in body
    assert "p1" in adapter._mm_clarifies, "a sender-gate refusal must not consume the card"


@pytest.mark.asyncio
async def test_confirm_tap_by_member_off_allowlist_refused_and_resolve_untouched(adapter):
    adapter._mm_confirms = {"p1": {"post_id": "p1", "chat_id": "c1", "confirm_id": "cf1",
                                   "session_key": "s", "created": _time.monotonic()}}
    _stub_mm_api(adapter, members_ok=True)
    _stub_sender_gate(adapter, False)
    resp = await adapter._handle_mm_confirm_tap("p1", "always", "teammate", "teammate")
    body = _json.loads(resp.text)
    assert "error" in body and "update" not in body
    assert "p1" in adapter._mm_confirms, "Always-Approve must not persist across a gate refusal"


@pytest.mark.asyncio
async def test_picker_tap_by_member_off_allowlist_refused(adapter):
    adapter._mm_pickers = {"p1": {"post_id": "p1", "chat_id": "c1", "providers": [],
                                  "model_list": ["m"], "on_model_selected": lambda *a, **k: None}}
    _stub_mm_api(adapter, members_ok=True)
    _stub_sender_gate(adapter, False)
    resp = await adapter._handle_mm_picker_tap("p1", "mm", "0", "teammate", "teammate")
    body = _json.loads(resp.text)
    assert "error" in body and "update" not in body
    assert "p1" in adapter._mm_pickers


@pytest.mark.asyncio
async def test_sender_gate_sees_the_resolved_chat_type(adapter):
    """The gate runs with (sender, chat_type, chat_id) faithfully, as the message path does:
    _stub_mm_api answers channels/c1 with type "O" -> "channel"."""
    calls = []

    def gate(uid, chat_type=None, chat_id=None, **kw):
        calls.append((uid, chat_type, chat_id))
        return False

    adapter._is_sender_authorized = gate
    adapter._mm_confirms = {"p1": {"post_id": "p1", "chat_id": "c1", "confirm_id": "cf1",
                                   "session_key": "s", "created": _time.monotonic()}}
    _stub_mm_api(adapter, members_ok=True)
    await adapter._handle_mm_confirm_tap("p1", "once", "u9", "u9")
    assert calls == [("u9", "channel", "c1")]


@pytest.mark.asyncio
async def test_gate_none_is_not_a_refusal_clarify_tap_proceeds(adapter):
    """The "no check registered" verdict stays a pass-through: with the gate answering None the
    tap reaches the authority gate exactly as it did before (cl1 is nothing-pending: never
    refused, so the tap settles as expired-notice rather than being blocked)."""
    adapter._mm_clarifies = {"p1": {"post_id": "p1", "chat_id": "c1", "clarify_id": "cl1",
                                    "session_key": "s", "choices": ["a", "b"],
                                    "created": _time.monotonic()}}
    _stub_mm_api(adapter, members_ok=True)
    adapter._is_sender_authorized = lambda *a, **k: None
    resp = await adapter._handle_mm_clarify_tap("p1", "0", "u1", "u1")
    body = _json.loads(resp.text)
    assert "p1" not in adapter._mm_clarifies, "None-gate must be a pass-through"
    assert "update" in body


# --- callback peer pinning (review round 3, P1: forged tap resolves approvals as anyone) --
#
# The URL secret is a bearer capability that ships in the card's props, so on any bind
# that reaches beyond loopback the NETWORK POSITION must be enforced, not merely
# recommended: only the Mattermost server's own peer address may deliver taps.

import ipaddress as _ip


@pytest.mark.asyncio
async def test_non_pinned_peer_refused_before_anything_else(adapter):
    adapter._cb_peer_nets = [_ip.ip_network("198.51.100.7")]
    adapter._cb_pending = _approval_entry()
    resp = await adapter._handle_mm_callback(_FakeRequest(
        {"user_id": "u1", "context": {"rid": "req1", "ch": "once"}},
        secret="test-secret", remote="203.0.113.7"))
    assert resp.status == 403
    assert "req1" in adapter._cb_pending, "a refused peer must never touch the card"


@pytest.mark.asyncio
async def test_pinned_peer_passes_the_gate(adapter):
    adapter._cb_peer_nets = [_ip.ip_network("198.51.100.0/29")]
    adapter._cb_pending = {}
    resp = await adapter._handle_mm_callback(_FakeRequest(
        {"user_id": "u1", "context": {"rid": "nope", "ch": "once"}},
        secret="test-secret", remote="198.51.100.7"))
    assert resp.status != 403, "a pinned peer reaches the normal (here unknown-rid) path"


# --- browser-delivery refusal (review round 5, P1: forged taps via a page in the
# --- operator's browser; the loopback port is reachable and the secret ships in props) --

@pytest.mark.asyncio
async def test_browser_origin_tap_refused_card_untouched(adapter):
    adapter._cb_pending = _approval_entry()
    resp = await adapter._handle_mm_callback(_FakeRequest(
        {"user_id": "u1", "context": {"rid": "req1", "ch": "once"}},
        secret="test-secret", remote="127.0.0.1",
        headers={"Content-Type": "text/plain", "Origin": "http://evil.test",
                 "Sec-Fetch-Site": "cross-site"}))
    assert resp.status == 403
    assert "req1" in adapter._cb_pending, "a browser-delivered tap must never touch the card"


@pytest.mark.asyncio
async def test_sec_fetch_cross_site_refused_even_without_origin(adapter):
    adapter._cb_pending = _approval_entry()
    resp = await adapter._handle_mm_callback(_FakeRequest(
        {"user_id": "u1", "context": {"rid": "req1", "ch": "once"}},
        secret="test-secret", remote="127.0.0.1",
        headers={"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"}))
    assert resp.status == 403
    assert "req1" in adapter._cb_pending


@pytest.mark.asyncio
async def test_form_encoded_post_refused(adapter):
    adapter._cb_pending = _approval_entry()
    resp = await adapter._handle_mm_callback(_FakeRequest(
        {"user_id": "u1", "context": {"rid": "req1", "ch": "once"}},
        secret="test-secret", remote="127.0.0.1",
        headers={"Content-Type": "application/x-www-form-urlencoded"}))
    assert resp.status == 403
    assert "req1" in adapter._cb_pending


@pytest.mark.asyncio
async def test_server_to_server_headers_pass_the_browser_gate(adapter):
    adapter._cb_pending = {}
    resp = await adapter._handle_mm_callback(_FakeRequest(  # default headers = MM relay shape
        {"user_id": "u1", "context": {"rid": "nope", "ch": "once"}},
        secret="test-secret", remote="127.0.0.1"))
    assert resp.status != 403, "the browser gate must not fire on server-to-server relays"


@pytest.mark.asyncio
async def test_configure_peers_prefers_the_explicit_list(adapter):
    adapter._cb_bind = "0.0.0.0"
    adapter.config = SimpleNamespace(extra={"callback_allowed_peers": "10.0.0.5, 192.168.0.0/24"})
    await adapter._cb_configure_peers()
    assert adapter._cb_peer_nets == [_ip.ip_network("10.0.0.5"), _ip.ip_network("192.168.0.0/24")]


@pytest.mark.asyncio
async def test_configure_peers_derives_the_server_url_host(adapter, monkeypatch):
    import asyncio as _aio
    adapter._cb_bind = "0.0.0.0"
    adapter._base_url = "http://mm.invalid:8065"

    async def fake_ai(*args, **kw):  # patched at class level: called bound, (loop, host, port, ...)
        return [(2, 1, 6, "", ("198.51.100.9", 0))]

    monkeypatch.setattr(_aio.get_running_loop().__class__, "getaddrinfo", fake_ai)
    await adapter._cb_configure_peers()
    assert adapter._cb_peer_nets == [_ip.ip_network("198.51.100.9")]
    assert adapter._cb_peer_allowed("198.51.100.9") is True
    assert adapter._cb_peer_allowed("203.0.113.7") is False


@pytest.mark.asyncio
async def test_configure_peers_fails_closed_when_derivation_fails(adapter, monkeypatch):
    import asyncio as _aio
    adapter._cb_bind = "0.0.0.0"
    adapter._base_url = "http://unresolvable.invalid:8065"

    async def boom(*args, **kw):  # bound call, see above
        raise OSError("no dns")

    monkeypatch.setattr(_aio.get_running_loop().__class__, "getaddrinfo", boom)
    await adapter._cb_configure_peers()
    assert adapter._cb_peer_nets is None
    assert adapter._cb_peer_pending is True, "unresolved peers beyond loopback must gate, not warn"
    assert adapter._cb_peer_allowed("203.0.113.7") is False, "a stranger is refused while pending"
    if adapter._cb_peer_retry is not None:
        adapter._cb_peer_retry.cancel()


@pytest.mark.asyncio
async def test_pending_peers_recover_when_dns_returns(adapter, monkeypatch):
    import asyncio as _aio
    adapter._cb_bind = "0.0.0.0"
    adapter._base_url = "http://mm.invalid:8065"
    ok = {"resolved": False}

    async def maybe(*args, **kw):  # bound call, see above: DNS outage, then back
        if not ok["resolved"]:
            raise OSError("dns outage")
        return [(2, 1, 6, "", ("198.51.100.9", 0))]

    monkeypatch.setattr(_aio.get_running_loop().__class__, "getaddrinfo", maybe)
    await adapter._cb_configure_peers()
    assert adapter._cb_peer_pending is True
    ok["resolved"] = True
    await adapter._cb_configure_peers(quiet=True)  # what the background retry does
    assert adapter._cb_peer_pending is False
    assert adapter._cb_peer_nets == [_ip.ip_network("198.51.100.9")]
    assert adapter._cb_peer_allowed("198.51.100.9") is True
    assert adapter._cb_peer_allowed("203.0.113.7") is False
    if adapter._cb_peer_retry is not None:
        adapter._cb_peer_retry.cancel()


@pytest.mark.asyncio
async def test_loopback_bind_without_config_stays_unpinned(adapter, monkeypatch):
    import asyncio as _aio
    adapter._cb_bind = "127.0.0.1"
    adapter._base_url = "http://mm.invalid:8065"

    async def never(*args, **kw):  # bound call, see above; patched on the loop class
        raise AssertionError("loopback bind must not derive peers")

    monkeypatch.setattr(_aio.get_running_loop().__class__, "getaddrinfo", never)
    await adapter._cb_configure_peers()
    assert adapter._cb_peer_nets is None
    assert adapter._cb_peer_pending is False, "loopback needs no pinning and must never gate"
