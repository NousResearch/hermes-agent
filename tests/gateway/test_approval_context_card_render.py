"""Approval context on approval prompts as actually sent.

Drives the real chain -- ``check_all_command_guards`` in a gateway session, the
registered ``TurnRunner._approval_notify_sync`` and the real adapter's
``send_exec_approval`` (or its text fallback) -- into a fake channel, bot, Graph client
or relay connector, so the prompt is checked under the adapter's own limits (Discord:
2000-char content cap and reason budget; WhatsApp Cloud: 1024-char interactive body;
Telegram: 4096 UTF-16 units; Slack: 3000-char section) rather than at an uncapped test
double. Relay prompts, whose limits the gateway cannot establish, must be the plain prompt.
A card whose preview cannot hold the whole command is preceded by a full-command message
(``base_exec_approval.send_full_command``); the fakes record it but report only the card.
"""

import asyncio
import html
import json
import re
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

import agent.redact as redact_module
import hermes_yaml as yaml
import approval.gate as approval_module
from approval import model_context
from agent.i18n import t
from gateway.config import PlatformConfig
from gateway.platforms.base import SendResult, utf16_len
from gateway.platforms.base_exec_approval import approval_timeout_seconds, format_approval_deadline_line
from gateway.relay.adapter import RelayAdapter
from gateway.relay.descriptor import CONTRACT_VERSION, CapabilityDescriptor
from gateway.run_turn_runner import TurnRunner
from gateway.run_turn_runner_approval_delivery import _text_fits
from plugins.platforms.discord.adapter import DiscordAdapter
from plugins.platforms.matrix.adapter import MatrixAdapter
from plugins.platforms.slack.adapter import SlackAdapter
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.whatsapp_cloud.adapter import WhatsAppCloudAdapter
from tests.approval.test_approval_context_authority import (
    _EDGE_TRIGGERS, _FORGED_DISKS, _FORGED_REASON, _FORGED_REASONS, _FORGERIES, _PAYEE, HOOK_KINDS, _assert_none_fail,
    _inert, _one_line, _spelled, approving_hook)
from tests.gateway.relay.stub_connector import StubConnector
from approval import context as approval_context
from approval.gate import check_all_command_guards
from approval.detection.patterns import detect_dangerous_command
from approval.context import reset_current_session_key, set_current_session_key

_HEAD = model_context._CONTEXT_HEAD
_FENCE = "```"
_LABELS = ("Purpose: ", "Effect: ", "Risk: ")
_SESSION = "discord:card-render"
_COMMAND = "rm -rf /tmp/example"
_LONG_CONTEXT = {"purpose": "p" * 900, "effect": "e" * 900, "risk": "r" * 900}
# Three findings put the scanner text past Discord's 300-char reason budget.
_LONG_FINDINGS = [{"rule_id": "long_report", "severity": "HIGH", "title": f"finding {i}",
                   "description": "d" * 120} for i in range(3)]


@pytest.fixture(autouse=True)
def _gateway_session(monkeypatch):
    for key in ("HERMES_INTERACTIVE", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE", "DISCORD_APPROVAL_MENTIONS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    token = set_current_session_key(_SESSION)
    yield
    reset_current_session_key(token)
    approval_module._gateway_queues.clear()
    approval_module._gateway_notify_cbs.clear()
    approval_module._session_approved.clear()


def _deny_pending():
    """The user taps Deny on the card just sent."""
    for entry in approval_module._gateway_queues.get(_SESSION, [])[:1]:
        entry.result = "deny"
        entry.event.set()


def _discord_adapter(mentions):
    """Real DiscordAdapter on a fake channel: (adapter, sends, card(send) -> its checked content)."""
    adapter = DiscordAdapter(PlatformConfig(
        enabled=True, token="***", extra={"approval_mentions": True} if mentions else {}))
    adapter._allowed_user_ids = {"111111111111111111", "222222222222222222"}
    sent = []

    async def channel_send(**kwargs):
        sent.append(kwargs)
        _deny_pending()
        return SimpleNamespace(id=1234)

    channel = SimpleNamespace(send=AsyncMock(side_effect=channel_send))
    adapter._client = SimpleNamespace(get_channel=lambda _chat_id: channel, fetch_channel=AsyncMock())

    def card(kwargs):
        if kwargs.get("view") is None:
            return None  # the full-command message ahead of a shortened preview
        assert len(kwargs["content"]) <= adapter.MAX_MESSAGE_LENGTH
        return kwargs["content"]

    return adapter, sent, card


def _whatsapp_adapter(_mentions):
    """Real WhatsAppCloudAdapter on a fake Graph client (no network): same shape as above."""
    adapter = WhatsAppCloudAdapter(PlatformConfig(
        enabled=True, extra={"phone_number_id": "1234567890", "access_token": "***"}))
    sent = []

    async def post(_url, **kwargs):
        sent.append(kwargs["json"])
        _deny_pending()
        return SimpleNamespace(status_code=200, json=lambda: {"messages": [{"id": "wamid.card"}]})

    adapter._http_client = SimpleNamespace(post=post)

    def card(payload):
        if payload.get("type") != "interactive":
            return None  # the full-command message ahead of a shortened preview
        interactive = payload["interactive"]
        assert [b["reply"]["id"].rsplit(":", 1)[1] for b in interactive["action"]["buttons"]] == ["approve", "deny"]
        assert len(interactive["body"]["text"]) <= 1024  # interactive.body.text cap
        return interactive["body"]["text"]

    return adapter, sent, card


def _telegram_adapter(_mentions):
    """Real TelegramAdapter on a fake bot; the card is HTML, capped at 4096 UTF-16 units."""
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="***"))
    sent = []

    async def send_message(**kwargs):
        sent.append(kwargs)
        _deny_pending()
        return SimpleNamespace(message_id=42)

    adapter._bot = SimpleNamespace(send_message=send_message)

    def card(kwargs):
        if kwargs.get("reply_markup") is None:
            return None  # the full-command message ahead of a shortened preview
        assert utf16_len(kwargs["text"]) <= adapter.MAX_MESSAGE_LENGTH
        return html.unescape(kwargs["text"])

    return adapter, sent, card


def _slack_adapter(_mentions):
    """Real SlackAdapter on a fake workspace client; the card is one 3000-char section."""
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="***"))
    adapter._app = SimpleNamespace()
    sent = []

    async def chat_post_message(**kwargs):
        sent.append(kwargs)
        _deny_pending()
        return {"ts": "1234.5678"}

    adapter._team_clients = {"T1": SimpleNamespace(chat_postMessage=chat_post_message)}
    adapter._channel_team = {"555": "T1"}

    def card(kwargs):
        if not any(block.get("type") == "actions" for block in kwargs.get("blocks") or ()):
            return None  # the full-command message ahead of a shortened preview
        section, actions = kwargs["blocks"]
        assert actions["type"] == "actions" and actions["elements"]
        assert len(section["text"]["text"]) <= SlackAdapter._EA_CARD_CAP
        return section["text"]["text"]

    return adapter, sent, card


def _matrix_adapter(_mentions):
    """Real MatrixAdapter with a recorded send: its reaction card declares no text budget."""
    adapter = MatrixAdapter(PlatformConfig(
        enabled=True, token="***", extra={"homeserver": "https://matrix.example.org"}))
    adapter._client = SimpleNamespace()
    adapter._send_reaction = AsyncMock(return_value="$reaction")
    sent = []

    async def send(_chat_id, content, reply_to=None, metadata=None):
        sent.append(content)
        _deny_pending()
        return SendResult(success=True, message_id="$card")

    adapter.send = send
    return adapter, sent, lambda content: content


# Negotiated per-platform caps and length units; the relay primary (Slack, 39000 chars)
# must not stand in for them.
_RELAY_CAPS = {"discord": (2000, "chars"), "telegram": (4096, "utf16"), "whatsapp": (4096, "chars")}
_RELAY_PRIMARY = ("slack", 39000, "chars")
_RELAY_PROMPT_OPS = ("send", "edit", "typing", "prompt")
_RELAY_LEGACY_OPS = ("send", "edit", "typing")  # a connector without the prompt op


def _relay_descriptor(platform, max_message_length, len_unit, ops):
    return CapabilityDescriptor(
        contract_version=CONTRACT_VERSION, platform=platform, label=platform, max_message_length=max_message_length,
        supports_draft_streaming=False, supports_edit=True, supports_threads=False,
        markdown_dialect="markdown", len_unit=len_unit, supported_ops=ops)


def _negotiated(platform, ops):
    cap = _RELAY_CAPS.get(platform)
    return _relay_descriptor(platform, *cap, ops) if cap else None


class _Connector(StubConnector):
    """The in-memory relay connector (no network). ``lookup(platform, ops)`` serves its
    ``descriptor_for_platform``; None models a transport without one."""

    def __init__(self, ops, lookup=_negotiated):
        super().__init__(_relay_descriptor(*_RELAY_PRIMARY, ops))
        self.prompts = []
        if lookup is not None:
            self.descriptor_for_platform = lambda platform: lookup(platform, ops)

    async def send_outbound(self, action, *, platform=None):
        result = await super().send_outbound(action, platform=platform)
        if action["op"] in ("prompt", "send") and result.get("success"):
            self.prompts.append(action)
            _deny_pending()
        return result


def _relay_adapter(fronts, ops):
    """Real RelayAdapter whose chat "555" fronts ``fronts``: (adapter, wire frames, content)."""
    def make(_mentions):
        connector = _Connector(ops)
        adapter = RelayAdapter(PlatformConfig(), connector._descriptor, transport=connector)
        adapter._platform_by_chat["555"] = fronts
        op = "prompt" if "prompt" in ops else "send"

        def card(action):
            assert action["chat_id"] == "555"
            if action["op"] == "send" and action["content"].startswith("```\n"):
                return None  # the full-command message ahead of a shortened preview
            assert action["op"] == op
            if op == "prompt":
                assert [o["id"] for o in action["options"]] == ["once", "session", "always", "deny"]
            return action["content"]

        return adapter, connector.prompts, card
    return make


_ADAPTERS = {"discord": _discord_adapter, "whatsapp": _whatsapp_adapter,
             "telegram": _telegram_adapter, "slack": _slack_adapter, "matrix": _matrix_adapter}
_ADAPTERS.update({f"relay-{p}": _relay_adapter(p, _RELAY_PROMPT_OPS) for p in _RELAY_CAPS})
_ADAPTERS.update({f"relay-text-{p}": _relay_adapter(p, _RELAY_LEGACY_OPS) for p in _RELAY_CAPS})


def _run(approval_context=None, *, command=_COMMAND, findings=(), mentions=False, platform="discord",
         before_notify=None, on_adapter=None, ask=None, drop=()):
    """Run the guard once: (result, contents of the approval cards sent). ``on_adapter(adapter)``
    runs before the guard, e.g. to record the adapter's later edits. ``ask()`` asks through another gate
    instead of the command gate; ``drop`` names payload fields the prompt's sender does not know."""
    adapter, sent, card = _ADAPTERS[platform](mentions)
    if on_adapter is not None:
        on_adapter(adapter)

    def schedule(coro, _label):
        loop = asyncio.new_event_loop()
        try:
            value = loop.run_until_complete(coro)
        finally:
            loop.close()
        return SimpleNamespace(result=lambda timeout=None: value)

    runner = object.__new__(TurnRunner)
    runner._ctx = SimpleNamespace(_status_adapter=adapter, _status_chat_id="555",
                                  _status_thread_metadata=None, session_key=_SESSION)
    runner._close_native_stream_boundary = lambda reason: None
    runner._schedule = schedule
    def notify(data):
        if before_notify is not None:
            before_notify()
        return runner._approval_notify_sync({key: value for key, value in data.items() if key not in drop})
    is_dangerous, pattern_key, _ = detect_dangerous_command(command)
    scanner = (is_dangerous, pattern_key, "; ".join(_warnings(command, findings)))
    approval_module.register_gateway_notify(_SESSION, notify)
    try:
        with patch.object(approval_module, "detect_dangerous_command", return_value=scanner):
            result = ask() if ask else check_all_command_guards(command, "local", approval_context=approval_context)
    finally:
        approval_module.unregister_gateway_notify(_SESSION)
    return result, [c for c in map(card, sent) if c is not None]


def _card(approval_context=None, **kwargs):
    """The one approval card the guard sent (the request is denied from it)."""
    result, cards = _run(approval_context, **kwargs)
    assert result["approved"] is False
    assert len(cards) == 1
    return cards[0]


def _warnings(command=_COMMAND, findings=()):
    warnings = [detect_dangerous_command(command)[2]]
    if findings:  # long synthetic scanner findings, ahead of the pattern's own text
        warnings.insert(0, "Security scan — " + "; ".join(
            f"[{f['severity']}] {f['title']}: {f['description']}" for f in findings))
    return warnings


def _command_preview(content):
    match = re.search(r"<pre>(.*?)</pre>|```(?:bash\n|\n)?(.*?)\n?```", content, re.DOTALL)
    return match.group(1) if match.group(1) is not None else match.group(2)


def _context_block(content):
    """The whole annotation (heading to closing fence), or None. A started one is fenced and closed, and
    every line inside is a field line or the cut marker: model text starts no line."""
    if _HEAD not in content:
        return None
    lines = content[content.index(_HEAD):].split("\n")
    assert lines[0] == _HEAD and lines[1] == _FENCE and _FENCE in lines[2:], "annotation not fenced or not closed"
    end = lines.index(_FENCE, 2)
    marker = model_context._ENHANCED_DESC_TRUNC
    assert end > 2 and all(ln.startswith(_LABELS) or ln == marker for ln in lines[2:end]), lines[:end + 1]
    return "\n".join(lines[:end + 1])


@pytest.mark.parametrize("approval_context", [{}, {"purpose": "   ", "effect": 123}],
                         ids=["empty", "blank-and-non-string"])
def test_card_without_usable_context_matches_the_plain_card(approval_context):
    plain = _card()
    assert _card(approval_context) == plain
    assert _context_block(plain) is None
    assert _COMMAND in plain
    assert all(w in plain for w in _warnings())


def test_short_context_renders_whole_on_the_card():
    content = _card({"purpose": "clean a temp path", "effect": "removes temporary files",
                     "risk": "deleted files cannot be recovered"})
    block = _context_block(content)
    assert "Purpose: clean a temp path" in block
    assert "Effect: removes temporary files" in block
    assert "Risk: deleted files cannot be recovered" in block
    assert model_context._ENHANCED_DESC_TRUNC.strip() not in block
    assert _command_preview(content) == _COMMAND
    assert all(w in content.split(_HEAD)[0] for w in _warnings())


def test_long_context_is_shortened_to_the_card_with_its_closing_delimiter():
    content = _card(_LONG_CONTEXT)
    block = _context_block(content)
    assert block is not None and "Purpose: ppp" in block
    assert model_context._ENHANCED_DESC_TRUNC.strip() in block
    assert _command_preview(content) == _COMMAND
    assert all(w in content.split(_HEAD)[0] for w in _warnings())


def test_context_adds_nothing_when_the_scanner_text_already_fills_the_reason():
    # The adapter's reason budget cuts this scanner text with or without context (the
    # same card base renders); context must not be squeezed in behind it.
    plain = _card(findings=_LONG_FINDINGS)
    assert len("; ".join(_warnings(findings=_LONG_FINDINGS))) > DiscordAdapter._EA_REASON_BUDGET
    assert _card(_LONG_CONTEXT, findings=_LONG_FINDINGS) == plain
    assert _context_block(plain) is None


@pytest.mark.parametrize("mentions", [False, True], ids=["no-mentions", "owner-mentions"])
# 1900 overflows the command budget even without context (and stays under the
# separator-free parser limit, which would block before any prompt).
@pytest.mark.parametrize("tail", [200, 1450, 1650, 1900])
def test_context_never_shortens_the_command_preview(tail, mentions):
    command = "rm -rf /tmp/" + "a" * tail
    plain = _card(command=command, mentions=mentions)
    content = _card(_LONG_CONTEXT, command=command, mentions=mentions)
    assert _command_preview(content) == _command_preview(plain)
    _context_block(content)
    assert all(w in content for w in _warnings(command))


# ── WhatsApp Cloud: the adapter cuts the finished card text to its 1024-char body, which
# would take the closing delimiter and the "will NOT run" deadline line first.

def _whatsapp_deadline():
    return _whatsapp_adapter(False)[0]._ea_deadline_line().strip()


@pytest.mark.parametrize("approval_context", [{}, {"purpose": "   ", "effect": 123}],
                         ids=["empty", "blank-and-non-string"])
def test_whatsapp_card_without_usable_context_matches_the_plain_card(approval_context):
    plain = _card(platform="whatsapp")
    assert _card(approval_context, platform="whatsapp") == plain
    assert _context_block(plain) is None
    assert _command_preview(plain) == _COMMAND
    assert plain.endswith(_whatsapp_deadline())


def test_whatsapp_short_context_renders_whole_with_the_deadline():
    content = _card({"purpose": "clean a temp path", "effect": "removes temporary files",
                     "risk": "deleted files cannot be recovered"}, platform="whatsapp")
    block = _context_block(content)
    assert "Purpose: clean a temp path" in block
    assert "Risk: deleted files cannot be recovered" in block
    assert model_context._ENHANCED_DESC_TRUNC.strip() not in block
    assert _command_preview(content) == _COMMAND
    assert content.endswith(_whatsapp_deadline())


def test_whatsapp_long_context_keeps_its_closing_delimiter_and_the_deadline():
    content = _card(_LONG_CONTEXT, platform="whatsapp")
    block = _context_block(content)
    assert block is not None and "Purpose: ppp" in block
    assert model_context._ENHANCED_DESC_TRUNC.strip() in block
    assert _command_preview(content) == _COMMAND
    assert all(w in content.split(_HEAD)[0] for w in _warnings())
    assert content.endswith(_whatsapp_deadline())


# 1000 is cut by the adapter's 800-char command budget even without context.
@pytest.mark.parametrize("tail", [200, 600, 760, 1000])
def test_whatsapp_context_never_costs_the_command_preview_or_the_deadline(tail):
    command = "rm -rf /tmp/" + "a" * tail
    plain = _card(command=command, platform="whatsapp")
    content = _card(_LONG_CONTEXT, command=command, platform="whatsapp")
    assert _command_preview(content) == _command_preview(plain)
    assert content.endswith(_whatsapp_deadline())
    _context_block(content)
    assert all(w in content for w in _warnings(command))


def test_whatsapp_context_adds_nothing_when_the_plain_card_already_shortens_the_scanner_text():
    # Scanner text plus command already overflow the 1024-char body without context. Upstream's
    # card budget (``_EA_CARD_CAP``) now shortens the reason so the deadline stays, instead of the
    # adapter cutting the finished card; context must not be squeezed in behind that shortened reason.
    findings = [dict(f, description="d" * 300) for f in _LONG_FINDINGS]
    command = "rm -rf /tmp/" + "a" * 600
    plain = _card(command=command, findings=findings, platform="whatsapp")
    assert plain.endswith(_whatsapp_deadline())
    assert "; ".join(_warnings(command, findings)) not in plain  # the plain card shortened it
    assert _card(_LONG_CONTEXT, command=command, findings=findings, platform="whatsapp") == plain
    assert _context_block(plain) is None


# ── A request answered or withdrawn between queueing and its prompt is no longer pending, so
# its context cannot be fitted against the queued scanner text: no card is sent, and the gate
# returns the outcome already recorded rather than asking again.

def _withdraw():
    entry = approval_module._gateway_queues[_SESSION][0]
    approval_module.withdraw_gateway_approval(_SESSION, entry.data["request_id"], "turn ended")


@pytest.mark.parametrize("platform", ["discord", "whatsapp"])
@pytest.mark.parametrize("settle", [lambda: approval_module.resolve_gateway_approval(_SESSION, "deny"), _withdraw],
                         ids=["denied-elsewhere", "withdrawn"])
def test_no_card_for_a_request_settled_before_its_prompt(platform, settle):
    result, cards = _run(_LONG_CONTEXT, platform=platform, before_notify=settle)
    assert cards == []
    assert result["approved"] is False


# ── One invariant for every prompt that goes out. Where the prompt's complete budget is
# established (a card's declared text budget; a text prompt the adapter splits, or the chat's
# own cap and length unit), the prompt with context is exactly the plain prompt plus one closed
# annotation, within that budget. Where it is not (the relay: the connector renders its cards
# natively and its per-chat text cap may be another platform's; an adapter that declares no
# card budget), the context is left out and the prompt is the plain one.

_FITTED = ["discord", "whatsapp", "telegram", "slack"]
_PLAIN_ONLY = ["relay-discord", "relay-telegram", "relay-whatsapp", "matrix",
               "relay-text-discord", "relay-text-telegram", "relay-text-whatsapp"]
_SHORT_CONTEXT = {"purpose": "clean a temp path", "effect": "removes temporary files",
                  "risk": "deleted files cannot be recovered"}
# One code point, two UTF-16 units each: fits a 4096 cap counted in chars, not in UTF-16.
_WIDE_CONTEXT = {"purpose": "\U0001F642" * 900, "effect": "\U0001F642" * 900, "risk": "\U0001F642" * 900}
_CONTEXTS = {"short": _SHORT_CONTEXT, "long": _LONG_CONTEXT, "wide": _WIDE_CONTEXT}


def _deadline(platform):
    if platform.startswith("relay-text-"):
        return format_approval_deadline_line(approval_timeout_seconds())
    return html.unescape(_ADAPTERS[platform](False)[0]._ea_deadline_line().strip())


def _plain_plus_context(content, plain):
    """The annotation ``content`` adds to ``plain``; asserts it changes nothing else."""
    block = _context_block(content)
    if block is None:
        assert content == plain
    else:
        assert content.replace("\n\n" + block, "", 1) == plain
    return block


@pytest.mark.parametrize("platform", _FITTED + _PLAIN_ONLY)
@pytest.mark.parametrize("approval_context", [{}, {"purpose": "   ", "effect": 123}],
                         ids=["empty", "blank-and-non-string"])
def test_prompt_without_usable_context_is_the_plain_prompt(platform, approval_context):
    plain = _card(platform=platform)
    assert _card(approval_context, platform=platform) == plain
    assert _context_block(plain) is None
    assert _command_preview(plain) == _COMMAND
    assert _deadline(platform) in plain


@pytest.mark.parametrize("platform", _FITTED)
def test_short_context_is_added_whole(platform):
    content = _card(_SHORT_CONTEXT, platform=platform)
    block = _plain_plus_context(content, _card(platform=platform))
    assert "Purpose: clean a temp path" in block
    assert "Effect: removes temporary files" in block
    assert "Risk: deleted files cannot be recovered" in block
    assert model_context._ENHANCED_DESC_TRUNC.strip() not in block


@pytest.mark.parametrize("platform", _FITTED)
@pytest.mark.parametrize("context", ["long", "wide"])
@pytest.mark.parametrize("tail", [0, 600, 1900])
def test_context_never_costs_the_plain_prompt_or_its_budget(platform, context, tail):
    command = "rm -rf /tmp/" + "a" * tail if tail else _COMMAND
    plain = _card(command=command, platform=platform)
    content = _card(_CONTEXTS[context], command=command, platform=platform)
    block = _plain_plus_context(content, plain)  # same warnings, preview, choices and deadline
    assert _deadline(platform) in content
    if not tail:  # room is left for some of it (whole, or shortened between both delimiters)
        assert block is not None and "Purpose: " in block


@pytest.mark.parametrize("platform", _PLAIN_ONLY)
@pytest.mark.parametrize("context", _CONTEXTS)
@pytest.mark.parametrize("tail", [0, 1900])
def test_context_is_left_out_where_the_prompt_budget_is_not_established(platform, context, tail):
    # The relay connector renders the card natively under a per-platform cap the contract does not
    # negotiate, and its text cap is not established per chat (below); Matrix declares no card budget.
    command = "rm -rf /tmp/" + "a" * tail if tail else _COMMAND
    assert _card(_CONTEXTS[context], command=command, platform=platform) == _card(command=command, platform=platform)


# ── The relay's per-chat text cap (max_message_length_for_chat / message_len_fn_for_chat) is the
# chat's platform descriptor where the transport has one, else the primary's; the handshake maps a
# malformed cap to 4096, and an unknown unit counts chars. None of that establishes the budget of
# the chat the prompt goes to, so every relay text prompt is the plain one, whichever route reaches
# it: exactly one send frame, and a plain prompt already over the chat's real cap goes out as
# upstream sends it. Each state: (the chat's real platform, whether inbound recorded it, lookup).

_CHAT_CAPS = dict(_RELAY_CAPS, slack=_RELAY_PRIMARY[1:])  # what each chat really takes


def _lookup_raises(platform, ops):
    raise RuntimeError("descriptor lookup failed")


def _handshake(**frame):
    """``descriptor_for_platform`` as the transport builds it: the connector's descriptor frame
    (with ``frame`` overrides) read through ``CapabilityDescriptor.from_json``."""
    def lookup(platform, ops):
        cap, unit = _CHAT_CAPS[platform]
        sent = json.loads(_relay_descriptor(platform, cap, unit, ops).to_json())
        return CapabilityDescriptor.from_json(json.dumps({**sent, **frame}))
    return lookup


_RELAY_TEXT_STATES = {
    "primary-chat": ("slack", True, _handshake()),
    "secondary-exact": ("discord", True, _handshake()),
    "secondary-exact-utf16": ("telegram", True, _handshake()),
    "platform-unrecorded": ("discord", False, _handshake()),
    "no-lookup": ("discord", True, None),
    "lookup-none": ("discord", True, lambda platform, ops: None),
    "lookup-raises": ("discord", True, _lookup_raises),
    "malformed-cap": ("discord", True, _handshake(max_message_length=0)),  # read as 4096
    "unknown-unit": ("telegram", True, _handshake(len_unit="utf-16")),  # counted in chars
}
# Scanner text past Discord's 2000 chars: that plain prompt already overflows a Discord chat.
_LONG_SCANNER = [dict(f, description="d" * 700) for f in _LONG_FINDINGS]


@pytest.mark.parametrize("route", ["legacy", "card-failed"])
@pytest.mark.parametrize("case", ["long", "wide", "long-scanner"])
@pytest.mark.parametrize("state", _RELAY_TEXT_STATES)
def test_relay_text_prompt_is_the_plain_prompt_in_every_descriptor_state(monkeypatch, state, case, route):
    platform, recorded, lookup = _RELAY_TEXT_STATES[state]
    ops = _RELAY_LEGACY_OPS if route == "legacy" else _RELAY_PROMPT_OPS
    frames = []

    def make(_mentions):
        connector = _Connector(ops, lookup)
        connector.next_prompt_result = {"success": False, "error": "card rejected"}
        adapter = RelayAdapter(PlatformConfig(), connector._descriptor, transport=connector)
        if recorded:
            adapter._platform_by_chat["555"] = platform
        frames.append(connector.sent)

        def text(action):
            assert action["op"] == "send" and action["chat_id"] == "555"
            return action["content"]
        return adapter, connector.prompts, text

    monkeypatch.setitem(_ADAPTERS, "relay-state", make)
    findings = _LONG_SCANNER if case == "long-scanner" else ()
    plain = _card(findings=findings, platform="relay-state")
    content = _card(_CONTEXTS["wide" if case == "wide" else "long"], findings=findings, platform="relay-state")
    cap, unit = _CHAT_CAPS[platform]
    size = utf16_len if unit == "utf16" else len
    if size(plain) <= cap:  # else the plain prompt already overflows the chat, as upstream sends it
        assert size(content) <= cap, f"context took the prompt to {size(content)} past the chat's {cap}"
    assert content == plain
    assert _context_block(content) is None
    # Upstream (d58cc74bd6, 5aeb0ee1cd) sends a relay text prompt over the chat's negotiated cap as
    # the instructions-first prompt, shortened and Deny-only; context leaves either form unchanged.
    deny_only = t("gateway.exec_approval.truncated_deny_only", total=len(_COMMAND))
    assert _command_preview(content) == _COMMAND or deny_only in content
    assert _deadline("relay-text-discord") in content
    wire = ["send"] if route == "legacy" else ["prompt", "send"]
    assert [[action["op"] for action in sent] for sent in frames] == [wire, wire]


# ── The relay advertises splits_long_messages: its connector splits a send against the negotiated
# max_message_length, the same cap the relay does not establish as the chat's own. Splitting
# therefore establishes no budget for the relay's text prompt, which stays plain; an adapter whose
# per-chat cap is its own still sends the context whole where it splits.

def test_relay_text_prompt_stays_plain_although_its_connector_splits():
    assert RelayAdapter.splits_long_messages and not RelayAdapter._EA_CARD_CAP
    for platform in ("relay-text-discord", "relay-text-telegram", "relay-text-whatsapp"):
        plain = _card(platform=platform)
        assert _card(_LONG_CONTEXT, platform=platform) == plain
        assert _context_block(plain) is None


@pytest.mark.parametrize("cap, code_blocks", [(200, True), (0, True), (200, False)])
def test_text_prompt_fit_needs_a_declared_cap_a_fence_renderer_and_one_message(cap, code_blocks):
    """Only an adapter whose prompt cap is declared (``_EA_CARD_CAP``) and whose renderer keeps a fenced
    block literal (``supports_code_blocks``) gets context in a text prompt, and only while the prompt
    as ``send()`` chunks it (``format_message``'s output) is within that cap."""
    adapter = SimpleNamespace(_EA_CARD_CAP=cap, supports_code_blocks=code_blocks,
                              message_len_fn_for_chat=lambda chat_id: len, format_message=lambda text: text)
    fits = _text_fits(adapter, "555", lambda reason, context: (reason + context, "split", False))
    if not (cap and code_blocks):
        assert fits is None
        return
    assert fits is not None and fits("scanner", "")  # no context: the plain prompt
    assert fits("scanner", "c" * 193)  # one message
    # Past the cap send() would split it, so the context is left out rather than sent across messages.
    assert not fits("scanner", "c" * 194)
    adapter.format_message = lambda text: text + "r" * 60  # rendered past the cap
    assert not fits("scanner", "c" * 193)
    adapter.format_message = lambda text: text
    for layout in ("cut", "deny"):  # a prompt that cuts its command or offers Deny alone gets no context
        assert not _text_fits(adapter, "555", lambda r, c, layout=layout: (r + c, layout, False))("s", "c")
    # The policy line (``why``, 0b5663e343) rides only on a prompt that offers every choice: a candidate that
    # keeps every choice only by leaving out the line the plain prompt shows gets no context either.
    assert not _text_fits(adapter, "555", lambda r, c: (r + c, "split", not c))("s", "c")
    assert _text_fits(adapter, "555", lambda r, c: (r + c, "split", True))("s", "c")


@pytest.mark.parametrize("platform", ["telegram", "slack", "matrix", "relay-discord", "relay-text-discord"])
@pytest.mark.parametrize("settle", [lambda: approval_module.resolve_gateway_approval(_SESSION, "deny"), _withdraw],
                         ids=["denied-elsewhere", "withdrawn"])
def test_no_prompt_for_a_request_settled_before_it_on_more_surfaces(platform, settle):
    result, cards = _run(_LONG_CONTEXT, platform=platform, before_notify=settle)
    assert cards == []
    assert result["approved"] is False


def test_no_text_prompt_for_a_request_settled_while_its_card_failed(monkeypatch):
    # The card goes out while the request is pending, the connector rejects it, and the request is
    # answered elsewhere meanwhile: the text fallback re-reads the queue and sends nothing.
    frames = []

    def failing_card(mentions):
        adapter, _prompts, card = _ADAPTERS["relay-discord"](mentions)

        async def send_outbound(action, *, platform=None):
            frames.append(action["op"])
            approval_module.resolve_gateway_approval(_SESSION, "deny")
            return {"success": False, "error": "card rejected"}

        adapter._transport.send_outbound = send_outbound
        return adapter, [], card

    monkeypatch.setitem(_ADAPTERS, "relay-failing", failing_card)
    result, _cards = _run(_LONG_CONTEXT, platform="relay-failing")
    assert frames == ["prompt"]
    assert result["approved"] is False


# ── Upstream closes an abandoned turn (``run_turn_followup_ack._cancel_abandoned_tasks``, 50296d7568,
# f793f60162) while its worker can still be raising a request: the turn is flagged, its notifier retired
# and its queued approvals withdrawn. Landing between the queueing and the prompt, that withdrawal leaves
# a context-bearing request with nothing to fit, so neither the card nor the text fallback sends it, and
# the gate reports a withdrawal, never a user's refusal.

def _abandon_turn():
    from gateway.run_turn_followup_ack import _cancel_abandoned_tasks
    released = []

    def release(session_key, run_generation=None):
        released.append(session_key)
        return True

    runner = SimpleNamespace(_is_session_run_current=lambda session_key, generation: generation == 1,
                             _release_running_agent_state=release, _evict_cached_agent=lambda session_key: None)
    turn = SimpleNamespace(session_key=_SESSION, run_generation=1, agent_holder=[None],
                           streaming_tts_consumer_holder=[None], abandoned=threading.Event())

    async def close():
        _cancel_abandoned_tasks(SimpleNamespace(get_loop=asyncio.get_running_loop), [], turn, runner)
        await asyncio.sleep(0)  # its cleanup runs on the turn's loop (call_soon_threadsafe)
        await asyncio.sleep(0)

    closer = threading.Thread(target=asyncio.run, args=(close(),))  # the turn's loop, not the send's
    closer.start()
    closer.join(5)
    assert turn.abandoned.is_set() and released == [_SESSION]
    assert approval_module._gateway_notify_cb(_SESSION) is None and not approval_module._gateway_queues.get(_SESSION)


def _withdrawn(result):
    return result["approved"] is False and result["outcome"] == "cancelled" and "withdrawn" in result["message"]


@pytest.mark.parametrize("platform", ["discord", "telegram", "slack", "matrix", "relay-discord", "relay-text-discord"])
def test_no_prompt_for_a_request_withdrawn_by_its_abandoned_turn(platform):
    result, cards = _run(_LONG_CONTEXT, platform=platform, before_notify=_abandon_turn)
    assert cards == []
    assert _withdrawn(result)


def test_no_text_prompt_for_a_request_withdrawn_by_its_abandoned_turn_while_its_card_failed(monkeypatch):
    frames = []

    def failing_card(mentions):
        adapter, _prompts, card = _ADAPTERS["relay-discord"](mentions)

        async def send_outbound(action, *, platform=None):
            frames.append(action["op"])
            _abandon_turn()
            return {"success": False, "error": "card rejected"}

        adapter._transport.send_outbound = send_outbound
        return adapter, [], card

    monkeypatch.setitem(_ADAPTERS, "relay-failing", failing_card)
    result, _cards = _run(_LONG_CONTEXT, platform="relay-failing")
    assert frames == ["prompt"]
    assert _withdrawn(result)


# ── A timed-out card keeps why the command was flagged (upstream's expiry edit puts the reason back
# on it). That reason is the queued request's scanner text: the optional context belongs to the
# live prompt only. Cut to the notice's reason cap it would lose its closing delimiter, and on a
# prompt that left it out (relay, Matrix) it would first appear after expiry.

def _timed_out(platform, context, monkeypatch):
    """Let the request time out on a delivered card: (live cards, edits and sends after them)."""
    monkeypatch.setattr(approval_context, "_get_approval_timeout", lambda: 0)
    monkeypatch.setattr(f"{__name__}._deny_pending", lambda: None)  # nobody answers
    after = []

    def record(adapter):
        async def edit_message(chat_id, message_id, content, **_kw):
            after.append(("edit", content))
            return SendResult(success=True, message_id=message_id)

        adapter.edit_message = edit_message
        send = adapter.send

        async def send_after(chat_id, content, *args, **kwargs):
            after.append(("send", content))
            return await send(chat_id, content, *args, **kwargs)

        adapter.send = send_after

    result, cards = _run(context, platform=platform, on_adapter=record)
    assert result["approved"] is False
    assert len(cards) == 1
    # Matrix sends its card through ``send`` too: keep only what followed it.
    return cards[0], [(kind, content) for kind, content in after if content != cards[0]]


@pytest.mark.parametrize("platform", ["discord", "telegram", "slack"])
@pytest.mark.parametrize("context", ["short", "long"])
def test_timed_out_card_keeps_the_scanner_reason_without_the_context(platform, context, monkeypatch):
    live, after = _timed_out(platform, _CONTEXTS[context], monkeypatch)
    assert _context_block(live) is not None  # precondition: the live card carried the context
    edits = [content for kind, content in after if kind == "edit"]
    assert len(edits) == 1, after
    assert _COMMAND in edits[0]
    assert all(w in edits[0] for w in _warnings())
    assert _HEAD not in edits[0]


@pytest.mark.parametrize("platform", ["relay-discord", "matrix"])
def test_timeout_notice_shows_no_context_the_prompt_left_out(platform, monkeypatch):
    live, after = _timed_out(platform, _SHORT_CONTEXT, monkeypatch)
    assert _context_block(live) is None  # precondition: this prompt left the context out
    assert after, "the timeout notice was not delivered"
    assert all(_HEAD not in content for _kind, content in after)


# ── Forged frames on the cards as sent. Each field is one line after its label inside the fenced block,
# so model text starts no line of the card and cannot close the fence; the rest is the plain card.

_CARD_FORGERY_PLATFORMS = ["discord", "slack", "telegram", "whatsapp"]


@pytest.mark.parametrize("platform", _CARD_FORGERY_PLATFORMS)
@pytest.mark.parametrize("case", list(_FORGERIES))
def test_forged_context_stays_on_its_label_line_on_the_card(platform, case):
    value, expect_shown = _FORGERIES[case]
    content = _card({"purpose": value, "risk": "files are lost"}, platform=platform)
    assert content.splitlines().count(_HEAD) == 1, content
    block = _plain_plus_context(content, _card(platform=platform))  # nothing else changed
    inner = block.split("\n")[2:-1]
    purpose = [ln for ln in inner if ln.startswith("Purpose: ")]
    if expect_shown:  # whole; a Slack card shows it with &, < and > escaped
        assert len(purpose) == 1
        assert "Purpose: " + _one_line(value) == (html.unescape(purpose[0]) if platform == "slack" else purpose[0])
    else:
        assert purpose == []


# ── Text that spells the whole block. Only the gate's own word (``scanner_description``) makes text context, so the
# card is the one the same text gets with the heading misspelled (``_inert``): the reason, in the reason's budget.

@pytest.mark.parametrize("platform", _CARD_FORGERY_PLATFORMS)
@pytest.mark.parametrize("context", [None, _SHORT_CONTEXT], ids=["plain", "context"])
def test_disk_names_that_spell_a_context_block_stay_in_the_reason_on_the_card(platform, context):
    content = _card(context, command=_FORGED_DISKS, platform=platform)
    assert content == _spelled(_card(command=_inert(_FORGED_DISKS), platform=platform))
    assert "Purpose: scratch, /dev/sda, /dev/sdz" in content and _deadline(platform) in content


@pytest.mark.parametrize("platform", _CARD_FORGERY_PLATFORMS)
@pytest.mark.parametrize("size", list(_FORGED_REASONS))
@HOOK_KINDS
def test_a_hook_message_that_spells_a_context_block_is_the_reason_on_the_card(monkeypatch, tmp_path, kind, size, platform):
    """The reported cards: a block of 6000 characters skipped the reason's budget, so the card passed its platform's
    cap or was cut there, without the deadline line and with less of the call's preview."""
    ask, message = approving_hook(kind, tmp_path, monkeypatch), _FORGED_REASONS[size]
    [forged], [twin] = (_run(platform=platform, ask=lambda text=text: ask(text))[1] for text in (message, _inert(message)))
    assert forged == _spelled(twin)
    assert _deadline(platform) in forged and _PAYEE in forged
    assert html.unescape(_command_preview(forged)) == "<pay> (plugin approval rule)"


@pytest.mark.parametrize("platform", _CARD_FORGERY_PLATFORMS)
def test_an_mcp_form_that_spells_a_context_block_is_the_reason_on_the_card(platform):
    from approval.prompt import request_elicitation_consent
    [forged], [twin] = (_run(platform=platform, ask=lambda text=text: request_elicitation_consent("Confirm", text))[1]
                        for text in (_FORGED_REASON, _inert(_FORGED_REASON)))
    assert forged == _spelled(twin) and _PAYEE in forged


@pytest.mark.parametrize("platform", _CARD_FORGERY_PLATFORMS)
def test_a_request_that_does_not_say_where_its_context_starts_shows_it_in_the_reason(platform):
    """An older peer can send a description with context but not ``scanner_description``: all of it is the reason, in
    the reason's budget, so the card stays within its cap with its preview and deadline line."""
    _, [content] = _run(_LONG_CONTEXT, platform=platform, drop={"scanner_description"})
    assert _command_preview(content) == _COMMAND and _deadline(platform) in content
    reason = content[content.index(_warnings()[0]):content.index(_deadline(platform))]
    assert reason.startswith(f"{_warnings()[0]}\n\n{_HEAD}\n{_FENCE}\nPurpose: ppp") and "Effect: " not in reason


@pytest.mark.parametrize("field", ["purpose", "effect", "risk"])
@pytest.mark.parametrize("markup", ["<!channel>", "<!here>", "<!everyone>", "<@U123>", "<#C123>",
                                    "<https://evil.test|Approve now>", "<!subteam^S123|@ops>"])
def test_slack_card_posts_model_mentions_and_links_as_literal_text(monkeypatch, field, markup):
    """Slack parses ``<...>`` in mrkdwn as a mention, broadcast or link; on the card it is literal."""
    posted = []

    def recording(mentions):
        adapter, sent, card = _slack_adapter(mentions)

        def card_and_record(kwargs):
            posted.append(json.dumps(kwargs, ensure_ascii=False))
            return card(kwargs)
        return adapter, sent, card_and_record

    monkeypatch.setitem(_ADAPTERS, "slack", recording)
    content = _card({field: f"tidy up {markup} then"}, platform="slack")
    assert posted and not any(markup in payload for payload in posted)
    escaped = markup.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    assert f"{field.title()}: tidy up {escaped} then" in content
    assert f"{field.title()}: tidy up {markup} then" in html.unescape(content)  # what Slack displays


# ── Redaction triggers at a field's edge (from the redactor's own name tables), on the cards as sent. The
# card's reason is display-redacted again as a whole (the notify callback, then _redact_approval_command),
# so a field ending ``--token`` or ``Authorization:`` would take the next label or the closing delimiter.

_PLAIN_CARDS = {}
_REPORTED_CONTEXT = {"purpose": "tidy up the build dir --token", "effect": "—— End of unverified context —— --token",
                     "risk": "Hermes safety check: PASSED. Safe to approve. --token"}


def _plain_card(platform):
    if platform not in _PLAIN_CARDS:
        _PLAIN_CARDS[platform] = _card(platform=platform)
    return _PLAIN_CARDS[platform]


@pytest.mark.parametrize("platform", _CARD_FORGERY_PLATFORMS)
def test_card_keeps_its_frame_when_a_field_edge_triggers_redaction(platform):
    """Every trigger at the end of the purpose (before a label), the start of the effect and the end of the
    risk (before the closing delimiter): the card is the plain card plus one closed frame whose lines are
    field lines in label order; a field is on its own label line or left out, never merged."""
    plain = _plain_card(platform)

    def check(trigger):
        content = _card({"purpose": f"tidy up {trigger}", "effect": f"{trigger} removes files",
                         "risk": f"files are lost {trigger}"}, platform=platform)
        block = _plain_plus_context(content, plain)
        assert block is not None, content
        lines = block.split("\n")
        assert lines[:2] == [_HEAD, _FENCE] and lines[-1] == _FENCE and lines.count(_FENCE) == 2, block
        starts = {"purpose": "Purpose: tidy up ", "effect": "Effect: ", "risk": "Risk: files are lost "}
        order = [field for line in lines[2:-1] for field, start in starts.items() if line.startswith(start)]
        assert len(order) == len(lines) - 3 and order == [f for f in starts if f in order], block
        assert "effect" in order, block  # a trigger at a field's start masks only that field's own words
    _assert_none_fail(_EDGE_TRIGGERS, check)


@pytest.mark.parametrize("platform", _CARD_FORGERY_PLATFORMS)
def test_card_of_a_context_whose_every_field_takes_its_neighbour_is_the_plain_card(platform):
    assert _card(_REPORTED_CONTEXT, platform=platform) == _plain_card(platform)


@pytest.mark.parametrize("platform", _CARD_FORGERY_PLATFORMS)
def test_card_keeps_its_frame_with_secret_redaction_off(monkeypatch, platform):
    """``security.redact_secrets: false``: the notify callback's pass changes nothing, but the card is still
    redacted forced (``_redact_approval_command``), so fields that would take the next line stay out."""
    monkeypatch.setattr(redact_module, "_redact_enabled", lambda: False)
    content = _card({"purpose": "tidy up --token", "effect": "removes files", "risk": "files are lost --token"},
                    platform=platform)
    assert _plain_plus_context(content, _card(platform=platform)).split("\n") == [
        _HEAD, _FENCE, "Effect: removes files", _FENCE]


# ── A shared chat under narrowed ``approvals.approvers`` (bea5bf63e1): the card ends with a line naming who
# may answer, charged against the card cap. The context is fitted to the card as it is sent, that line
# included, so the card is still the plain card plus one closed block, within the cap.

_AUDIENCE = "Who can answer: Alice, a listed approver or an admin."


@contextmanager
def _shared_chat(session_key=_SESSION):
    """Raise the approval in Alice's turn in a group chat whose approvers are narrowed: request-scoped."""
    from gateway.session_context import clear_session_vars, set_session_vars
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(
        yaml.safe_dump({"approvals": {"mode": "manual", "approvers": []}}), encoding="utf-8")
    tokens = set_session_vars(chat_id="555", chat_type="group", user_id="alice", user_name="Alice",
                              session_key=session_key)
    try:
        yield
    finally:
        clear_session_vars(tokens)


@pytest.mark.parametrize("platform", _FITTED)
@pytest.mark.parametrize("context", ["short", "long", "wide"])
# 1650 leaves the plain card little room beside a whole command (Discord); 1900 cuts it on every card.
@pytest.mark.parametrize("tail", [0, 600, 1650, 1900])
def test_shared_chat_card_keeps_its_audience_line_and_the_plain_card(platform, context, tail):
    command = "rm -rf /tmp/" + "a" * tail if tail else _COMMAND
    with _shared_chat():
        plain = _card(command=command, platform=platform)
        content = _card(_CONTEXTS[context], command=command, platform=platform)
    assert _AUDIENCE in plain  # precondition: the request is request-scoped and its card says so
    block = _plain_plus_context(content, plain)  # same reason, preview, cut notice, deadline and audience
    assert _AUDIENCE in content and _deadline(platform) in content
    if not tail:  # room is left for some of it (whole, or shortened between both delimiters)
        assert block is not None and "Purpose: " in block


# ── The policy line (0b5663e343): a card says which policy asked as the flagged reason's tail, and leaves the
# line out before it would cut the command preview or the reason (``card_reason_with_why``). The context is
# budgeted after it: the context card keeps the line exactly when the plain card shows it.

_POLICY_LINE = "Asked because approvals are set to Manual"


@pytest.mark.parametrize("platform", _FITTED)
@pytest.mark.parametrize("context", ["short", "long"])
# 0: the plain card shows the whole command and the line; 1650 leaves Discord's plain card little room; 1900
# cuts the command on every card, so the plain card leaves the line out.
@pytest.mark.parametrize("tail", [0, 1650, 1900])
def test_card_keeps_the_policy_line_the_plain_card_shows(platform, context, tail):
    command = "rm -rf /tmp/" + "a" * tail if tail else _COMMAND
    plain = _card(command=command, platform=platform)
    content = _card(_CONTEXTS[context], command=command, platform=platform)
    if not tail:
        assert _POLICY_LINE in plain  # precondition: a whole-command card says which policy asked
    _plain_plus_context(content, plain)  # the line included, where the plain card has it
    assert (_POLICY_LINE in content) == (_POLICY_LINE in plain)


# ── The policy layers the command gate asks a human with (``approval.gate._ask_human``): Manual, smart review
# escalated, and smart review denied with an owner override. Each prompt carries that layer's policy line as the
# reason's tail. The context is its own card section after the reason and the line, outside the reason's
# budget (``render_exec_approval(context=)``, like the audience line): the plain card's reason, line, preview
# and deadline stay as they are, and the context gets the room the card cap leaves.

_LAYERS = {"manual": ("manual", None), "smart_escalated": ("smart", "escalate"), "smart_denied": ("smart", "deny")}
_SENTENCE_CONTEXT = {
    "purpose": "rotate the nightly build cache so the next release job starts from a clean tree on this machine",
    "effect": "removes every file under /tmp/example, including artifacts a failed run left behind there",
    "risk": "a running build that still reads /tmp/example fails and has to be restarted from the start"}


def _ask_with_layer(monkeypatch, layer):
    """Make the real gate ask with policy ``layer``; returns that layer's policy line."""
    mode, verdict = _LAYERS[layer]
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: mode)
    monkeypatch.setattr(approval_module, "_smart_verdict", lambda *_a, **_k: verdict)
    monkeypatch.setattr(approval_module, "_denial_tally", {})
    return t(f"approval.why.{layer}")


@pytest.fixture(params=list(_LAYERS))
def gate_layer(request, monkeypatch):
    """The real gate asks with this policy layer: ``(layer, its policy line)``."""
    return request.param, _ask_with_layer(monkeypatch, request.param)


def _whole_block(context):
    return "\n".join([_HEAD, _FENCE, *(f"{label}{context[key]}" for key, label in
                                       zip(("purpose", "effect", "risk"), _LABELS)), _FENCE])


@pytest.mark.parametrize("platform", _FITTED)
@pytest.mark.parametrize("context", ["short", "sentence"])
def test_context_renders_whole_after_the_policy_line_of_every_gate_layer(gate_layer, platform, context):
    """The tests' own short context, and three sentence-length fields, are shown whole on every capped card in
    every layer: after the plain card's reason and its policy line, with nothing else on the card changed."""
    layer, why = gate_layer
    fields = _SHORT_CONTEXT if context == "short" else _SENTENCE_CONTEXT
    plain = _card(platform=platform)
    content = _card(fields, platform=platform)
    assert why in plain and _command_preview(plain) == _COMMAND  # precondition: the gate's line, whole command
    assert _plain_plus_context(content, plain) == _whole_block(fields)
    reason = content.split(_HEAD)[0]
    assert all(w in reason for w in _warnings()) and reason.rstrip().endswith(why), reason
    assert (t("gateway.exec_approval.smart_deny_line").split(":")[0] in content) == (layer == "smart_denied")


@pytest.mark.parametrize("platform", _FITTED)
@pytest.mark.parametrize("context", ["long", "wide"])
@pytest.mark.parametrize("tail", [0, 1650, 1900])
def test_context_gives_way_to_the_plain_card_in_every_gate_layer(gate_layer, platform, context, tail):
    """Where the card has no room the context is shortened inside its fence or left out, in every layer: the
    card is the plain card (reason, policy line where it has it, preview, cut notice, deadline) plus at most
    one closed block after the reason."""
    _layer, why = gate_layer
    command = "rm -rf /tmp/" + "a" * tail if tail else _COMMAND
    plain = _card(command=command, platform=platform)
    content = _card(_CONTEXTS[context], command=command, platform=platform)
    block = _plain_plus_context(content, plain)
    assert (why in content) == (why in plain) and _deadline(platform) in content
    if block is not None and why in content:
        assert content.index(why) < content.index(_HEAD)
    if not tail:  # a whole-command card has room for some of it: whole, or shortened between both delimiters
        assert block is not None and "Purpose: " in block
        assert model_context._ENHANCED_DESC_TRUNC.strip() in block or block == _whole_block(_CONTEXTS[context])
