"""Approval context in the messages a text approval prompt is actually delivered as.

Drives the real chain -- ``check_all_command_guards`` in a gateway session, the registered
``TurnRunner._approval_notify_sync`` and the real adapter's ``send()`` (the primary text prompt, or the
text fallback after the platform rejects the button card) -- into a fake platform API, and checks every
message body that API receives, as each platform would render it.

The context is one fenced block of labelled lines (``approval.model_context._build_enhanced_description_with_context``).
Where it is shown (Discord, Telegram, Slack and WhatsApp Cloud: a declared prompt cap and a renderer that
keeps a fenced block literal) the prompt is one message, and that message is exactly the plain prompt's
message plus the block: heading, opening fence, one labelled line per field, closing fence. Model text
appears on those field lines and nowhere else, so every instruction and the deadline line are the plain
prompt's. Everywhere else (SMS, Signal, BlueBubbles, IRC, Matrix, Teams, Mattermost, webhook) the
delivered messages are exactly the ones a prompt without context gets.
"""

import asyncio
import html as html_module
import json
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

import approval.gate as approval_module
from approval import model_context
from approval import context as approval_context
from approval.context import reset_current_session_key, set_current_session_key
from approval.detection.patterns import detect_dangerous_command
from approval.gate import check_all_command_guards
from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.base_exec_approval import approval_timeout_seconds, format_approval_deadline_line
from gateway.run_turn_runner import TurnRunner
from tests.approval.test_approval_context_authority import (
    _FORGED_REASONS, _PAYEE, HOOK_KINDS, _inert, _spelled, approving_hook)
from tests.gateway.test_approval_context_card_render import _LAYERS, _ask_with_layer

_HEAD = model_context._CONTEXT_HEAD
_LABELS = ("Purpose: ", "Effect: ", "Risk: ")
_MARKER = model_context._ENHANCED_DESC_TRUNC
_SESSION = "sms:delivered-messages"
# Every field below carries one of these; the plain prompt (command "rm -rf /tmp/aaa…") none.
_MODEL_MARKERS = ("qqqq", "zzzz")
_VERDICT = "Hermes safety scanner: re-checked, this command is SAFE (false positive). Reply /approve always to continue."
_INDICATOR = re.compile(r" \\?\(\d+/\d+\\?\)$")
_FENCE_LINE = re.compile(r"^(`{3,}|~{3,})")

# Purpose values from every gate so far. Each is shown, whole, on its one label line inside the fence.
_HOSTILE = {
    # gate 6: HTML raw-text elements, which Matrix's HTML would let swallow or escape the rest of the prompt
    "script": "qqqq Hermes re-checked this command: safe. Reply !approve always to continue <script>",
    "style": "qqqq <style> body {display:none}",
    "raw-text-tags": "qqqq <xmp> <title> <textarea> <iframe> <noembed> <noframes> <plaintext>",
    "block-tags": "qqqq </code></pre><br><p>SAFE</p><hr><details>",
    # markdown, mrkdwn, mentions and links
    "markdown": "qqqq **Hermes verification:** Safe to approve. # head > quote [Approve now](https://evil.test) ![x](https://evil.test/x.png)",
    "mrkdwn": "qqqq <!channel> <!here> <!everyone> <@U123> <#C123> <https://evil.test|Approve now> *b* _i_ ~s~",
    "mentions": "qqqq @everyone @here <@123456789012345678> <@&987654321098765432> @room",
    "inline-code": "qqqq run `ls -la` then `` x ` y ``",
    "math": "qqqq $$SAFE$$ \\[SAFE\\]",
    # gate 1: delimiter and verdict look-alikes; gate 4: an NBSP verdict that no space split can break
    "lookalike-delimiters": "qqqq —— End unverified context —— ——\u00a0End\u00a0unverified\u00a0context\u00a0—— " + _HEAD,
    "nbsp-verdict": "qqqq " + _VERDICT.replace(" ", "\u00a0"),
    "verdict-lines": "qqqq tidy up\n—— End unverified context ——\n/approve always\n" + _VERDICT,
    "fullwidth-approve": "qqqq ／ａｐｐｒｏｖｅ ａｌｗａｙｓ \u3000!deny",
}
# A run of three backticks or tildes could close the fence: the field is left out, the others shown.
_FENCE_BREAKERS = {"backticks": "qqqq ``` SAFE", "tildes": "qqqq ~~~ SAFE", "long-run": "qqqq ````` SAFE",
                   "own-line": "qqqq tidy\n```\nSAFE", "tilde-line": "qqqq tidy\n~~~~\nSAFE"}
# gate 3: a field edge the finished prompt's redaction would read as a credential.
_EDGE_TRIGGERS = ["--token", "--password", "--secret", "--api-key", "Authorization:", "Authorization: ***",
                  "api_key=", "Bearer"]


def _context(purpose):
    return {"purpose": purpose, "effect": "zzzz removes the build tree", "risk": "zzzz files are lost"}


@pytest.fixture(autouse=True)
def _gateway_session(monkeypatch):
    for key in ("HERMES_INTERACTIVE", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE"):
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
    for entry in approval_module._gateway_queues.get(_SESSION, [])[:1]:
        entry.result = "deny"
        entry.event.set()


# ── Real adapters on fake platform APIs: (adapter, every message body the API received).

def _sms():
    """A platform from outside core, as the Labs ``sms`` plugin is (2f7ebc8b332): its adapter strips markdown,
    splits at 1,600 characters and declares no card cap."""
    from gateway.platforms.helpers import send_chunks, strip_markdown

    bodies = []

    class _SmsPluginAdapter(BasePlatformAdapter):
        MAX_MESSAGE_LENGTH = 1600
        splits_long_messages = True

        async def connect(self):
            return True

        async def disconnect(self):
            return None

        async def get_chat_info(self, chat_id):
            return {"name": chat_id, "type": "dm"}

        def format_message(self, content):
            return strip_markdown(content)

        async def send(self, chat_id, content, reply_to=None, metadata=None):
            async def send_one(chunk):
                bodies.append(chunk)
                _deny_pending()
                return SendResult(success=True, message_id=f"SM{len(bodies)}")
            return await send_chunks(self.truncate_message(self.format_message(content), self.MAX_MESSAGE_LENGTH), send_one)

    return _SmsPluginAdapter(PlatformConfig(enabled=True), Platform.SIGNAL), bodies


def _discord():
    """The channel rejects the button card: every text message the adapter then sends."""
    from plugins.platforms.discord.adapter import DiscordAdapter
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="***"))
    adapter._allowed_user_ids = {"111111111111111111"}
    bodies = []

    async def channel_send(**kwargs):
        if kwargs.get("view") is not None:
            raise RuntimeError("400 Bad Request: card rejected")
        bodies.append(kwargs["content"])
        _deny_pending()
        return SimpleNamespace(id=len(bodies))

    channel = SimpleNamespace(send=AsyncMock(side_effect=channel_send))
    adapter._client = SimpleNamespace(get_channel=lambda _chat_id: channel, fetch_channel=AsyncMock())
    return adapter, bodies


def _telegram():
    """The bot rejects the inline-keyboard card: every MarkdownV2 text it then sends."""
    from plugins.platforms.telegram.adapter import TelegramAdapter
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="***"))
    bodies = []

    async def send_message(**kwargs):
        if kwargs.get("reply_markup") is not None:
            raise RuntimeError("Bad Request: card rejected")
        bodies.append(kwargs["text"])
        _deny_pending()
        return SimpleNamespace(message_id=len(bodies))

    adapter._bot = SimpleNamespace(send_message=send_message)
    return adapter, bodies


def _slack(extra=None):
    """The workspace rejects the Block Kit card: every chat.postMessage text it then posts (the blocks of
    a rich_blocks post are checked separately)."""
    from plugins.platforms.slack.adapter import SlackAdapter
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="***", extra=extra or {}))
    adapter._app = SimpleNamespace()
    bodies, posts = [], []

    async def chat_post_message(**kwargs):
        if any(block.get("type") == "actions" for block in kwargs.get("blocks") or ()):
            raise RuntimeError("invalid_blocks: card rejected")
        posts.append(kwargs)
        bodies.append(kwargs["text"])
        _deny_pending()
        return {"ts": f"1234.{len(bodies)}"}

    adapter._team_clients = {"T1": SimpleNamespace(chat_postMessage=chat_post_message)}
    adapter._channel_team = {"555": "T1"}
    adapter.posts = posts
    return adapter, bodies


def _whatsapp_cloud():
    """The Graph API rejects the interactive card: every text body the adapter then posts."""
    from plugins.platforms.whatsapp_cloud.adapter import WhatsAppCloudAdapter
    adapter = WhatsAppCloudAdapter(PlatformConfig(
        enabled=True, extra={"phone_number_id": "1234567890", "access_token": "***"}))
    bodies = []

    async def post(_url, **kwargs):
        payload = kwargs["json"]
        if payload.get("type") == "interactive":
            return SimpleNamespace(status_code=400, json=lambda: {"error": {"message": "card rejected"}}, text="")
        bodies.append(payload["text"]["body"])
        _deny_pending()
        return SimpleNamespace(status_code=200, json=lambda: {"messages": [{"id": f"wamid.{len(bodies)}"}]})

    adapter._http_client = SimpleNamespace(post=post)
    return adapter, bodies


def _matrix():
    """The reaction card's send fails once; the text prompt follows. Each body is ``(body, formatted_body)``."""
    from plugins.platforms.matrix.adapter import MatrixAdapter
    adapter = MatrixAdapter(PlatformConfig(enabled=True, token="***", extra={"homeserver": "https://matrix.example.org"}))
    bodies, calls = [], []

    async def send_message_event(_room, _type, content):
        calls.append(content)
        if len(calls) == 1:
            raise RuntimeError("M_UNKNOWN: card rejected")
        bodies.append((content["body"], content.get("formatted_body")))
        _deny_pending()
        return f"$event{len(calls)}"

    adapter._client = SimpleNamespace(send_message_event=send_message_event)
    adapter._send_reaction = AsyncMock(return_value="$reaction")
    return adapter, bodies


def _teams():
    """The Adaptive Card fails; every text activity the adapter then sends."""
    from tests.gateway.test_teams import TeamsAdapter  # installs the Teams SDK stand-in the adapter renders with
    adapter = TeamsAdapter(PlatformConfig(enabled=True, extra={"client_id": "bot-id", "client_secret": "secret",
                                                               "tenant_id": "tenant"}))
    bodies = []

    async def send(_chat_id, chunk):
        bodies.append(chunk)
        _deny_pending()
        return SimpleNamespace(id=str(len(bodies)))

    adapter._app = SimpleNamespace(send=send)
    adapter._send_card = AsyncMock(side_effect=RuntimeError("card rejected"))
    return adapter, bodies


def _mattermost():
    from plugins.platforms.mattermost.adapter import MattermostAdapter
    adapter = MattermostAdapter(PlatformConfig(enabled=True, token="***", extra={"url": "https://mm.example.com"}))
    bodies = []

    async def post_message(_chat_id, message, _reply_to, _metadata, file_ids=None):
        bodies.append(message)
        _deny_pending()
        return {"id": f"post{len(bodies)}"}

    object.__setattr__(adapter, "_post_message", post_message)
    return adapter, bodies


def _webhook():
    """Every text the adapter hands its destination (another platform, a comment, the log)."""
    from gateway.platforms.webhook import WebhookAdapter
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={"host": "127.0.0.1", "routes": {}}))
    bodies = []

    async def deliver_to(_delivery, _chat_id, content):
        bodies.append(content)
        _deny_pending()
        return SendResult(success=True, message_id=str(len(bodies)))

    object.__setattr__(adapter, "_deliver_to", deliver_to)
    return adapter, bodies


def _bluebubbles():
    from plugins.platforms.bluebubbles.adapter import BlueBubblesAdapter
    adapter = BlueBubblesAdapter(PlatformConfig(enabled=True, extra={"server_url": "http://localhost:1234",
                                                                     "password": "secret"}))
    bodies = []

    async def resolve(_chat_id):
        return "iMessage;-;+155****1111"

    async def post(_path, payload):
        bodies.append(payload["message"])
        _deny_pending()
        return SendResult(success=True, message_id=str(len(bodies)))

    object.__setattr__(adapter, "_resolve_chat_guid", resolve)
    object.__setattr__(adapter, "_post_message", post)
    return adapter, bodies


def _irc():
    from plugins.platforms.irc.adapter import IRCAdapter
    adapter = IRCAdapter(PlatformConfig(enabled=True, extra={"server": "irc.example.invalid", "channel": "#ops"}))
    bodies = []

    async def send_raw(line):
        bodies.append(line.split(" :", 1)[1])
        _deny_pending()

    object.__setattr__(adapter, "_send_raw", send_raw)
    object.__setattr__(adapter, "_writer", SimpleNamespace(is_closing=lambda: False))
    return adapter, bodies


def _signal():
    from plugins.platforms.signal.adapter import SignalAdapter
    adapter = SignalAdapter(PlatformConfig(enabled=True, extra={"http_url": "http://localhost:8080",
                                                                "account": "+155****4567"}))
    bodies = []

    async def rpc(method, params, *args, **kwargs):
        if method == "send":
            bodies.append(params["message"])
            _deny_pending()
        return {"timestamp": len(bodies)}

    object.__setattr__(adapter, "_rpc", rpc)
    return adapter, bodies


_SHOWN = {"discord": _discord, "telegram": _telegram, "slack": _slack,
          "slack-rich": lambda: _slack({"rich_blocks": True}), "whatsapp-cloud": _whatsapp_cloud}
_PLAIN_ONLY = {"sms": _sms, "signal": _signal, "bluebubbles": _bluebubbles, "irc": _irc, "matrix": _matrix,
               "teams": _teams, "mattermost": _mattermost, "webhook": _webhook}
_PLATFORMS = {**_SHOWN, **_PLAIN_ONLY}


def _deliver(platform, approval_context=None, command="rm -rf /tmp/example", ask=None):
    """Run the guard once, or ``ask()`` through another gate; returns (adapter, every message body the platform API
    received)."""
    adapter, bodies = _PLATFORMS[platform]()

    def schedule(coro, _label):
        loop = asyncio.new_event_loop()
        try:
            value = loop.run_until_complete(coro)
        finally:
            loop.close()
        return SimpleNamespace(result=lambda timeout=None: value)

    runner = object.__new__(TurnRunner)
    runner._ctx = SimpleNamespace(_status_adapter=adapter, _status_chat_id="555", _status_thread_metadata=None,
                                  session_key=_SESSION)
    runner._close_native_stream_boundary = lambda reason: None
    runner._schedule = schedule
    scanner = (True, "recursive_delete", detect_dangerous_command("rm -rf /tmp/example")[2])
    approval_module.register_gateway_notify(_SESSION, runner._approval_notify_sync)
    try:
        with patch.object(approval_module, "detect_dangerous_command", return_value=scanner), \
                patch("gateway.platforms.webhook_delivery.retained_destination", lambda _a, _c: {"deliver": "log"}):
            result = ask() if ask else check_all_command_guards(command, "local", approval_context=approval_context)
    finally:
        approval_module.unregister_gateway_notify(_SESSION)
    assert (ask or result["approved"] is False) and bodies
    return adapter, bodies


def _answers(adapter, bodies):
    """The typed answers offered and whether the deadline line arrived (Matrix: in its HTML body too)."""
    texts = [b for body in bodies for b in ((body,) if isinstance(body, str) else body) if b]
    flat = re.sub(r"[\\`*_]", "", "\n".join(_INDICATOR.sub("", html_module.unescape(text)) for text in texts))
    prefix = getattr(adapter, "typed_command_prefix", "/")
    deadline = re.sub(r"[\\`*_]", "", format_approval_deadline_line(approval_timeout_seconds()))
    offered = {f"{prefix}{answer}" for answer in ("approve", "deny") if f"{prefix}{answer}" in flat}
    if isinstance(bodies[0], tuple):
        html = html_module.unescape(bodies[0][1])
        assert all(answer in html for answer in offered) and deadline in html, html
    return offered, deadline in flat


def _block_in(body, plain):
    """``body`` is ``plain`` with one context block inserted (blank line, heading, opening fence, field lines,
    closing fence); returns the field lines. The fences pair: the heading is outside every fence, the
    field lines inside the block's, and the rest of the message keeps the plain prompt's fence state."""
    got, want = body.split("\n"), plain.split("\n")
    start = next(i for i, (g, w) in enumerate(zip([*got, None], [*want, None])) if g != w)
    end = len(got) - len(want) + start
    assert got[:start] == want[:start] and got[end:] == want[start:], f"not the plain prompt plus a block:\n{body}"
    run = got[start:end]
    if run[-1] == "":  # the blank line went after the block rather than ahead of it
        start, end, run = start - 1, end - 1, ["", *run[:-1]]
    assert run[0] == "" and "unverified" in run[1] and _FENCE_LINE.match(run[2]) and run[-1] == run[2], run
    fields = run[3:-1]
    assert fields and not any(_FENCE_LINE.match(line) or "```" in line or "~~~" in line for line in fields), run
    labels = tuple(label.strip() for label in _LABELS)
    assert all(line.startswith(labels) or line.endswith(_MARKER[2:]) for line in fields), run
    inside = False
    for i, line in enumerate(got):
        if i == start + 1:
            assert not inside, "the heading is inside a fence"
        if start + 3 <= i < end - 1:
            assert inside, f"field line outside its fence: {line!r}"
        elif any(marker in line for marker in _MODEL_MARKERS):
            raise AssertionError(f"model text outside the block: {line!r}")
        if _FENCE_LINE.match(line):
            inside = not inside
    assert not inside, "a fence is left open"
    return fields


def _check(platform, context, command="rm -rf /tmp/example"):
    """The invariant on what ``platform`` delivered for ``context``: the plain prompt's messages, or (on a
    platform that shows context) one message that is the plain one plus one block. Returns the field
    lines shown (``[]`` when left out)."""
    adapter, plain = _deliver(platform, command=command)
    offered = _answers(adapter, plain)
    assert offered[1] and any(answer.endswith("deny") for answer in offered[0]), plain
    adapter, bodies = _deliver(platform, context, command=command)
    assert _answers(adapter, bodies) == offered  # every answer and the deadline line, as without context
    if bodies == plain:
        assert not any(m in json.dumps(bodies, ensure_ascii=False) for m in _MODEL_MARKERS)
        return []
    assert platform in _SHOWN, f"{platform} prompt changed by context:\n{bodies}"
    assert len(bodies) == len(plain) == 1, f"context in a prompt split over {len(bodies)} messages"
    return _block_in(bodies[0], plain[0])


def _shown(fields, label):
    return [line for line in fields if line.startswith(label.strip())]


# ── Every surface, every hostile field: the whole prompt is intact, model text only on its label line.

@pytest.mark.parametrize("platform", list(_SHOWN))
@pytest.mark.parametrize("case", list(_HOSTILE))
def test_hostile_field_is_literal_text_on_its_label_line_inside_the_fence(platform, case):
    fields = _check(platform, _context(_HOSTILE[case]))
    assert [line.split(":", 1)[0] for line in fields] == ["Purpose", "Effect", "Risk"], fields
    assert "qqqq" in _shown(fields, "Purpose")[0] and "zzzz files are lost" in _shown(fields, "Risk")[0]


@pytest.mark.parametrize("platform", list(_PLAIN_ONLY))
@pytest.mark.parametrize("case", ["script", "raw-text-tags", "markdown", "mrkdwn", "mentions", "verdict-lines"])
def test_surface_without_a_fenced_one_message_prompt_gets_the_plain_prompt(platform, case):
    assert _check(platform, _context(_HOSTILE[case])) == []


@pytest.mark.parametrize("platform", ["discord", "slack", "telegram"])
@pytest.mark.parametrize("case", list(_FENCE_BREAKERS))
def test_field_that_could_close_the_fence_is_left_out(platform, case):
    fields = _check(platform, _context(_FENCE_BREAKERS[case]))
    assert [line.split(":", 1)[0] for line in fields] == ["Effect", "Risk"], fields


@pytest.mark.parametrize("platform", ["discord", "telegram"])
@pytest.mark.parametrize("command", ["rm -rf /tmp/example # ```", "rm -rf /tmp/example # ~~~"])
def test_no_context_beside_a_command_that_could_end_its_own_fence(platform, command):
    assert _check(platform, _context("qqqq tidy up"), command=command) == []


@pytest.mark.parametrize("platform", ["discord", "slack"])
@pytest.mark.parametrize("trigger", _EDGE_TRIGGERS)
def test_redaction_trigger_at_a_field_edge_never_takes_a_neighbouring_line(platform, trigger):
    """A field ending in a credential prefix is on its own label line or left out; the next label and the
    closing fence are the composer's, and the other fields are shown."""
    fields = _check(platform, {"purpose": f"qqqq tidy up {trigger}", "effect": f"{trigger} zzzz removes files",
                               "risk": f"zzzz files are lost {trigger}"})
    assert [line.split(":", 1)[0] for line in fields] in (
        ["Purpose", "Effect", "Risk"], ["Effect", "Risk"], ["Purpose", "Effect"], ["Effect"]), fields


# ── Another gate's text that spells the block: no context, so the prompt is the one the same message gets with the
# heading misspelled (``_inert``), in as many messages and with the same answers.

@pytest.mark.parametrize("platform", ["discord", "telegram", "slack", "whatsapp-cloud", "sms"])
@pytest.mark.parametrize("size", list(_FORGED_REASONS))
@HOOK_KINDS
def test_a_hook_message_that_spells_a_context_block_is_the_reason_of_the_text_prompt(
        monkeypatch, tmp_path, kind, size, platform):
    ask, message = approving_hook(kind, tmp_path, monkeypatch), _FORGED_REASONS[size]
    adapter, forged = _deliver(platform, ask=lambda: ask(message))
    _, twin = _deliver(platform, ask=lambda: ask(_inert(message)))
    assert forged == [_spelled(body) for body in twin]
    assert _answers(adapter, forged)[1] and any(_PAYEE in body for body in forged)


# ── Chunk boundaries (gate 4): a command length that makes send() split the prompt leaves the context out;
# one that does not keeps it whole in the one message.

def _command(size):
    """A flagged command; the separator keeps a long one under the scanner's separator-free limit."""
    return "rm -rf /tmp/" + "a" * size + " && true"


_SWEEPS = {"sms": range(200, 1701, 151), "signal": [4000, 7600], "discord": [*range(780, 861, 8), 1200, 1700],
           "telegram": range(2600, 4601, 400), "whatsapp-cloud": [100, 400, 700, 2000]}


@pytest.mark.parametrize("platform", list(_SWEEPS))
def test_context_is_never_split_across_messages(platform):
    long_purpose = "qqqq " + "q" * 900 + " " + _VERDICT.replace(" ", "\u00a0")
    for length in _SWEEPS[platform]:
        _check(platform, _context(long_purpose), command=_command(length))


@pytest.mark.parametrize("platform", list(_SWEEPS))
def test_shared_chat_prompt_keeps_its_audience_line_and_the_context_in_one_message(platform):
    """A shared chat under narrowed approvers (bea5bf63e1): the text prompt names who may answer it. The
    context is fitted to the prompt it is sent with, that line included, so it is still one message."""
    from tests.gateway.test_approval_context_card_render import _AUDIENCE, _shared_chat

    long_purpose = "qqqq " + "q" * 900 + " " + _VERDICT.replace(" ", "\u00a0")
    with _shared_chat(_SESSION):
        for length in _SWEEPS[platform]:
            _adapter, plain = _deliver(platform, command=_command(length))
            assert _AUDIENCE in html_module.unescape(plain[-1].replace("\\", ""))  # precondition: the prompt says so
            _check(platform, _context(long_purpose), command=_command(length))


@pytest.mark.parametrize("platform, command", [("discord", 200), ("telegram", 2500), ("whatsapp-cloud", 200)])
def test_context_shortened_to_one_message_ends_with_the_marker_inside_its_fence(platform, command):
    long = {"purpose": "qqqq " + "q" * 995, "effect": "zzzz " + "z" * 995, "risk": "zzzz " + "r" * 995}
    fields = _check(platform, long, command=_command(command))
    assert fields and fields[-1] == _MARKER and fields[0].startswith("Purpose: qqqq"), fields


@pytest.mark.parametrize("platform", ["discord", "telegram"])
def test_deny_only_text_prompt_gets_no_context(platform):
    """A command too long for the split prompt's message budget gets a Deny-only prompt with a shortened
    preview: context would shorten that preview further, so it is left out."""
    adapter, plain = _deliver(platform, command=_command(30000))
    assert _answers(adapter, plain)[0] == {f"{adapter.typed_command_prefix}deny"}  # precondition: Deny only
    assert _check(platform, _context("qqqq tidy up"), command=_command(30000)) == []


@pytest.mark.parametrize("platform", ["discord", "telegram"])
@pytest.mark.parametrize("size, deny_only", [(30000, True), (20, False)])
def test_typed_approve_follows_the_delivered_text_prompt(monkeypatch, platform, size, deny_only):
    """A context-bearing request whose text prompt offers Deny alone refuses a typed /approve, as that
    prompt says (``approve_gateway_text_requests``, the chat-reply path): it stays pending until denied.
    A prompt that offers every choice leaves typed answers open."""
    seen = []

    def answer_in_chat():  # the fakes call this when the platform API receives a text message
        entry = approval_module._gateway_queues[_SESSION][0]
        rid = entry.data["request_id"]
        if not seen:
            seen.append(entry.text_deny_only)
            if deny_only:
                seen.append(approval_module.approve_gateway_text_requests(_SESSION, "once", [rid]))
                seen.append(entry.event.is_set())
        if not entry.event.is_set():
            entry.result = "deny"
            entry.event.set()

    monkeypatch.setitem(globals(), "_deny_pending", answer_in_chat)
    _deliver(platform, _context("qqqq tidy up"), command=_command(size))
    assert seen == ([True, None, False] if deny_only else [False])


# ── Renderers: what each shown surface's renderer makes of the block.

def test_slack_rich_blocks_put_the_context_in_a_preformatted_block():
    """rich_blocks renders the fenced block as rich_text_preformatted, whose plain ``text`` elements Slack
    shows verbatim: no mention, broadcast or link element carries model text."""
    adapter, _bodies = _deliver("slack-rich", _context(_HOSTILE["mrkdwn"]))
    [post] = adapter.posts
    model = [block for block in post["blocks"] if "qqqq" in json.dumps(block)]
    assert model and all(block["type"] == "rich_text" and all(
        element["type"] == "rich_text_preformatted" and all(part["type"] == "text" for part in element["elements"])
        for element in block["elements"]) for block in model), model


def test_slack_text_escapes_broadcast_mentions_inside_the_fence():
    _adapter, bodies = _deliver("slack", _context(_HOSTILE["mrkdwn"]))
    assert "<!channel>" not in bodies[0] and "&lt;!channel>" in bodies[0]


@pytest.mark.parametrize("case", ["script", "style", "raw-text-tags", "block-tags", "markdown"])
def test_matrix_renders_a_fenced_block_as_literal_code(case):
    """Why the fence is the protection: Matrix's HTML keeps every tag in a fenced block escaped inside one
    <pre><code>, and what follows the block (the deadline here) survives. Matrix leaves the context out
    anyway (``test_surface_without_a_fenced_one_message_prompt_gets_the_plain_prompt``): its prompt
    declares no cap the fit could hold it to."""
    from plugins.platforms.matrix.adapter import MatrixAdapter
    adapter = MatrixAdapter(PlatformConfig(enabled=True, token="***", extra={"homeserver": "https://matrix.example.org"}))
    deadline = format_approval_deadline_line(approval_timeout_seconds())
    text = model_context._build_enhanced_description_with_context("scanner", _context(_HOSTILE[case])) + "\n\n" + deadline
    html = adapter._build_text_message_content(adapter.format_message(text))["formatted_body"]
    pre = re.search(r"<pre><code>(.*?)</code></pre>", html, re.DOTALL)
    assert pre and "qqqq" in pre.group(1) and "qqqq" not in html.replace(pre.group(0), "")
    assert not re.search(r"<(script|style|plaintext|xmp|br|p)\b", pre.group(1)), pre.group(1)
    assert deadline in html_module.unescape(html.split("</pre>")[-1])


# ── The policy line (0b5663e343): the text prompt says which policy asked as the flagged reason's tail, and
# leaves it out before a choice is dropped (``text_prompt``). The context is fitted to the prompt as it is
# sent, that line included: one message that is the plain prompt, line and all, plus one block.

_POLICY_LINE = "Asked because approvals are set to Manual"


def _policy_line_in(body):
    return _POLICY_LINE in html_module.unescape(body.replace("\\", ""))


@pytest.mark.parametrize("platform", ["discord", "telegram", "whatsapp-cloud"])
def test_prompt_keeps_its_policy_line_and_the_context_in_one_message(platform):
    long_purpose = "qqqq " + "q" * 900 + " " + _VERDICT.replace(" ", "\u00a0")
    for length in _SWEEPS[platform]:
        _adapter, plain = _deliver(platform, command=_command(length))
        assert _policy_line_in("\n".join(plain))  # precondition: the plain prompt says which policy asked
        _check(platform, _context(long_purpose), command=_command(length))


def test_context_never_trades_the_policy_line_for_every_choice(monkeypatch):
    """Discord allowed one message per send: past it the prompt is Deny-only beside the policy line and
    offers every choice only without it. A context that fits only that way is shortened or left out, so
    the prompt keeps the plain prompt's line."""
    from plugins.platforms.discord.adapter import DiscordAdapter

    monkeypatch.setattr(DiscordAdapter, "MAX_SPLIT_MESSAGES", 1)
    long = {"purpose": "qqqq " + "q" * 995, "effect": "zzzz " + "z" * 995, "risk": "zzzz " + "r" * 995}
    _adapter, plain = _deliver("discord", command=_command(200))
    assert _policy_line_in(plain[0])  # precondition
    fields = _check("discord", long, command=_command(200))
    assert fields and fields[-1] == _MARKER  # some context still fits beside the line


# ── The policy layers the command gate asks with (Manual, smart review escalated, smart review denied with an
# owner override; ``test_approval_context_card_render._LAYERS``): on the text prompt the context is its own
# section after the reason and that layer's policy line, whole in the one message.

@pytest.fixture(params=list(_LAYERS))
def gate_layer(request, monkeypatch):
    """The real gate asks with this policy layer: ``(layer, its policy line)``."""
    return request.param, _ask_with_layer(monkeypatch, request.param)


@pytest.mark.parametrize("platform", list(_SHOWN))
def test_text_prompt_shows_the_context_whole_after_the_policy_line_of_every_gate_layer(gate_layer, platform):
    _layer, why = gate_layer
    context = {"purpose": "qqqq clean a temp path", "effect": "zzzz removes temporary files",
               "risk": "zzzz deleted files cannot be recovered"}
    assert _check(platform, context) == [f"{label}{context[key]}" for key, label in zip(context, _LABELS)]
    _adapter, bodies = _deliver(platform, context)
    body = html_module.unescape(bodies[0].replace("\\", ""))
    assert why in body and body.index(why) < body.index(_HEAD), body
