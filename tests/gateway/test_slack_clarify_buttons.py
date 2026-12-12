"""Tests for Slack Block Kit interactive clarify buttons.

Mirrors test_slack_approval_buttons.py (harness) and
test_telegram_clarify_buttons.py (semantics) for the ``send_clarify`` override
and the indexed ``hermes_clarify_choice_<idx>`` /
``hermes_clarify_other`` action dispatch.
"""

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

# ---------------------------------------------------------------------------
# Ensure the repo root is importable
# ---------------------------------------------------------------------------
_repo = str(Path(__file__).resolve().parents[2])
if _repo not in sys.path:
    sys.path.insert(0, _repo)


# ---------------------------------------------------------------------------
# Minimal Slack SDK mock so SlackAdapter can be imported (mirrors
# test_slack_approval_buttons.py)
# ---------------------------------------------------------------------------
def _ensure_slack_mock():
    if "slack_bolt" in sys.modules:
        return
    slack_bolt = MagicMock()
    slack_bolt.async_app.AsyncApp = MagicMock
    sys.modules["slack_bolt"] = slack_bolt
    sys.modules["slack_bolt.async_app"] = slack_bolt.async_app
    handler_mod = MagicMock()
    handler_mod.AsyncSocketModeHandler = MagicMock
    sys.modules["slack_bolt.adapter"] = MagicMock()
    sys.modules["slack_bolt.adapter.socket_mode"] = MagicMock()
    sys.modules["slack_bolt.adapter.socket_mode.async_handler"] = handler_mod
    sdk_mod = MagicMock()
    sdk_mod.web = MagicMock()
    sdk_mod.web.async_client = MagicMock()
    sdk_mod.web.async_client.AsyncWebClient = MagicMock
    sys.modules["slack_sdk"] = sdk_mod
    sys.modules["slack_sdk.web"] = sdk_mod.web
    sys.modules["slack_sdk.web.async_client"] = sdk_mod.web.async_client


_ensure_slack_mock()

from plugins.platforms.slack.adapter import SlackAdapter
from gateway.config import PlatformConfig


def _make_adapter():
    config = PlatformConfig(enabled=True, token="xoxb-test-token")
    adapter = SlackAdapter(config)
    adapter._app = MagicMock()
    adapter._bot_user_id = "U_BOT"
    adapter._team_clients = {"T1": AsyncMock()}
    adapter._team_bot_user_ids = {"T1": "U_BOT"}
    adapter._channel_team = {"C1": "T1"}
    return adapter


class _AuthRunner:
    def __init__(self, auth_fn=None):
        self._auth_fn = auth_fn or (lambda _source: True)

    async def handle(self, event):
        return None

    def _is_user_authorized(self, source):
        return self._auth_fn(source)


def _attach_auth_runner(adapter, auth_fn=None):
    adapter.set_message_handler(_AuthRunner(auth_fn=auth_fn).handle)


def _clear_clarify_state():
    from approval import clarify_gateway as cm
    with cm._lock:
        cm._entries.clear()
        cm._session_index.clear()


# ===========================================================================
# send_clarify — Block Kit render (a)
# ===========================================================================

class TestSlackSendClarify:
    def setup_method(self):
        _clear_clarify_state()

    @pytest.mark.asyncio
    async def test_multi_choice_renders_buttons_and_other(self):
        adapter = _make_adapter()
        mock_client = adapter._team_clients["T1"]
        mock_client.chat_postMessage = AsyncMock(return_value={"ts": "1234.5678"})

        result = await adapter.send_clarify(
            chat_id="C1",
            question="Which environment?",
            choices=["staging", "production"],
            clarify_id="cid1",
            session_key="sk1",
        )

        assert result.success is True
        assert result.message_id == "1234.5678"
        # ts recorded for the double-click guard
        assert adapter._clarify_resolved.get("1234.5678") is False

        kwargs = mock_client.chat_postMessage.call_args[1]
        blocks = kwargs["blocks"]
        assert blocks[0]["type"] == "section"
        assert "Which environment?" in blocks[0]["text"]["text"]
        assert blocks[1]["type"] == "actions"
        elements = blocks[1]["elements"]
        # 2 choices + Other
        assert len(elements) == 3
        assert elements[0]["action_id"] == "hermes_clarify_choice_0"
        assert elements[0]["value"] == "cid1|0"
        assert elements[1]["action_id"] == "hermes_clarify_choice_1"
        assert elements[1]["value"] == "cid1|1"
        assert elements[0]["text"]["text"] == "staging"
        # Final button is the free-text "Other"
        assert elements[2]["action_id"] == "hermes_clarify_other"
        assert elements[2]["value"] == "cid1|other"
        for block in blocks:
            if block["type"] == "actions":
                action_ids = [element["action_id"] for element in block["elements"]]
                assert len(action_ids) == len(set(action_ids))


    @pytest.mark.asyncio
    async def test_long_choices_render_in_full_with_positional_buttons(self):
        """#78115: a 51-char option is clipped by the Slack client (below the 75-char API
        cap) with no tooltip; the full text must be in the body, the button just its number."""
        adapter = _make_adapter()
        mock_client = adapter._team_clients["T1"]
        mock_client.chat_postMessage = AsyncMock(return_value={"ts": "1.2"})
        long_choice = "Build a REST API with auth, rate limits & <pagination>"
        wide_cjk = "가" * 25  # 25 codepoints, 50 display columns

        await adapter.send_clarify(
            chat_id="C1", question="Scope?", choices=[long_choice, "MVP only"],
            clarify_id="cid3", session_key="sk3")
        blocks = mock_client.chat_postMessage.call_args[1]["blocks"]
        body = blocks[0]["text"]["text"]
        assert "1. Build a REST API with auth, rate limits &amp; &lt;pagination&gt;" in body
        assert "2. MVP only" in body
        labels = [e["text"]["text"] for e in blocks[1]["elements"]]
        assert labels == ["1", "2", "✏️ Other…"]
        assert blocks[1]["elements"][0]["value"] == "cid3|0"

        await adapter.send_clarify(
            chat_id="C1", question="Q", choices=[wide_cjk, "b"], clarify_id="cid4", session_key="sk4")
        blocks = mock_client.chat_postMessage.call_args[1]["blocks"]
        assert wide_cjk in blocks[0]["text"]["text"]
        assert blocks[1]["elements"][0]["text"]["text"] == "1"

        # Over the 3000-char section cap every option keeps its numbered line (shortened),
        # so no positional button points at a line that was cut off; escaping counts.
        huge = ["<&> " * 300 + f"tail {i}" for i in range(4)]
        await adapter.send_clarify(
            chat_id="C1", question="Pick", choices=huge, clarify_id="cid5", session_key="sk5")
        body = mock_client.chat_postMessage.call_args[1]["blocks"][0]["text"]["text"]
        assert len(body) <= 3000 and "…" in body
        assert all(f"\n{n}. " in body and f"tail {n - 1}" in body for n in (1, 2, 3, 4))

        # A question that alone nearly fills the section is cut, not the list after it.
        await adapter.send_clarify(
            chat_id="C1", question="q" * 2990, choices=[f"{n}" * 60 for n in range(1, 5)],
            clarify_id="cid6", session_key="sk6")
        body = mock_client.chat_postMessage.call_args[1]["blocks"][0]["text"]["text"]
        assert len(body) <= 3000 and body.endswith(f"\n4. {'4' * 60}")
        assert all(f"\n{n}. {str(n) * 60}" in body for n in (1, 2, 3, 4))

    @pytest.mark.asyncio
    async def test_short_choices_no_numbered_list(self):
        """When every option fits its button, the body stays the question alone (#78115)."""
        adapter = _make_adapter()
        mock_client = adapter._team_clients["T1"]
        mock_client.chat_postMessage = AsyncMock(return_value={"ts": "88.88"})

        await adapter.send_clarify(
            chat_id="C1", question="Pick one", choices=["short", "also short"],
            clarify_id="cid_short", session_key="sk_short")

        blocks = mock_client.chat_postMessage.call_args[1]["blocks"]
        assert blocks[0]["text"]["text"] == "❓ Pick one"
        assert [e["text"]["text"] for e in blocks[1]["elements"]][:2] == ["short", "also short"]

    @pytest.mark.asyncio
    async def test_mrkdwn_escapes_question(self):
        adapter = _make_adapter()
        mock_client = adapter._team_clients["T1"]
        mock_client.chat_postMessage = AsyncMock(return_value={"ts": "1.1"})

        await adapter.send_clarify(
            chat_id="C1",
            question="Use <A> & <B>?",
            choices=["yes"],
            clarify_id="cid2",
            session_key="sk2",
        )
        section_text = mock_client.chat_postMessage.call_args[1]["blocks"][0]["text"]["text"]
        assert "<A>" not in section_text
        assert "&lt;A&gt;" in section_text
        assert "&amp;" in section_text

    @pytest.mark.asyncio
    async def test_question_keeps_mentions_and_links_and_converts_bold(self):
        """A question carrying Slack entities and markdown renders like a normal reply: mentions
        and links stay live, **bold** becomes mrkdwn *bold*, and @channel still can't ping."""
        adapter = _make_adapter()
        mock_client = adapter._team_clients["T1"]
        mock_client.chat_postMessage = AsyncMock(return_value={"ts": "1.1"})

        await adapter.send_clarify(
            chat_id="C1",
            question="<@U1> <@U2> **Create** #x for <mailto:a@b.c|a@b.c>? <!channel>",
            choices=["yes"],
            clarify_id="cid3",
            session_key="sk3",
        )
        section_text = mock_client.chat_postMessage.call_args[1]["blocks"][0]["text"]["text"]
        assert "<@U1> <@U2> *Create* #x" in section_text
        assert "&lt;@U1&gt;" not in section_text
        assert "<mailto:a@b.c|a@b.c>" in section_text
        assert "**" not in section_text
        assert "<!channel>" not in section_text

    @pytest.mark.asyncio
    async def test_retire_clarify_card_drops_buttons_and_makes_a_late_click_a_noop(self):
        """Gateway-driven retirement (timeout / prose / reset) rewrites the card and wins the race
        against a later button click on the same message."""
        from approval import clarify_gateway as cm

        adapter = _make_adapter()
        _attach_auth_runner(adapter)
        mock_client = adapter._team_clients["T1"]
        mock_client.chat_postMessage = AsyncMock(return_value={"ts": "1.2"})
        mock_client.chat_update = AsyncMock()
        cm.register("cid-retire", "sk-retire", "Which environment?", ["staging", "production"])
        await adapter.send_clarify(
            chat_id="C1", question="Which environment?", choices=["staging", "production"],
            clarify_id="cid-retire", session_key="sk-retire")

        await adapter.retire_clarify_card("cid-retire", "⏳ expired")

        kwargs = mock_client.chat_update.call_args.kwargs
        assert (kwargs["channel"], kwargs["ts"], kwargs["text"]) == ("C1", "1.2", "⏳ expired")
        assert all(block["type"] != "actions" for block in kwargs["blocks"])

        await adapter._handle_clarify_action(AsyncMock(), {
            "message": {"ts": "1.2", "blocks": kwargs["blocks"]},
            "channel": {"id": "C1"}, "user": {"name": "norbert", "id": "U_N"},
        }, {"action_id": "hermes_clarify_choice_0", "value": "cid-retire|0"})
        assert mock_client.chat_update.await_count == 1
        assert not cm._entries["cid-retire"].event.is_set()

    @pytest.mark.asyncio
    async def test_other_click_keeps_the_card_retirable_until_the_clarify_ends(self):
        """'Other' is not terminal: the clarify stays pending for typed text, so a later
        timeout/reset must still be able to rewrite the '✏️ Awaiting typed answer' card."""
        from approval import clarify_gateway as cm

        adapter = _make_adapter()
        _attach_auth_runner(adapter)
        mock_client = adapter._team_clients["T1"]
        mock_client.chat_postMessage = AsyncMock(return_value={"ts": "1.2"})
        mock_client.chat_update = AsyncMock()
        cm.register("cid-other", "sk-other", "Which environment?", ["staging", "production"])
        await adapter.send_clarify(
            chat_id="C1", question="Which environment?", choices=["staging", "production"],
            clarify_id="cid-other", session_key="sk-other")
        await adapter._handle_clarify_action(AsyncMock(), {
            "message": {"ts": "1.2", "blocks": []},
            "channel": {"id": "C1"}, "user": {"name": "norbert", "id": "U_N"},
        }, {"action_id": "hermes_clarify_other", "value": "cid-other|other"})
        assert "Awaiting typed answer" in mock_client.chat_update.call_args.kwargs["text"]

        cm.clear_session("sk-other")
        await adapter.retire_clarify_card("cid-other", "⏳ expired")

        assert mock_client.chat_update.await_count == 2
        assert mock_client.chat_update.call_args.kwargs["text"] == "⏳ expired"

# ===========================================================================
# _handle_clarify_action — choice click resolves (b)
# ===========================================================================

class TestSlackClarifyChoiceAction:
    def setup_method(self):
        _clear_clarify_state()


    @pytest.mark.asyncio
    async def test_unauthorized_click_ignored(self):
        from approval import clarify_gateway as cm

        adapter = _make_adapter()
        _attach_auth_runner(adapter, auth_fn=lambda _s: False)
        cm.register("cidAuth", "sk-auth", "Pick", ["a", "b"])
        adapter._clarify_resolved["2.2"] = False

        ack = AsyncMock()
        body = {
            "message": {"ts": "2.2", "blocks": []},
            "channel": {"id": "C1"},
            "user": {"name": "mallory", "id": "U_BAD"},
        }
        action = {"action_id": "hermes_clarify_choice", "value": "cidAuth|0"}

        await adapter._handle_clarify_action(ack, body, action)

        with cm._lock:
            entry = cm._entries.get("cidAuth")
        assert entry is not None
        assert not entry.event.is_set()


# ===========================================================================
# _handle_clarify_action — "Other" → text-capture → typed reply (c)
# ===========================================================================

class TestSlackClarifyOtherFlow:
    def setup_method(self):
        _clear_clarify_state()

    @pytest.mark.asyncio
    async def test_other_flips_to_text_mode_then_typed_reply_resolves(self):
        from approval import clarify_gateway as cm

        adapter = _make_adapter()
        _attach_auth_runner(adapter)
        cm.register("cidO", "sk-other", "Pick", ["x", "y"])
        adapter._clarify_resolved["4.4"] = False

        mock_client = adapter._team_clients["T1"]
        mock_client.chat_update = AsyncMock()

        ack = AsyncMock()
        body = {
            "message": {"ts": "4.4", "blocks": [
                {"type": "section", "text": {"type": "mrkdwn", "text": "❓ Pick"}},
                {"type": "actions", "elements": []},
            ]},
            "channel": {"id": "C1"},
            "user": {"name": "norbert", "id": "U_N"},
        }
        action = {"action_id": "hermes_clarify_other", "value": "cidO|other"}

        await adapter._handle_clarify_action(ack, body, action)

        # Entry flipped to text-capture; NOT yet resolved.
        pending = cm.get_pending_for_session("sk-other")
        assert pending is not None and pending.clarify_id == "cidO"
        assert pending.awaiting_text is True
        with cm._lock:
            entry = cm._entries.get("cidO")
        assert not entry.event.is_set()
        assert "awaiting" in mock_client.chat_update.call_args[1]["text"].lower()

        # Now the gateway text-intercept (platform-agnostic) resolves from the
        # user's next typed message. We exercise that leveraged path directly.
        assert cm.attempt_text_response("cidO", "my custom answer") == cm.TEXT_RESOLVED
        with cm._lock:
            entry = cm._entries.get("cidO")
        assert entry.response == "my custom answer"
        assert entry.event.is_set()


# ===========================================================================
# Base text-fallback unchanged for platforms without an override (e)
# ===========================================================================

class TestBaseAdapterClarifyFallbackUnchanged:
    @pytest.mark.asyncio
    async def test_base_numbered_text_fallback(self):
        from gateway.platforms.base import BasePlatformAdapter, SendResult

        class _Stub(BasePlatformAdapter):
            name = "stub"

            def __init__(self):
                self.sent: list = []

            async def connect(self, *, is_reconnect: bool = False): pass
            async def disconnect(self): pass
            async def send(self, chat_id, content, **kw):
                self.sent.append(content)
                return SendResult(success=True, message_id="1")
            async def edit(self, *a, **k): return SendResult(success=False)
            async def get_history(self, *a, **k): return []
            async def get_chat_info(self, *a, **k): return {}

        adapter = _Stub()
        result = await adapter.send_clarify(
            chat_id="c", question="Pick a fruit",
            choices=["apple", "banana"], clarify_id="x", session_key="s",
        )
        assert result.success is True
        text = adapter.sent[0]
        assert "Pick a fruit" in text
        assert "1." in text and "apple" in text
        assert "2." in text and "banana" in text
