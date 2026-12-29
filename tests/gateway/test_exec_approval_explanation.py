"""The "what it does" line on messaging approval prompts (``approvals.explain``, #27604).

It sits above the command, so it is readable when the command is cut. It never changes whether the command
is cut or which answers are offered: a command that shows whole keeps showing whole, and the line takes
only free room; a command that is cut anyway gives the line a fixed share of its preview.
"""

import asyncio
import importlib
import threading
from types import SimpleNamespace

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base_exec_approval import card_reason_with_why, render_exec_approval
from gateway.run_turn_runner import TurnRunner
from tests.gateway._plugin_adapter_loader import load_plugin_adapter

LINE = "What it likely does (unverified): Deletes the site's cache folder & <b>rebuilds</b> it, so pages load slowly at first."
REASON = "script execution via heredoc"
WHY = "Asked because approvals are set to Manual and no saved approval for this chat or profile covers this."
CARDS = {"telegram": 4096, "discord": 2000, "slack": 3000, "whatsapp_cloud": 1024, "matrix": 0}


def _adapter(name):
    module = importlib.import_module(f"plugins.platforms.{name}.adapter")
    cls = next(c for n, c in vars(module).items() if n.lower() == name.replace("_", "") + "adapter")
    adapter = cls.__new__(cls)
    if name == "discord":
        adapter._approval_mention_content = lambda: "<@&123456789012345678>"
    return adapter


def _script(length: int) -> str:
    head, tail = "python3 - <<'EOF'\n", "\nEOF"
    return head + "x" * (length - len(head) - len(tail)) + tail


def _longest_whole(adapter) -> int:
    """Length of the longest script the card shows whole without the line."""
    low, high = 100, 6000
    while low < high:
        mid = (low + high + 1) // 2
        low, high = (low, mid - 1) if render_exec_approval(adapter, _script(mid), REASON, False, True)[1] else (mid, high)
    return low


@pytest.mark.parametrize("name, cap", CARDS.items())
def test_the_line_never_cuts_a_command_and_is_there_when_the_command_is_cut(name, cap):
    adapter = _adapter(name)
    shown = adapter._ea_escape(LINE)
    whole = _longest_whole(adapter)
    for length in (100, whole - 300, whole - 20, whole, whole + 1, whole + 500, 20_000):
        plain, cut = render_exec_approval(adapter, _script(length), REASON, False, True)
        text, cut_with_line = render_exec_approval(adapter, _script(length), REASON, False, True, explanation=LINE)
        assert cut_with_line == cut, length
        if cap:
            assert adapter.message_len_fn(text) <= cap, length
        if shown in text:
            assert text.index(shown) < text.index("python3 -")  # read before the command
        else:
            assert not cut and text == plain, length  # no room beside a whole command: the card is as it was
        if cut or length == 100:
            assert shown in text, length
        assert REASON in text and "it will NOT run" in text


@pytest.mark.parametrize("name", ["telegram", "discord", "slack", "whatsapp_cloud"])
def test_a_long_line_on_a_cut_card_is_shortened_not_dropped(name):
    adapter = _adapter(name)
    text, cut = render_exec_approval(adapter, _script(9000), REASON, False, True, explanation=LINE + " & more" * 60)
    lead = text[:text.index("python3 -")]
    assert cut and adapter._ea_escape(LINE) in lead and "…\n\n" in lead
    assert adapter.message_len_fn(text) <= CARDS[name]


def test_discord_keeps_its_command_label_on_the_command():
    text, _ = render_exec_approval(_adapter("discord"), "rm -rf build", REASON, False, True, explanation=LINE)
    assert f"{LINE}\n\n**Requested command:**\n```bash\nrm -rf build\n```" in text


@pytest.mark.parametrize("name", ["telegram", "discord", "slack", "whatsapp_cloud"])
def test_the_policy_line_gives_way_to_the_explanation(name):
    adapter = _adapter(name)
    both = card_reason_with_why(adapter, "rm -rf build", REASON, WHY, False, explanation=LINE)
    assert both.endswith(WHY)
    text, _ = render_exec_approval(adapter, "rm -rf build", both, False, True, explanation=LINE)
    assert adapter._ea_escape(LINE) in text and WHY in text
    for length in range(200, _longest_whole(adapter) + 1, 25):
        alone = render_exec_approval(adapter, _script(length), REASON, False, True, explanation=LINE)
        reason = card_reason_with_why(adapter, _script(length), REASON, WHY, False, explanation=LINE)
        text = render_exec_approval(adapter, _script(length), reason, False, True, explanation=LINE)
        assert (adapter._ea_escape(LINE) in text[0], text[1]) == (adapter._ea_escape(LINE) in alone[0], alone[1])


def _turn(adapter) -> TurnRunner:
    turn = object.__new__(TurnRunner)
    turn._ctx = SimpleNamespace(_status_adapter=adapter, _status_chat_id="chat", session_key="explain",
                                _status_thread_metadata=None, _run_still_current=lambda: True)
    turn._schedule = lambda coro, _m: SimpleNamespace(result=lambda timeout=None: asyncio.run(coro))
    turn._close_native_stream_boundary = lambda *_a, **_k: True
    return turn


def test_the_runner_hands_the_line_to_the_card_and_spares_an_older_adapter():
    """A plugin adapter whose ``send_exec_approval`` predates the parameter keeps its buttons."""
    calls = []

    class Current:
        def pause_typing_for_chat(self, chat_id):
            pass

        async def send_exec_approval(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(success=True, error=None, message_id="m")

    class Older(Current):
        async def send_exec_approval(self, chat_id, command, session_key, description=None, metadata=None,
                                     allow_permanent=True, allow_session=True, smart_denied=False, request_id=None):
            calls.append({"command": command})
            return SimpleNamespace(success=True, error=None, message_id="m")

    line = LINE + " \u26a0\ufe0f"  # already cleaned where it was written: a second pass would spell the emoji out
    for adapter in (Current(), Older()):
        _turn(adapter)._render_approval_sync({"command": "rm -rf build", "description": REASON, "explanation": line})
    assert calls[0]["explanation"] == line and calls[1] == {"command": "rm -rf build"}


class _TextAdapter:
    """No buttons, and a ``send`` that cuts at ``limit``: the plain-text ``/approve`` prompt."""

    splits_long_messages = False

    def __init__(self, limit: int):
        self.max_message_length_for_chat = lambda _chat: limit
        self.message_len_fn_for_chat = lambda _chat: len


@pytest.mark.parametrize("limit", [450, 600, 1500, 4096])
def test_the_text_prompt_keeps_its_command_and_answers(limit, monkeypatch):
    from gateway.run_turn_runner_approval_text import approval_text_prompt

    adapter, marked = _TextAdapter(limit), []
    monkeypatch.setattr("approval.gate.restrict_gateway_approval_text_to_deny", lambda *_a: marked.append(1))

    def prompt(command, explanation):
        marked.clear()
        return approval_text_prompt(adapter, "chat", "s", "r", command, REASON, "/", WHY,
                                    explanation=explanation), bool(marked)

    for length in range(60, limit + 400, 20):
        command = _script(length)
        plain, plain_deny = prompt(command, "")
        text, deny = prompt(command, LINE)
        assert deny == plain_deny and (command in text) == (command in plain), length
        assert len(text) <= max(limit, len(plain))
        assert "/approve" in text or deny
        if LINE in text:
            assert text.index(LINE) < text.index("python3 -")
        if command not in text and limit > 450:  # 450 has no room for the line beside Deny and the deadline
            assert LINE in text, length
    assert (LINE in prompt(_script(60), LINE)[0]) == (limit > 450)


def test_a_splitting_platform_gets_the_line_above_the_whole_command():
    from gateway.run_turn_runner_approval_text import approval_text_prompt

    adapter = load_plugin_adapter("irc").IRCAdapter(PlatformConfig(enabled=True, extra={}))
    adapter.splits_long_messages = True
    text = approval_text_prompt(adapter, "chat", "s", "r", "rm -rf build", REASON, "/", explanation=LINE)
    assert text.index(LINE) < text.index("rm -rf build") < text.index(REASON)


def test_viewers_and_isolated_workers_receive_the_line():
    """The classic CLI reads its prompts from the session's event stream, and a worker's prompt crosses to
    its owner as a frame: a field either one drops is a line nobody sees."""
    from agent.managed_worker import APPROVAL_FRAME_FIELDS
    from gateway.session_pending_controls import PendingControls
    from tui_gateway.contracts.canonical_sessions import CanonicalPendingPrompt

    assert "explanation" in APPROVAL_FRAME_FIELDS and "explanation" in CanonicalPendingPrompt.model_fields
    published = []
    controls = PendingControls(SimpleNamespace(
        lock=threading.RLock(), publish=lambda _sid, prompt, event_type: published.append(prompt)))
    controls.register("sid", "route", 1, {"request_id": "r", "command": "rm -rf build", "description": REASON,
                                          "explanation": LINE + " \u26a0\ufe0f"})
    controls.register("sid", "route", 1, {"request_id": "q", "command": "rm -rf build", "description": REASON})
    assert published[0]["explanation"] == LINE + " \u26a0\ufe0f" and "explanation" not in published[1]
