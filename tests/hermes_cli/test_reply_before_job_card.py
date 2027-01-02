"""A job card opens at the turn's end, before ``message.complete``: the whole reply is on screen above it,
and the settlement does not print it again (offline CLI run on 86f4d17e: the last line only reached the
status row while the card waited)."""
import re
from types import SimpleNamespace

import pytest

import cli as cli_module
from cli import HermesCLI
from hermes_cli.gateway_agent import GatewayAgent, _Turn
from tests.hermes_cli import test_classic_cli_gateway_session as sessions
from tools import terminal_tool

SID, gateway = sessions.SID, sessions.gateway
FIRST, LAST = "Have a good trip.", "I suggested two reminders."
CARD = {"prompt_id": "p1", "execution_generation": 7, "approval_kind": "schedule", "command": "<cronjob_manage>",
        "description": "Schedule a job", "choices": ["once", "deny"]}


def _cli(monkeypatch, screen):
    cli = HermesCLI.__new__(HermesCLI)
    cli.show_reasoning = cli.show_timestamps = cli._last_turn_interrupted = False
    cli.final_response_markdown = "raw"
    cli._spinner_text = ""
    cli._invalidate = lambda *a, **k: None
    cli._reset_stream_state()
    monkeypatch.setattr(cli_module, "_cprint", lambda s="": screen.append(re.sub(r"\x1b\[[0-9;]*m", "", str(s))))
    return cli


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("reply", [f"{FIRST}\n\n{LAST}", LAST])
@pytest.mark.parametrize("suffix", ["", "\n\nAppended by a transform."])
def test_the_whole_reply_is_above_the_card_and_printed_once(gateway, monkeypatch,
                                                            streaming, reply, suffix):
    screen, above = [], []
    cli = _cli(monkeypatch, screen)
    connection = gateway[0]
    agent = GatewayAgent(connection=connection, session_id=SID,
                         stream_delta_callback=cli._stream_delta if streaming else None)
    agent.reply_before_card_callback = cli._reply_before_card
    monkeypatch.setattr(terminal_tool, "_get_approval_callback", lambda: lambda *a, **k: above.extend(screen) or "deny")
    agent._turn = turn = _Turn(SID)
    for i in range(0, len(reply), 7):
        agent._dispatch("message.delta", {"text": reply[i:i + 7]}, None, {})
    agent._dispatch("approval.request", CARD, None, {})
    waiting = "\n".join(above)
    assert LAST in waiting and all(line in waiting for line in reply.split("\n")), waiting

    complete = {"text": reply + suffix, "outcome": "completed"}
    turn.admission = "adm"
    stored = {"final_response": reply + suffix, "response_transformed": bool(suffix),
              "pre_transform_response": reply if suffix else None}
    monkeypatch.setattr(connection, "call", lambda *a, **k: {"result": stored})
    result = agent._result([], "hi", complete, turn)
    cli._flush_stream()  # _chat_settle_turn
    cli._chat_print_response_panel(SimpleNamespace(result=result, use_streaming_tts=False, box_opened=False),
                                   result["final_response"])
    final = "\n".join(screen)
    assert final.count(LAST) == 1 and final.count(suffix.strip() or LAST) == 1, final


def test_a_reply_the_card_did_not_show_still_prints(gateway, monkeypatch):
    """Text shown above a card that is not the settled reply never hides the reply."""
    screen = []
    cli = _cli(monkeypatch, screen)
    agent = GatewayAgent(connection=gateway[0], session_id=SID)
    turn = _Turn(SID)
    turn.shown_before_card = "Let me look."
    result = agent._result([], "hi", {"text": LAST, "outcome": "completed"}, turn)
    cli._chat_print_response_panel(SimpleNamespace(result=result, use_streaming_tts=False, box_opened=False),
                                   result["final_response"])
    assert "\n".join(screen).count(LAST) == 1, screen
