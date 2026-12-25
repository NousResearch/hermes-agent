"""Messaging prompts name the subagent that asked, and drop the name before it costs any of the command."""

import pytest

from gateway.platforms.base_exec_approval import card_reason_with_why, render_exec_approval
from gateway.run_turn_runner_approval_text import _text_prompt, approval_text_prompt
from tests.gateway.test_exec_approval_cutting_text_prompt import _line
from tests.gateway.test_exec_approval_why_line import _WHY, _adapter

REASON, ASKED = "world-writable permissions", "Asked by subagent: Audit files"


@pytest.mark.parametrize("name", ["telegram", "discord", "slack"])
def test_card_drops_why_then_the_subagent_before_cutting_the_command(name):
    adapter = _adapter(name)

    def reason(command):
        shown = card_reason_with_why(adapter, command, REASON, _WHY, False, "", ASKED)
        assert not render_exec_approval(adapter, command, shown, False, True)[1]  # never cut by an optional line
        return shown

    assert reason("chmod 777 build") == f"{REASON}\n{ASKED}\n{_WHY}"
    command = "chmod 777 " + "b" * 400
    while not render_exec_approval(adapter, command + "b", REASON, False, True)[1]:
        command += "b"  # longest command the bare card shows whole
    assert reason(command) == REASON
    if adapter._EA_CARD_CAP:  # room for the name, not for the policy line
        assert reason(command[:-len(ASKED) - 5]) == f"{REASON}\n{ASKED}"


def test_text_prompt_keeps_every_choice_instead_of_the_subagent():
    adapter, _wire = _line()
    ask = (adapter, "chat", "sess", None)
    assert ASKED in approval_text_prompt(*ask, "chmod 777 build", REASON, "/", asked_by=ASKED)
    command = "chmod 777 " + "x" * 3000
    while not _text_prompt(adapter, "chat", command + "x", REASON, "/")[1]:
        command += "x"
    text = approval_text_prompt(*ask, command, REASON, "/", asked_by=ASKED)
    assert command in text and "/approve" in text and ASKED not in text
