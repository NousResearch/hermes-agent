"""The ``/gate`` help text offers exactly the verbs its handler answers.

``hermes_cli.commands`` renders the description, the argument hint and the tab-completable
subcommand list every surface shows; ``approval.decision_model_command.run_gate_command`` is the one
body behind the gateway chat and the classic CLI. A verb the handler dropped but the help still
offers is a dead end a person types, so the two are pinned together here. Every id is synthetic and
the logs live in this test's own Hermes home.
"""

from __future__ import annotations

import pytest

from approval import decision_model_command, decision_model_feedback
from hermes_cli.commands import resolve_command

SESSION = "test-decision-model-command-surface"
UNKNOWN_ID = "00000000"


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    """This test's own Hermes home, and no feedback memory carried in from another test."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    decision_model_feedback.clear()
    decision_model_feedback._forget_file_state()
    yield home


def _gate():
    definition = resolve_command("/gate")
    assert definition is not None
    return definition


def test_every_advertised_verb_is_answered_by_the_handler():
    definition = _gate()
    usage = decision_model_command.run_gate_command("", SESSION)

    for verb in definition.subcommands:
        reply = decision_model_command.run_gate_command(f"{verb} {UNKNOWN_ID}", SESSION)
        assert reply != usage, verb


def test_cancel_is_neither_offered_nor_answered():
    definition = _gate()
    usage = decision_model_command.run_gate_command("", SESSION)

    assert "cancel" not in definition.subcommands
    assert "cancel" not in definition.description
    assert "cancel" not in definition.args_hint
    # The dropped verb is not silently accepted either: it answers with the usage line.
    assert decision_model_command.run_gate_command(f"cancel {UNKNOWN_ID}", SESSION) == usage
