"""EDGE-031 on the classic CLI: a ``/queue`` admission another client steered into a turn that then
stalled is recovered after a reconnect from ``prompt.receipt``; its ``steer_evidence`` is shown, so the
interrupted turn never reads as an invitation to send the correction again."""
import types

import pytest

from hermes_cli.cli_chat_turn_mixin import CLIChatTurnMixin
from hermes_cli.gateway_agent import GatewayAgent, _Turn


def _recovered(evidence):
    agent = GatewayAgent.__new__(GatewayAgent)
    agent.session_id, agent._turn, agent._pending_cli_user_message = "s1", None, None
    receipt = {"admission_id": "adm-1", "status": "terminal", "outcome": "interrupted"}
    if evidence is not None:
        receipt["steer_evidence"] = evidence
    return agent._result([], "use port 9090", {"_receipt": receipt}, _Turn("s1"))


@pytest.mark.parametrize("evidence, says", [
    ("consumed", "Read by the model before the stall (do not resend)"),
    ("needs_confirmation", "Sent to the model but unanswered; do not resend"),
    ("unknown", "Delivery could not be confirmed"),
    (None, None),
])
def test_recovered_steered_admission_shows_its_delivery_evidence_and_offers_no_resend(evidence, says, capsys):
    out = _recovered(evidence)
    assert out["interrupted"] is True and not out.get("interrupt_message"), "nothing is queued to send again"
    if says is None:
        assert out["steer_notice"] is None, "an ordinary interrupted turn gets no correction notice"
        return
    assert out["steer_notice"].startswith("Queued correction steered into a turn that stopped.")
    assert says in out["steer_notice"]
    CLIChatTurnMixin._chat_note_unsaved(types.SimpleNamespace(session_id="s1"), types.SimpleNamespace(result=out))
    assert says in capsys.readouterr().out
