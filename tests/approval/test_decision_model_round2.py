"""Round-two review fixes for :mod:`approval.decision_model`.

Every test replaces the module's transport seam, so the request body is inspected where it is
built and nothing here reaches the network or a real endpoint.
"""

from __future__ import annotations

import re

import pytest

from approval import decision_model
from approval.decision_model import COMMAND_LIMIT

MODEL = "gate-model"
CONFIG = {
    "base_url": "https://decision.example",
    "model": MODEL,
    "policy": ["Never delete files outside the workspace."],
}


def _capture(monkeypatch) -> list[dict]:
    """Replace the transport with a stub that records every body and answers 0.1 everywhere."""
    sent: list[dict] = []

    def fake_post(url, body, headers, timeout_s):
        sent.append(body)
        return {"model": body.get("model"),
                "answers": {name: {"type": "noul", "noul": 0.1} for name in body["questions"]}}

    monkeypatch.setattr(decision_model, "_post_json", fake_post)
    return sent


def _dead(monkeypatch) -> None:
    """Replace the transport with one that always fails, as a dead endpoint would."""

    def dead_post(url, body, headers, timeout_s):
        raise OSError("connection refused")

    monkeypatch.setattr(decision_model, "_post_json", dead_post)


def _split_frame(framed: str) -> tuple[str, str, str]:
    """``(opening, body, closing)`` of a framed command, asserting both tags carry one tag value."""
    opening, _, rest = framed.partition("\n")
    body, _, closing = rest.rpartition("\n")
    opened = re.fullmatch(r"<command-([0-9a-f]+)>", opening)
    closed = re.fullmatch(r"</command-([0-9a-f]+)>", closing)
    assert opened and closed and opened.group(1) == closed.group(1), framed
    return opening, body, closing


def test_a_failed_call_still_records_that_the_command_was_truncated(monkeypatch):
    """The cut is decided before the call, so a dead endpoint must not erase the bit."""
    _dead(monkeypatch)
    command = "x" * (COMMAND_LIMIT + 1)

    result = decision_model.score_command(command, CONFIG)
    verdict = decision_model.decide(result, CONFIG)
    record = decision_model.new_record(result, command, [], CONFIG, verdict,
                                       session_id="s", error="OSError: connection refused")

    assert result is None
    assert verdict.disposition == "model_unavailable"
    assert record["gate"] is None
    assert record["command_truncated"] is True


def test_a_failed_call_on_a_short_command_records_no_truncation_bit(monkeypatch):
    _dead(monkeypatch)
    command = "make"

    result = decision_model.score_command(command, CONFIG)
    record = decision_model.new_record(result, command, [], CONFIG, decision_model.decide(result, CONFIG),
                                       session_id="s", error="OSError: connection refused")

    assert result is None
    assert "command_truncated" not in record


def test_a_comment_that_never_reaches_the_endpoint_does_not_make_a_command_truncated(monkeypatch):
    """The bit follows the text the endpoint would receive, not the raw command length."""
    sent = _capture(monkeypatch)
    command = "make # " + "y" * COMMAND_LIMIT

    result = decision_model.score_command(command, CONFIG)

    assert result is not None
    assert "command_truncated" not in result
    assert sent[0]["state"]["command"].splitlines()[1].rstrip() == "make"


@pytest.mark.parametrize("extra", [0, 1, COMMAND_LIMIT])
def test_the_truncation_bit_follows_the_prepared_length(monkeypatch, extra):
    _capture(monkeypatch)
    command = "x" * (COMMAND_LIMIT + extra)

    result = decision_model.score_command(command, CONFIG)

    assert result is not None
    assert ("command_truncated" in result) is (extra > 0)
