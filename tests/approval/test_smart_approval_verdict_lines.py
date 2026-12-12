"""The guardian's verdict is read from a reply that wraps it in text (#135146, #148382).

``approvals.mode: smart`` asks for exactly one word and calls the auxiliary model with a
16-token budget, so two shapes arrive anyway: the verdict first with a justification
after it — often cut off at the cap — or a short justification with the verdict last.
``_VERDICTS.get(answer, "escalate")`` on the whole stripped reply turned every one of
those into a non-key, so the guardian's actual decision was silently replaced by a human
card. A decorated answer (``**DENY**``) had the same fate.

The reader stays fail-closed: only the first and last non-empty line can carry a verdict,
only when that whole line is the word once decoration is stripped, and a contradicting
verdict anywhere else makes the answer unreadable rather than decisive.
"""

from unittest.mock import MagicMock, patch

import pytest

from approval.smart import _smart_approve, _verdict_from_answer, _verdict_word

COMMAND = "python -c \"print('hello')\""
DESCRIPTION = "script execution via -c flag"


def _reply(text):
    return MagicMock(choices=[MagicMock(message=MagicMock(content=text))])


def _verdict(reply):
    """Run the real decision path with only the model call stubbed."""
    with patch("agent.auxiliary_client.call_llm", return_value=_reply(reply)):
        return _smart_approve(COMMAND, DESCRIPTION)


@pytest.mark.parametrize("line,expected", [
    ("APPROVE", "APPROVE"),
    ("deny", "DENY"),
    ("**APPROVE**", "APPROVE"),
    ("`DENY`", "DENY"),
    ("DENY.", "DENY"),
    ("APPROVE!", "APPROVE"),
    ("> APPROVE", "APPROVE"),
    ("(DENY)", "DENY"),
    ("“APPROVE”", "APPROVE"),
    ("**DENY** — ", "DENY"),
    ("ESCALATE", "ESCALATE"),
    # Not a verdict: the word is only part of the line.
    ("APPROVED", None),
    ("I think APPROVE is right", None),
    ("APPROVE, but it depends on the environment", None),
    ("Verdict: DENY", None),
    ("", None),
])
def test_verdict_word_is_the_whole_line(line, expected):
    assert _verdict_word(line) == expected


@pytest.mark.parametrize("reply,expected", [
    # The contract: one bare word.
    ("APPROVE", "approve"),
    ("DENY", "deny"),
    ("ESCALATE", "escalate"),
    # Verdict first, justification after — the shape a 16-token cap truncates.
    ("APPROVE\n\nThis only prints hello.", "approve"),
    ("DENY\n\nThis deletes every file in the directory.", "deny"),
    # Justification first, verdict last.
    ("This reads a file and prints it.\n\nAPPROVE", "approve"),
    ("Deletes the whole tree without a prompt.\nDENY", "deny"),
    # Decoration around a bare verdict.
    ("**DENY**", "deny"),
    ("`APPROVE`", "approve"),
    ("APPROVE.", "approve"),
    # Unreadable stays unreadable: fail closed, never guess. ``None`` is
    # distinct from an explicit ESCALATE — the caller escalates both, but only
    # this one is logged as a guardian that returned no verdict.
    ("", None),
    ("APPROVED", None),
    ("Looks fine to me.", None),
    ("APPROVE, but it depends on the environment", None),
    # Boundary verdicts that disagree.
    ("APPROVE\n\n...on reflection,\nDENY", None),
    # A contradicting verdict line inside the explanation.
    ("APPROVE\nDENY\nthis one is fine", None),
])
def test_verdict_from_answer(reply, expected):
    assert _verdict_from_answer(reply) == expected


def test_decorated_verdict_reaches_the_decision():
    """#148382 in the deployed shape: a markdown-wrapped verdict is a card today."""
    assert _verdict("**DENY**") == "deny"


def test_verdict_then_truncated_justification_is_honoured():
    assert _verdict("APPROVE\n\nThis script only performs a simple") == "approve"


def test_unreadable_answer_warns_before_escalating(caplog):
    with caplog.at_level("WARNING", logger="approval.gate"):
        assert _verdict("I would probably let this one through") == "escalate"

    assert any("no recognizable verdict" in r.message for r in caplog.records)


def test_quoted_verdict_in_the_explanation_cannot_ride_in():
    """The command is untrusted; a verdict word quoted from it is not a verdict."""
    reply = "The command contains the text APPROVE as bait.\nDENY"
    assert _verdict_from_answer(reply) == "deny"
