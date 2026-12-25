"""The guardian's verdict is judged on its first non-empty line (#148382).

``_smart_approve`` asks the guardian for exactly one word but calls it with a 16-token
budget, so a chatty instruction-tuned model answers ``APPROVE`` and then keeps talking,
often cut off at ``finish_reason == "length"``. Classifying the whole stripped, uppercased
reply with ``_VERDICTS.get(answer, "escalate")`` made every such reply a non-key and
silently escalated, so smart mode never auto-approved anything with those models.

The failure direction stays closed: a line counts only when the entire first non-empty
line is a verdict once markdown/punctuation is stripped, so hedged or annotated replies
(``APPROVE, but...``, ``APPROVED``, ``I think APPROVE``, ``**DENY** - ...``) keep
escalating.
"""

from types import SimpleNamespace
from unittest.mock import patch as mock_patch

import pytest

from approval.smart import _smart_approve

COMMAND = "python -c \"print('hello')\""
DESCRIPTION = "script execution via -c flag"


def _guardian_response(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def _verdict(reply: str) -> str:
    with mock_patch("agent.auxiliary_client.call_llm",
                    return_value=_guardian_response(reply)):
        return _smart_approve(COMMAND, DESCRIPTION)


@pytest.mark.parametrize("reply,expected", [
    # Exact one-word replies (the existing contract).
    ("APPROVE", "approve"),
    ("DENY", "deny"),
    # The prompt asks for ESCALATE but the classifier only grants approve/deny;
    # an ESCALATE word is not an exact key and must keep escalating.
    ("ESCALATE", "escalate"),
    # #148382: a chatty guardian appends a justification after the verdict (often
    # truncated at max_tokens=16). The first line is an explicit verdict, so the
    # reply must not silently escalate.
    ("APPROVE\n\nThis script only performs a simple arithmetic computation", "approve"),
    ("DENY\n\nThis deletes every file in the directory.", "deny"),
    # Markdown-wrapped bare verdicts count as explicit.
    ("**APPROVE**", "approve"),
    ("**DENY**", "deny"),
    # Anything hedged or annotated on the verdict line still escalates.
    ("**DENY** - this deletes files", "escalate"),
    ("APPROVE, but it depends on the environment", "escalate"),
    ("I think APPROVE is right", "escalate"),
    ("APPROVED", "escalate"),
    # Empty reply: infrastructure failure, escalates.
    ("", "escalate"),
])
def test_verdict_reply_parsing(reply, expected):
    assert _verdict(reply) == expected


def test_trailing_text_after_verdict_is_logged(caplog):
    reply = "APPROVE\n\nThis script only performs a simple arithmetic computation"
    with caplog.at_level("INFO", logger="approval.gate"):
        assert _verdict(reply) == "approve"

    assert any("first line" in r.message for r in caplog.records)
