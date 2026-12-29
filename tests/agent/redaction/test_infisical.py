"""Infisical static service tokens (``st.<uuid>.<32 hex>.<32 hex>``) are masked wherever they are printed."""
import json

import pytest

from agent.redact import redact_code_output, redact_sensitive_text, redact_terminal_output

TOKEN = "st." + "0f1e2d3c-4b5a-4978-8796-a5b4c3d2e1f0" + "." + "0123456789abcdef" * 2 + "." + "fedcba9876543210" * 2
UPPER = "st." + "0F1E2D3C-4B5A-4978-8796-A5B4C3D2E1F0" + "." + "0123456789ABCDEF" * 2 + "." + "FEDCBA9876543210" * 2


@pytest.fixture(autouse=True)
def _redaction_on(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


@pytest.mark.parametrize("line", [
    "{t}",
    "x-{t}",                       # glued to an identifier by a dash
    "wall{t}",                     # right after a letter: the shape needs no boundary on its left
    "{t}, next",
    "INFISICAL_TOKEN={t}",
    '{{"note": "{t}"}}',
    "https://app.example.com/api/v3/secrets?cursor={t}&limit=5",
])
@pytest.mark.parametrize("token", [TOKEN, UPPER])
def test_token_is_masked_in_every_position(line, token):
    text = line.format(t=token)
    for out in (redact_sensitive_text(text, force=True), redact_sensitive_text(text, force=True, file_read=True),
                redact_terminal_output(text, "infisical run -- env"), redact_code_output(text)):
        assert token[3:] not in out and token[-32:] not in out, out


def test_token_after_a_json_escaped_line_break_is_masked():
    """``json.dumps`` writes a line break as backslash + ``n``, so the letter ``n`` sits right before the token."""
    text = json.dumps({"output": "INFO loaded\n" + TOKEN + "\ndone"})
    out = redact_sensitive_text(text, force=True)
    assert TOKEN[-32:] not in out
    assert json.loads(out)["output"].startswith("INFO loaded\n") and json.loads(out)["output"].endswith("\ndone")


@pytest.mark.parametrize("text", [
    "read https://247wallst.com/markets today",
    "st.0f1e2d3c-4b5a-4978-8796-a5b4c3d2e1f0.deadbeef",                                # one segment short
    "st.0f1e2d3c-4b5a-4978-8796-a5b4c3d2e1f0." + "0123456789abcdef" * 2,              # two segments, not three
    "st.0f1e2d3c4b5a49788796a5b4c3d2e1f0." + "0123456789abcdef" * 2 + "." + "fedcba9876543210" * 2,  # no dashes
    "request.0f1e2d3c-4b5a-4978-8796-a5b4c3d2e1f0 dist.0123456789abcdef0123456789abcdef",
    "st.zzzzzzzz-4b5a-4978-8796-a5b4c3d2e1f0." + "0123456789abcdef" * 2 + "." + "fedcba9876543210" * 2,  # not hex
])
def test_other_text_starting_with_st_dot_is_unchanged(text):
    assert redact_sensitive_text(text, force=True) == text
    assert redact_terminal_output(text, "cat notes.txt") == text


def test_infisical_static_service_token():
    """``st.<uuid>.<32 hex>.<32 hex>`` (Infisical static service token, #135822) is masked in
    prose, KEY= assignment and URL-query contexts — the contexts a terminal echo leaks today.
    The dotted SHAPE is the discriminator, never a bare ``st.``: URL hosts such as
    ``247wallst.com`` and truncated ``st.`` fragments must stay byte-identical."""
    token = ("st." + "0f1e2d3c-4b5a-4978-8796-a5b4c3d2e1f0"
             + ".0123456789abcdef0123456789abcdef"
             + ".fedcba9876543210fedcba9876543210")
    assert len(token) == 105
    for line in (
        f"echo {token}",                                    # prose (terminal echo)
        f"MY_VALUE={token}",                                # KEY= assignment, non-secret key name
        f"curl 'https://api.example.com/v3/secrets?cursor={token}'",  # URL query param
    ):
        assert token not in redact_sensitive_text(line), line
        assert token not in redact_terminal_output(line, "echo"), line
    for benign in (
        "read https://247wallst.com/markets today",         # URL host ending in ``st.``
        "st.0f1e2d3c-4b5a-4978-8796-a5b4c3d2e1f0.deadbeef",  # truncated: one segment short
    ):
        assert redact_sensitive_text(benign) == benign
