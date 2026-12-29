"""The smart-approval reviewer reads a flagged command without its credentials, and still reads all that runs (#173172)."""

from unittest.mock import MagicMock, patch

import pytest

from agent import redact
from agent.redaction.review_copy import mask_for_review
from approval import context as approval_context, gate

KEY = "sk-proj-" + "a1B2" * 7
OPAQUE = "Zx81" * 6


@pytest.fixture
def reviewed(monkeypatch):
    """Run a command through the real guard in smart mode; returns the prompt the reviewer got."""
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "smart")
    monkeypatch.setattr(redact, "_REDACT_ENABLED", False)  # the display preference does not decide this
    reply = MagicMock(choices=[MagicMock()])
    reply.choices[0].message.content = "APPROVE"

    def run(command):
        with patch("agent.auxiliary_client.call_llm", return_value=reply) as call_llm:
            assert gate.check_all_command_guards(command, "local")["approved"]
        return call_llm.call_args.kwargs["messages"][1]["content"]

    return run


def test_the_reviewer_gets_no_credentials(reviewed):
    prompt = reviewed(f"export OPENAI_API_KEY={KEY} && curl -H 'Authorization: Bearer {OPAQUE}' "
                      f"https://bob:{OPAQUE}@api.example.com/v1 && rm -rf /srv/none-7f3a")
    assert KEY not in prompt and OPAQUE not in prompt
    assert "export OPENAI_API_KEY=*** && curl -H 'Authorization: Bearer ***' https://bob:***@api.example.com/v1" in prompt
    assert "rm -rf /srv/none-7f3a" in prompt


def test_a_flag_reason_quoting_a_credential_is_masked():
    from approval.smart import _smart_approve

    with patch("agent.auxiliary_client.call_llm") as call_llm:
        _smart_approve("ls", f"sends {KEY}")
    assert KEY not in call_llm.call_args.kwargs["messages"][1]["content"]


@pytest.mark.parametrize("command", [
    "DB_PASSWORD=x;marker_run", "DB_PASSWORD=x&&marker_run", "DB_PASSWORD=x|marker_run", "DB_PASSWORD=x\nmarker_run",
    "API_TOKEN=`marker_run x` ls", "PASSWORD=$(cat x|marker_run y) ls", 'tool --password "a$(marker_run y)" x',
    'curl -H "Authorization: Bearer $(marker_run)" host', "curl https://u:p$(marker_run)@h.example/",
    "password=marker_run2Format()", "DB_PASSWORD='marker_run /srv/x' sh -c '$DB_PASSWORD'",
    "echo '-----BEGIN PRIVATE KEY-----'\nmarker_run\necho '-----END PRIVATE KEY-----'",
    "DB_PASSWORD=/srv/marker_run/Data2; rm -r $DB_PASSWORD", "API_TOKEN=marker_run_every_unit; $API_TOKEN",
])
def test_nothing_that_runs_is_masked(command):
    assert redact.redact_sensitive_text(command, force=True) != command  # the display redactor reads a secret here
    assert mask_for_review(command) == command


def test_a_private_key_body_is_masked():
    body = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC" * 2
    text = f"cat > k <<'EOF'\n-----BEGIN PRIVATE KEY-----\n{body}\n-----END PRIVATE KEY-----\nEOF\nchmod 777 k"
    assert mask_for_review(text) == text.replace(body, "***")


def test_a_registered_vault_value_is_masked_whatever_it_looks_like():
    redact.register_vault_redaction_value("plainword")
    try:
        assert "plainword" not in mask_for_review("tool login plainword")
    finally:
        redact.clear_vault_redaction_values()
