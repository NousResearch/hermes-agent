"""The smart-approval reviewer reads a flagged command without its credentials, and still reads all that runs (#173172)."""

from unittest.mock import MagicMock, patch

import pytest

from agent import redact
from agent.redaction.review_copy import mask_for_review
from approval import context as approval_context, gate

KEY = "sk-proj-" + "a1B2" * 7
OPAQUE = "Zx81" * 6
SLASHED = "Ab3dEf7h/Jk2mNp9q/Rs5tUv8w/Xy1zAb4c/De6f"  # a base64 key; no part is long enough to look random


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
        _smart_approve("ls", f"sends {KEY} to https://h.example/?api_key={OPAQUE}")
    prompt = call_llm.call_args.kwargs["messages"][1]["content"]
    assert KEY not in prompt and OPAQUE not in prompt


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


@pytest.mark.parametrize("command", [
    "AUTH_URL=https://login.example.com/token; curl $AUTH_URL", "curl --token=https://h.example/marker_run",
    "curl 'https://h.example/?AUTH_URL=https://other.example/marker_run'",
    "curl 'https://h.example/run?code=os.system%28Marker2%29'", "curl 'https://h.example/run?code=marker+--Run2+everything'",
    f"curl 'https://h.example/?key=https://other.example/{OPAQUE}'",
    "API_TOKEN=Users/Ann/Projects2024/CleanupScripts/Run; $API_TOKEN",
    "API_TOKEN=en/US/docs/v1/API/SDK/v2/2026/12/29; ls $API_TOKEN",
    f"API_TOKEN=builds/{'9d6ee7d3' * 5}/Out; ls $API_TOKEN",
    "true&API_TOKEN=marker_run2Format()", f"curl 'https://h.example/?commit={OPAQUE}'",
])
def test_destinations_and_paths_stay(command):
    assert mask_for_review(command) == command


@pytest.mark.parametrize("command", [
    f"curl -H 'Authorization: Bearer {SLASHED}' https://h.example", f"export AWS_SECRET_ACCESS_KEY={SLASHED} && ls",
    f"curl 'https://h.example/?api_key={OPAQUE}'", f"curl 'https://h.example/?a=1&token[]={OPAQUE}&b=2'",
    f"curl 'https://h.example/?sig={SLASHED.replace('/', '%2F')}%3D'",
    f"API_URL=https://bob:{OPAQUE}@h.example/v1 ls",
])
def test_only_the_credential_is_masked(command):
    expected = command
    for value in (SLASHED.replace("/", "%2F") + "%3D", SLASHED, OPAQUE):
        expected = expected.replace(value, "***")
    assert mask_for_review(command) == expected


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
