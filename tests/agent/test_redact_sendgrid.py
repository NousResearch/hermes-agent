"""SendGrid keys are ``SG.<key-id>.<key-secret>``: the secret segment must not survive (#58167)."""

import pytest

from agent.redact import redact_sensitive_text

KEY_ID = "q7Zr4Lm9Xc2Vb5Nw8Kd3Hf"
KEY_SECRET = "Ab3dE5gH7jK9mN1pQ3sT5vX7zB9dF1hJ3kL5nP7rT9v"


@pytest.fixture(autouse=True)
def _ensure_redaction_enabled(monkeypatch):
    monkeypatch.delenv("HERMES_REDACT_SECRETS", raising=False)
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


def _outputs(text: str) -> list[str]:
    return [redact_sensitive_text(text, force=True),
            redact_sensitive_text(text, force=True, file_read=True, secret_file=True)]


@pytest.mark.parametrize("template", ["key: {}", "curl -H 'Authorization: x {}' api", "{}"])
def test_three_part_key_masks_both_segments(template):
    for out in _outputs(template.format(f"SG.{KEY_ID}.{KEY_SECRET}")):
        assert KEY_ID not in out, out
        assert KEY_SECRET not in out, out


def test_two_part_key_still_masked():
    for out in _outputs(f"key: SG.{KEY_ID}"):
        assert KEY_ID not in out, out


def test_short_lookalike_kept():
    assert redact_sensitive_text("SG.short", force=True) == "SG.short"


@pytest.mark.parametrize("line", [
    "        rebound = SG.rebound_binding_fields(",
    "value = SG.rebound_binding_fields",
    "x = SG.selector_unchanged(a)",
    "value = SG.REBOUND_BINDING_FIELDS",
    "SG.reboundBindingFieldsXX(a)",
])
def test_code_using_an_sg_alias_kept(line):
    for out in _outputs(line):
        assert out == line, out


def test_three_part_key_with_identifier_shaped_id_still_masked():
    for key_id, secret in (("rebound_binding_fields", KEY_SECRET),
                           (KEY_ID, KEY_SECRET[:-3]), (KEY_ID, KEY_SECRET + "Zq9")):
        for out in _outputs(f"key: SG.{key_id}.{secret}"):
            assert secret[-12:] not in out, out
