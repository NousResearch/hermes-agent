"""A flag value that starts like a reference but is none is masked; a reference stays readable."""

import json

import pytest

from agent.redact import redact_sensitive_text, redact_terminal_output

# Opaque: no vendor prefix, so only the flag in front of it can hide it.
SECRET = "Zq7LmXw4" + "Rt9Kd2VbNh8"
SURFACES = {
    "text": redact_sensitive_text,
    "code": lambda text: redact_sensitive_text(text, code_file=True),
    "file": lambda text: redact_sensitive_text(text, file_read=True),
    "ps": lambda text: redact_terminal_output(text, "ps auxww"),
}


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("value", [
    f"$2b$12${SECRET}", f"'$6${SECRET}'", f'"$argon2id$v=19$m=65536,t=3,p=4${SECRET}"', f"'$ecret!{SECRET}'", f"$ecret*{SECRET}",
])
def test_a_literal_value_is_masked(value, surface):
    out = SURFACES[surface](f"srv --password {value} --port 80")
    assert SECRET not in out
    assert out.startswith("srv --password ") and out.endswith(" --port 80")


def test_a_literal_value_in_an_argument_list_is_masked():
    out = json.loads(redact_sensitive_text(json.dumps(["srv", "--password", f"$2b$12${SECRET}", "--port", "80"])))
    assert SECRET not in out[2] and out[3:] == ["--port", "80"]


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("value", [
    "$TOKEN", '"$TOKEN"', "${TOKEN}", "${TOKEN:-}", "$1", "$@", "$TOKEN_1/$X", "$CONFIG[token]", "$env:TOKEN", "$Token2.Value", "$(cat /run/token1)",
    "${{ secrets.TOKEN_2 }}", "%TOKEN_2_VALUE%", "%s", "%(token12345)s", "<your-token-123>", "<token12345.txt", "{token_12345}", "{token_12345:>20}", "{token_12345 or fallback}", "%TOKEN_12345:~0,3%", "%08.5f", "%s@db1.internal", "$1$TOKEN_VALUE", "$TOKEN**", "$TOKEN~~", "{{ token }}", "{self.token(12345)}",
])
def test_a_reference_is_kept(value, surface):
    text = f"srv --token {value} --port 80"
    assert SURFACES[surface](text) == text
