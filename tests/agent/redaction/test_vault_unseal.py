"""Labelled HashiCorp Vault unseal and recovery keys, which have no prefix."""

import json

import pytest

from agent.redact import redact_sensitive_text, redact_terminal_output
from hermes_cli.session_export_md import redact_session_data

HEX = "0123456789abcdef" * 4
SHARE = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08" + "1f"
BASE64 = "q83vEjRWeJCrze8SNFZ4kKvN7xI0VniQq83vEjRWeJA="
BASE64_SHARE = "q83vEjRWeJCrze8SNFZ4kKvN7xI0VniQq83vEjRWeJCr"


@pytest.mark.parametrize("key", [HEX, HEX.upper(), SHARE, BASE64, BASE64_SHARE])
@pytest.mark.parametrize("text", [
    "Vault unseal key: {}", "Unseal Key 1: {}", "Recovery Key 5: {}", "the vault unseal key is {}.", "unseal key = {}",
    "Unseal Key (will be hidden): {}", "**Unseal Key 1:** `{}`", "unseal_key: {}", '{{"unseal_key": "{}"}}', "unsealKey={}",
    '{{\\"unseal_key\\": \\"{}\\"}}', "Unseal key:\n{}", "vault operator unseal {}", "vault operator unseal -address=http://v:8200 {}",
    '"unseal_keys_hex": [\n    "{}"\n  ],', "unseal_key_b64: '{}'",
])
def test_a_labelled_key_is_masked(text, key):
    text = text.format(key)
    for out in (redact_sensitive_text(text, force=True), redact_sensitive_text(text, force=True, file_read=True),
                redact_terminal_output(text, "vault operator init", force=True)):
        assert key.rstrip("=") not in out
        assert out.startswith(text[:text.index(key)])


@pytest.mark.parametrize("inner", ["eyJ", "/AKIA", "+AIza", "/hf", "/sk", "+gAAAA"])
@pytest.mark.parametrize("text", ["Unseal Key 1: {}", "vault operator unseal {}", '{{"unseal_keys_b64": ["{}"]}}'])
def test_a_key_that_holds_the_start_of_another_key_format_is_masked_whole(text, inner):
    head, tail = BASE64[:15], BASE64[15 + len(inner):]
    text = text.format(head + inner + tail)
    for file_read in (False, True):
        out = redact_sensitive_text(text, force=True, file_read=file_read)
        assert head[6:] not in out and tail[:-8] not in out


def test_every_key_of_a_list_is_masked():
    keys = [SHARE[::-1], SHARE, BASE64_SHARE]
    out = redact_sensitive_text(json.dumps({"unseal_keys_b64": keys, "sha256": HEX}), force=True)
    assert not any(key in out for key in keys)
    assert HEX in out and json.loads(out)


@pytest.mark.parametrize("text", [
    f"sha256: {HEX}", f"{HEX}  unseal-key-docs.md", f"Unseal the vault, then check {HEX}", f"unseal key count: {HEX}",
    "Unseal Key 1: <your key>", "unseal_key: ${VAULT_UNSEAL_KEY}", "Unseal Key Shares: 5", "recovery key: see the safe",
    f"Unseal key (SHA-256): {HEX}", f"Recovery key (fingerprint): {HEX}",
    f"Unseal key 1 is in the safe.\n{HEX}  backup.tar",
])
def test_digests_and_placeholders_stay(text):
    assert redact_sensitive_text(text, force=True) == text


def test_a_redacted_session_export():
    text = f"Vault unseal key: {HEX}"
    call = {"function": {"name": "terminal", "arguments": json.dumps({"command": f"vault operator unseal {HEX}"})}}
    out = json.dumps(redact_session_data({"title": text, "messages": [
        {"role": "user", "content": text}, {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "content": f"digest sha256:{HEX[::-1]}"}]}))
    assert HEX not in out
    assert HEX[::-1] in out
