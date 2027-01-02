"""Labelled HashiCorp Vault unseal and recovery keys, which have no prefix."""

import json
import time

import pytest

from agent.outbound_files import scan_outbound_file
from agent.redact import redact_sensitive_text, redact_terminal_output
from agent.tool_dispatch_helpers import make_tool_result_message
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
    '"unseal_keys_hex": [\n    "{}"\n  ],', "unseal_key_b64: '{}'", "VAULT_UNSEAL_KEY_BASE_64={}",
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


KEYS = [SHARE[::-1], SHARE, BASE64, BASE64_SHARE]


def _visible(text, **options):
    out = redact_sensitive_text(text, force=True, **options)
    return [key for key in KEYS if key.rstrip("=") in out]


def _nested(text):
    """The text raw, as a JSON string, and as a JSON string inside another one."""
    return text, json.dumps(text), json.dumps({"output": json.dumps({"output": text})})


def _assert_masked(text):
    for spelling in _nested(text):
        for file_read in (False, True):
            assert _visible(spelling, file_read=file_read) == [], spelling
    for file_read in (False, True):
        _, once, twice = (redact_sensitive_text(spelling, force=True, file_read=file_read) for spelling in _nested(text))
        assert json.loads(once) and json.loads(json.loads(twice)["output"])["output"]


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_every_key_of_a_stored_terminal_result_is_masked_in_the_export(newline):
    text = "".join(f"Unseal Key {n}: {key}{newline}" for n, key in enumerate(KEYS, 1))
    _assert_masked(text)
    content = json.dumps({"output": text, "exit_code": 0})
    out = redact_session_data({"messages": [{"role": "tool", "content": content}]})["messages"][0]["content"]
    assert not any(key.rstrip("=") in out for key in KEYS)
    assert json.loads(out)["output"].count("Unseal Key") == len(KEYS)


@pytest.mark.parametrize("key", [*KEYS, "n" + BASE64[1:]])
@pytest.mark.parametrize("before", [
    "operator unseal -address http://v:8200 ", "operator unseal --address http://v:8200 -format json ",
    "operator unseal --address=http://v:8200 ", "operator unseal -- ", "operator unseal -migrate ",
    "operator unseal -ca-cert \"/path with spaces/ca.pem\" ", "operator unseal -ca-cert='/path with spaces/ca.pem' ",
    "operator unseal -ca-cert C:\\temp\\new\\ca.pem ", "operator unseal -migrate\t", "operator unseal\t",
    "operator unseal \\\n  ", "operator unseal \\\r\n  ", "operator \\\n  unseal ", "operator unseal \\\n",
    "operator unseal -address http://v:8200 \\\n  -format json \\\n  ",
    "Unseal key:\n  ", "Unseal key:\r\n", "Unseal key: \\\n  ", "Unseal key:\t", "Unseal key:\n",
])
def test_a_key_behind_flags_and_line_breaks_is_masked(before, key):
    text = f"vault {before}{key}"
    for spelling in _nested(text):
        for file_read in (False, True):
            out = redact_sensitive_text(spelling, force=True, file_read=file_read)
            assert key.rstrip("=") not in out, spelling
            assert out.startswith(spelling[:spelling.index(key)])


@pytest.mark.parametrize("text", [
    "unseal_keys:\n  - {}\n  - {}\n  - {}\n  - {}\n", "unseal_keys_b64:\n- {}\n- {}\n- {}\n- {}\n",
    "recovery_keys_hex:\r\n- \"{}\"\r\n- '{}'\r\n- {}\r\n- {}\r\n",
    '{{"unseal_keys_b64": [\n    "{}",\n    "{}",\n    "{}",\n    "{}"\n  ]}}', "unseal_keys = ['{}', '{}', '{}', '{}']",
    "unseal_keys: [{} {} {} {}]", 'unseal_keys: ["REDACTED", "{}", "***", "{}", "{}", "{}"]',
    "unseal_keys:\n  - {} # Alice\n  - \"{}\"  # Bob\n  - {}\n  - {}", "unseal_keys: [\n  {}, # Alice\n  {} # Bob\n  , {},\n  {}]",
    "unseal_keys: [\n{},\n{},\n{},\n{}\n]",
    '"unseal_keys_b64":\n  [\n"{}", "{}", "{}", "{}"', '"unseal_keys_b64": \\\n ["{}", "{}", "{}", "{}"]',
    "vaultUnsealKey: {}\nVaultRecoveryKey: {}\nrootUnsealKeys: [{}, {}]",
    "unseal_keys_base_64: {}\nunsealKeysBase64: {}\nunseal_key_base-64: {}\nunsealKeyB64: {}",
])
def test_lists_and_field_names(text):
    _assert_masked(text.format(*KEYS))


@pytest.mark.parametrize("text", [
    f"vault operator unseal -status; sha256sum {HEX}", f"vault operator unseal -status && sha256sum {HEX}",
    f"vault operator unseal -status | grep {HEX}", f"vault operator unseal\n{HEX}  backup.tar",
    f"funsealKey: {HEX}", f"unseal_keys: []\nsha256:\n- {HEX}", f"unseal_keys_sha256:\n- {HEX}",
    "recoveryKey = buildRecoveryKeyForTheCurrentTenantFromTheStoredShares(x)",
    "recovery_key: /var/lib/application/recovery/material/for/the/current/tenant/key",
    "recovery_key: /var/lib/example/recovery/keys/production/ca.pem", "recoveryKey = buildRecoveryKeyForTheCurrentTenantFromStore(x)",
])
def test_other_digests_names_and_paths_stay(text, tmp_path):
    for spelling in _nested(text):
        for options in ({}, {"file_read": True}, {"code_file": True}):
            assert redact_sensitive_text(spelling, force=True, **options) == spelling
    (tmp_path / "notes.txt").write_text(text, encoding="utf-8")
    assert scan_outbound_file(tmp_path / "notes.txt").files


def test_a_checksum_behind_a_listed_key_stays():
    for text in (*_nested(f'unseal_keys: ["{SHARE}"\n{HEX}  backup.tar\n'), f'unseal_keys: ["{SHARE}", "sha256 {HEX}"]'):
        out = redact_sensitive_text(text, force=True)
        assert SHARE not in out and HEX in out


def test_a_cut_list_ends_at_the_first_other_text():
    path = "/var/lib/application/recovery/material/for/the/current/tenant"
    for text in _nested('"unseal_keys_b64": [\n  "' + '",\n  "'.join(KEYS) + f'"\nsha256: {HEX}\n{path}\n'):
        assert _visible(text) == []
        out = redact_sensitive_text(text, force=True)
        assert HEX in out and path in out


def test_a_tool_result_in_json_keeps_the_field_name_with_its_keys():
    data = {"unseal_keys_b64": KEYS, "vaultUnsealKey": SHARE, "sha256": HEX, "sums": [HEX]}
    for content in (json.dumps(data), json.dumps(data, indent=2), json.dumps({"result": json.dumps(data)})):
        out = make_tool_result_message("mcp_vault_init", content, "call_1")["content"]
        assert not any(key.rstrip("=") in out for key in KEYS)
        assert out.count(HEX) == 2


@pytest.mark.parametrize("escaped", [("/", "\\/"), ("+", "\\u002B")])
def test_a_key_with_escaped_characters_in_json_is_masked(escaped):
    key = "q83v/jRW+JCrze8SNFZ4kKvN7xI0VniQq83vEjRWeJA="
    content = json.dumps({"unseal_keys_b64": [key, SHARE]}).replace(*escaped)
    for text in (content, json.dumps({"output": content})):
        for out in (redact_sensitive_text(text, force=True), make_tool_result_message("mcp_vault_init", text, "call_1")["content"]):
            assert "SNFZ4kKvN7xI0VniQ" not in out and SHARE not in out


def test_a_tool_result_stays_when_redaction_is_off(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    content = json.dumps({"unseal_keys_b64": KEYS})
    assert make_tool_result_message("some_plugin_tool", content, "call_1")["content"] == content


def test_long_repetitive_text_stays_fast():
    for unit in ("unseal_keys: [", "unseal key: \\n", "operator unseal -a b ", "operator unseal -a\\t", "\\", "- " + HEX + "\n",
                 "operator unseal -\"", "unseal_keys:\\n\\n",
                 '["a", ', "unseal_keys: [ # ", "\\/"):
        text = "unseal_keys: operator unseal -a " + unit * (60_000 // len(unit))
        started = time.process_time()
        redact_sensitive_text(text, force=True)
        assert time.process_time() - started < 5, unit
