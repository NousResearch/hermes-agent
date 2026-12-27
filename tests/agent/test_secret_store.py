"""Built-in encrypted secret store: storage, agent references, redaction, and CLI."""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path

import pytest

from agent import secret_store
from agent.file_safety import get_read_block_error, is_write_denied
from agent.redact_secret_sources import redact_secret_source_values
from agent.secret_store import (
    SecretStore,
    SecretStoreError,
    normalize_secret_name,
    referenced_secret_names,
    resolve_secret_env,
)

SECRET = "ghp_supersecretvalue1234567890"


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def test_roundtrip_and_encryption_at_rest(_isolated_home):
    store = SecretStore(_isolated_home)
    store.set("github_token", SECRET)
    assert store.names() == ["GITHUB_TOKEN"]
    assert store.get("GITHUB_TOKEN") == SECRET
    assert store.snapshot() == {"GITHUB_TOKEN": SECRET}

    ciphertext = (_isolated_home / "secrets" / "store.json.enc").read_bytes()
    assert SECRET.encode() not in ciphertext
    assert (_isolated_home / "secrets" / "store.key").exists()
    assert store.delete("GITHUB_TOKEN") is True
    assert store.delete("GITHUB_TOKEN") is False
    assert store.names() == []


def test_names_are_normalized_and_validated():
    assert normalize_secret_name(" github_token ") == "GITHUB_TOKEN"
    for bad in ("", "bad-name", "1TOKEN", "HERMES_SECRET_TOKEN", "x" * 200):
        with pytest.raises(ValueError):
            normalize_secret_name(bad)


def test_set_rejects_empty_values_and_bad_names(_isolated_home):
    store = SecretStore(_isolated_home)
    with pytest.raises(ValueError):
        store.set("TOKEN", "")
    with pytest.raises(ValueError):
        store.set("bad-name", "value")


def test_store_is_profile_scoped(tmp_path, _isolated_home):
    other_home = tmp_path / "other"
    other_home.mkdir()
    SecretStore(_isolated_home).set("TOKEN", SECRET)
    assert SecretStore(other_home).names() == []
    assert SecretStore(other_home).get("TOKEN") is None


def test_missing_key_and_corrupt_store_fail_closed_without_values(_isolated_home, tmp_path):
    store = SecretStore(_isolated_home)
    store.set("TOKEN", SECRET)
    (_isolated_home / "secrets" / "store.key").unlink()
    with pytest.raises(SecretStoreError) as excinfo:
        store.get("TOKEN")
    assert SECRET not in str(excinfo.value)

    corrupt_home = tmp_path / "corrupt"
    corrupt_home.mkdir()
    corrupt = SecretStore(corrupt_home)
    corrupt.set("TOKEN", SECRET)
    (corrupt_home / "secrets" / "store.json.enc").write_bytes(b"not ciphertext")
    with pytest.raises(SecretStoreError) as excinfo:
        corrupt.get("TOKEN")
    assert SECRET not in str(excinfo.value)


def test_referenced_names_are_unique_and_ordered():
    text = "echo $HERMES_SECRET_B_TOKEN $HERMES_SECRET_A_TOKEN $HERMES_SECRET_B_TOKEN"
    assert referenced_secret_names(text) == ["B_TOKEN", "A_TOKEN"]
    assert referenced_secret_names("echo $HOME") == []


def test_resolve_secret_env_injects_only_referenced_values_and_redacts(_isolated_home):
    store = SecretStore(_isolated_home)
    store.set("GITHUB_TOKEN", SECRET)
    store.set("OTHER_TOKEN", "other-secret-value")

    assert resolve_secret_env("echo plain") == {}
    env = resolve_secret_env('curl -H "Authorization: Bearer $HERMES_SECRET_GITHUB_TOKEN"')
    assert env == {"HERMES_SECRET_GITHUB_TOKEN": SECRET}
    assert "HERMES_SECRET_OTHER_TOKEN" not in env
    assert redact_secret_source_values(f"token={SECRET}") == "token=«redacted:secret-source»"


def test_resolve_secret_env_registers_plain_word_values(_isolated_home):
    store = SecretStore(_isolated_home)
    store.set("PASSWORD", "mysecret")
    resolve_secret_env("echo $HERMES_SECRET_PASSWORD")
    assert redact_secret_source_values("value is mysecret") == "value is «redacted:secret-source»"


def test_resolve_secret_env_unknown_name_lists_available_without_values(_isolated_home):
    SecretStore(_isolated_home).set("GITHUB_TOKEN", SECRET)
    with pytest.raises(SecretStoreError) as excinfo:
        resolve_secret_env("echo $HERMES_SECRET_MISSING")
    message = str(excinfo.value)
    assert "MISSING" in message and "GITHUB_TOKEN" in message
    assert SECRET not in message


def test_resolve_secret_env_rejects_unsupported_terminal_backend(_isolated_home):
    SecretStore(_isolated_home).set("GITHUB_TOKEN", SECRET)
    assert resolve_secret_env("echo plain", env_type="ssh") == {}
    with pytest.raises(SecretStoreError) as excinfo:
        resolve_secret_env("echo $HERMES_SECRET_GITHUB_TOKEN", env_type="ssh")
    message = str(excinfo.value)
    assert "ssh" in message and "local or Docker" in message
    assert SECRET not in message


def test_terminal_tool_uses_secret_without_exposing_value(_isolated_home):
    from tools.terminal_tool import terminal_tool

    SecretStore(_isolated_home).set("GITHUB_TOKEN", SECRET)
    result = json.loads(terminal_tool('echo "value=$HERMES_SECRET_GITHUB_TOKEN"', force=True))
    assert result["exit_code"] == 0, result
    assert SECRET not in result["output"]
    assert "«redacted:secret-source»" in result["output"]

    matched = json.loads(terminal_tool(
        f'test "$HERMES_SECRET_GITHUB_TOKEN" = "{SECRET}" && echo matched', force=True))
    assert matched["exit_code"] == 0 and "matched" in matched["output"]

    absent = json.loads(terminal_tool("env | grep HERMES_SECRET || echo none", force=True))
    assert "none" in absent["output"]

    missing = json.loads(terminal_tool("echo $HERMES_SECRET_MISSING", force=True))
    assert missing["status"] == "error" and "MISSING" in missing["error"]


def test_execute_code_uses_secret_for_one_cell_and_restores_env(_isolated_home):
    from tools.code_execution_tool import execute_code

    SecretStore(_isolated_home).set("GITHUB_TOKEN", SECRET)
    printed = json.loads(execute_code("import os; print(os.environ['HERMES_SECRET_GITHUB_TOKEN'])"))
    assert printed["status"] == "success", printed
    assert SECRET not in printed["output"]
    assert "«redacted:secret-source»" in printed["output"]

    after = json.loads(execute_code(
        "import os; print([k for k in os.environ if k.startswith('HERMES_SECRET')])"))
    assert after["status"] == "success", after
    assert after["output"].strip() == "[]"


def test_secret_store_is_read_denied_and_write_protected(_isolated_home):
    store_dir = _isolated_home / "secrets"
    store_dir.mkdir()
    for name in ("store.json.enc", "store.key"):
        path = store_dir / name
        path.write_text("x", encoding="utf-8")
        assert get_read_block_error(str(path)) is not None
        assert is_write_denied(str(path)) is True


def test_cli_set_list_rm_never_prints_value(_isolated_home, monkeypatch, capsys):
    from hermes_cli.subcommands.secrets import build_secrets_parser

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    build_secrets_parser(sub)

    monkeypatch.setattr(sys, "stdin", io.StringIO(SECRET + "\n"))
    args = parser.parse_args(["secrets", "set", "github_token", "--stdin"])
    assert args.func(args) == 0
    out = capsys.readouterr().out
    assert "GITHUB_TOKEN" in out and SECRET not in out

    args = parser.parse_args(["secrets", "list"])
    assert args.func(args) == 0
    out = capsys.readouterr().out
    assert out.strip() == "GITHUB_TOKEN" and SECRET not in out

    args = parser.parse_args(["secrets", "rm", "github_token"])
    assert args.func(args) == 0
    assert SecretStore(_isolated_home).names() == []

    args = parser.parse_args(["secrets", "rm", "github_token"])
    assert args.func(args) == 1
