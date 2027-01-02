"""An error a vault CLI prints never shows the credentials Hermes handed that CLI.

Startup prints these messages and ``hermes secrets`` shows them, so a ``bws`` / ``op`` that quotes
its own token back would put it in terminals and service logs. Each test runs a real child."""

import os
import sys

import pytest
from rich.console import Console

from agent.secret_sources import bitwarden as bw, onepassword as op
from agent.secret_sources.base import ErrorKind
from agent.secret_sources.cli_errors import mask_cli_auth
from hermes_cli import onepassword_secrets_cli as op_cli, secrets_cli as bw_cli

BWS_TOKEN = "0.00000000-fake.tokTEST1234567890:abcdef=="
OP_TOKEN = "ops_tokTEST_0123456789"
OP_SESSION = "sessTEST987654321"
OP_CONNECT = "connectTEST987654321"
PROJECT = "11111111-1111-1111-1111-111111111111"
# How the CLI writes the token: as is, coloured, or with a complete control sequence inside it.
SPELLINGS = {
    "plain": "{t}", "coloured": "\x1b[31m{t}\x1b[0m", "split": "{a}\x1b[0m\x1b[1m{b}",
    "charset": "{a}\x1b(B\x1b[m{b}", "csi-8bit": "{a}\x9b0m{b}", "osc-8bit": "{a}\x9d0;title\x9c{b}",
    "dcs": "{a}\x1bP1$r0m\x1b\\{b}", "dcs-8bit": "{a}\x901$r0m\x9c{b}",
    "double-esc": "{a}\x1b\x1b[31m{b}", "osc-in-dcs": "{a}\x1bPfoo\x1b]bar\x1b\\{b}",
    "csi-in-osc": "{a}\x1b]0;foo\x1b[31mbar\x1b\\{b}",
    "short": "{a}\x1b7{b}", "osc-8bit-accent": "{a}\x9d0;caf\u00e9\x9c{b}", "8bit-pair": "{a}\x9d0;t\x9c\x9b0m{b}",
}

pytestmark = pytest.mark.platforms("linux", "macos")  # the stand-in CLI is a shebang script


def _cli(tmp_path, name, names, spelling, *, before="", after=""):
    """A stand-in CLI that fails and quotes the credentials it finds in its own environment."""
    script = tmp_path / name
    script.write_text(
        f"#!{sys.executable}\nimport os, sys\n"
        f"shown = [({SPELLINGS[spelling]!r}).format(t=v, a=v[:9], b=v[9:]) for v in map(os.environ.get, {names!r}) if v]\n"
        f"sys.stderr.reconfigure(encoding='utf-8')\n"
        f"sys.stderr.write({before!r} + ' '.join(shown) + {after!r} + '\\n')\nsys.exit(1)\n", encoding="utf-8")
    script.chmod(0o755)
    return script


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_bws_fetch_error_masks_the_access_token(monkeypatch, tmp_path, spelling):
    monkeypatch.setenv("BWS_ACCESS_TOKEN", BWS_TOKEN)
    bws = _cli(tmp_path, "bws", ["BWS_ACCESS_TOKEN"], spelling, before="Error:\n   0: bad token ", after=" [401 Unauthorized]")
    monkeypatch.setattr(bw, "find_bws", lambda **_: bws)
    result = bw.BitwardenSource().fetch({"enabled": True, "project_id": PROJECT}, tmp_path)
    assert "bad token *** [401 Unauthorized]" in result.error
    assert result.error_kind is ErrorKind.AUTH_FAILED


def test_token_cut_by_the_display_limit_is_masked(monkeypatch, tmp_path):
    monkeypatch.setenv("BWS_ACCESS_TOKEN", BWS_TOKEN)
    bws = _cli(tmp_path, "bws", ["BWS_ACCESS_TOKEN"], "plain", before="x" * 180)
    with pytest.raises(bw.BwsCommandError) as caught:
        bw.fetch_bitwarden_secrets(access_token=BWS_TOKEN, project_id=PROJECT, binary=bws, use_cache=False)
    assert BWS_TOKEN[:9] not in str(caught.value) + caught.value.detail


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_bws_project_list_error_masks_the_access_token(tmp_path, spelling, capsys):
    bws = _cli(tmp_path, "bws", ["BWS_ACCESS_TOKEN"], spelling, before="invalid_client ")
    assert bw_cli._list_projects(bws, BWS_TOKEN, Console(width=300)) is None
    out = capsys.readouterr().out
    assert "invalid_client ***" in out
    assert "different Bitwarden region" in out  # the follow-up hint still reads the message


@pytest.fixture
def op_env(monkeypatch):
    monkeypatch.setenv("OP_SERVICE_ACCOUNT_TOKEN", OP_TOKEN)
    monkeypatch.setenv("OP_SESSION_demo", OP_SESSION)
    monkeypatch.setenv("OP_CONNECT_TOKEN", OP_CONNECT)
    return ["OP_SERVICE_ACCOUNT_TOKEN", "OP_SESSION_demo", "OP_CONNECT_TOKEN"]


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_op_read_error_masks_every_credential(op_env, tmp_path, spelling):
    binary = _cli(tmp_path, "op", op_env, spelling, before="[ERROR] ")
    _, warnings = op.fetch_onepassword_secrets(references={"FOO_KEY": "op://v/i/f"}, binary=binary, use_cache=False)
    assert warnings == ["op read failed for 'op://v/i/f': [ERROR] *** *** ***"]


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_op_whoami_error_masks_every_credential(op_env, tmp_path, spelling):
    binary = _cli(tmp_path, "op", op_env, spelling, before="[ERROR] ")
    assert op_cli._probe_whoami(binary, "").detail == "[ERROR] *** *** ***"
    # A candidate token replaces the ambient one, and the probe leaves the Connect token out.
    assert op_cli._probe_whoami(binary, "", token_value="ops_candidate_0123").detail == "[ERROR] *** ***"


@pytest.mark.parametrize("start", ["\x1b]", "\x9d"])
def test_op_errors_drop_an_unterminated_title_sequence_inside_a_token(monkeypatch, tmp_path, start):
    monkeypatch.setenv("OP_SERVICE_ACCOUNT_TOKEN", OP_TOKEN)
    monkeypatch.setitem(SPELLINGS, "cut-osc", "{a}" + start + "0;{b}")
    binary = _cli(tmp_path, "op", ["OP_SERVICE_ACCOUNT_TOKEN"], "cut-osc")
    _, warnings = op.fetch_onepassword_secrets(references={"FOO_KEY": "op://v/i/f"}, binary=binary, use_cache=False)
    for shown in (warnings[0], op_cli._probe_whoami(binary, "").detail):
        assert OP_TOKEN[:9] in shown and OP_TOKEN[9:] not in shown


# A lone sequence start, or the tail of a character encoded twice (a closing quote, a sharp s).
@pytest.mark.parametrize("stray", ["\x9d\n", "\x1b]\n", "\x90\n", "\x1bP\n", "\u00e2\x80\x9d\n", "\u00e2\x80\x9d ", "\u00c3\x9f "])
def test_a_stray_control_keeps_the_cause_after_it(monkeypatch, tmp_path, stray):
    monkeypatch.setenv("BWS_ACCESS_TOKEN", BWS_TOKEN)
    monkeypatch.setenv("OP_SERVICE_ACCOUNT_TOKEN", OP_TOKEN)
    after = stray + "[401 Unauthorized] invalid_client\x1b\\"  # a later terminator must not claim the cause
    bws = _cli(tmp_path, "bws", ["BWS_ACCESS_TOKEN"], "plain", before="Error:\n   0: bad body ", after=after)
    monkeypatch.setattr(bw, "find_bws", lambda **_: bws)
    result = bw.BitwardenSource().fetch({"enabled": True, "project_id": PROJECT}, tmp_path)
    assert result.error_kind is ErrorKind.AUTH_FAILED
    console = Console(width=300, record=True)
    assert bw_cli._list_projects(bws, BWS_TOKEN, console) is None
    binary = _cli(tmp_path, "op", ["OP_SERVICE_ACCOUNT_TOKEN"], "plain", after=after)
    _, warnings = op.fetch_onepassword_secrets(references={"FOO_KEY": "op://v/i/f"}, binary=binary, use_cache=False)
    for shown in (result.error, console.export_text(), warnings[0], op_cli._probe_whoami(binary, "").detail):
        assert "***" in shown and "[401 Unauthorized]" in shown


def test_only_credentials_are_masked():
    env = {"PATH": os.defpath, "BWS_ACCESS_TOKEN": "error", "OP_SESSION_a": "", "OP_ACCOUNT": "my-account-name"}
    text = f"error for my-account-name\n\tin {os.defpath}"
    assert mask_cli_auth(text, env) == text  # a too-short token would only blank out ordinary words
