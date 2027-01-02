"""Tests for `hermes secrets bitwarden sync` honouring `override_existing`.

`--apply` must apply the configured policy, not force an override: a var the
dry-run reported as "skip (already set)" must still be set-valued after
`--apply`.  The 1Password backend already delegates `--apply` to the same
code path startup uses; the Bitwarden handler evaluates the policy inline.
"""
from __future__ import annotations

import argparse
import os
from unittest import mock

import pytest

from hermes_cli import secrets_cli as bw_cli


def _cfg(override_existing=...):
    bw = {
        "enabled": True,
        "access_token_env": "BWS_ACCESS_TOKEN",
        "project_id": "proj-1",
        "server_url": "",
    }
    if override_existing is not ...:
        bw["override_existing"] = override_existing
    return {"secrets": {"bitwarden": bw}}


@pytest.fixture
def sync_env(monkeypatch):
    """Config + fake backend + captured action table; yields (rows, secrets)."""
    state = {"rows": None, "secrets": {"EXISTING_VAR": "bw-value", "NEW_VAR": "fresh"}}
    fake_bw = mock.Mock()
    fake_bw.fetch_bitwarden_secrets.side_effect = lambda **kw: (state["secrets"], [])
    monkeypatch.setattr(bw_cli, "_load_bw", lambda: fake_bw)

    def _capture(console, headers, rows, warnings=()):
        state["rows"] = list(rows)

    monkeypatch.setattr(bw_cli, "print_table", _capture)
    monkeypatch.setenv("BWS_ACCESS_TOKEN", "0.token")
    return state


def _sync(apply: bool) -> int:
    return bw_cli.cmd_sync(argparse.Namespace(apply=apply))


def _action(state, key):
    return dict(state["rows"])[key]


def test_apply_e2e_through_cli_parser(sync_env, monkeypatch):
    """`sync --apply` through the real argparse tree honours override_existing."""
    monkeypatch.setattr(bw_cli, "load_config", lambda: _cfg(False))
    monkeypatch.setenv("EXISTING_VAR", "mine")
    monkeypatch.delenv("NEW_VAR", raising=False)
    parser = argparse.ArgumentParser()
    bw_cli.register_cli(parser)
    args = parser.parse_args(["sync", "--apply"])
    assert args.func(args) == 0
    assert os.environ["EXISTING_VAR"] == "mine"  # what the dry-run promised
    assert _action(sync_env, "EXISTING_VAR") == "[dim]skip (already set)[/dim]"
    assert os.environ["NEW_VAR"] == "fresh"


def test_fetch_status_respects_override(monkeypatch):
    monkeypatch.setenv("EXISTING_VAR", "mine")
    assert "will be overwritten" in bw_cli._fetch_status("EXISTING_VAR", "BWS_ACCESS_TOKEN", True)
    assert "will be kept" in bw_cli._fetch_status("EXISTING_VAR", "BWS_ACCESS_TOKEN", False)


@pytest.mark.parametrize("apply", [False, True])
def test_preserve_existing_wins_over_the_default_override_in_preview_and_apply(sync_env, monkeypatch, apply):
    """``secrets.preserve_existing`` keeps a local value even against ``override_existing`` (the
    startup rule): sync must neither advertise nor perform the replacement."""
    cfg = _cfg()
    cfg["secrets"]["preserve_existing"] = ["EXISTING_VAR"]
    monkeypatch.setattr(bw_cli, "load_config", lambda: cfg)
    monkeypatch.setenv("EXISTING_VAR", "mine")
    assert _sync(apply) == 0
    assert os.environ["EXISTING_VAR"] == "mine"
    assert _action(sync_env, "EXISTING_VAR") == "[dim]skip (already set)[/dim]"


def test_onepassword_environment_set_and_preview(monkeypatch, tmp_path, capsys):
    from agent.secret_sources import onepassword as op_src
    from hermes_cli import onepassword_secrets_cli as op_cli

    cfg = {"secrets": {"onepassword": {"enabled": True}}}
    monkeypatch.setattr(op_cli, "load_config", lambda: cfg)
    save = mock.Mock()
    monkeypatch.setattr(op_cli, "save_config", save)
    monkeypatch.delenv("APP_TOKEN", raising=False)
    for ref in ("environment:///--help/KEY", "environment:///id/", "environment:///id/KEY/extra"):
        assert op_cli.cmd_set(argparse.Namespace(env_var="APP_TOKEN", reference=ref)) == 1
    save.assert_not_called()

    ref = "environment:///abc123/KEY"
    assert op_cli.cmd_set(argparse.Namespace(env_var="APP_TOKEN", reference=f" {ref} ")) == 0
    save.assert_called_once_with(cfg)
    assert cfg["secrets"]["onepassword"]["env"] == {"APP_TOKEN": ref}
    monkeypatch.setattr(op_src, "find_op", lambda binary_path: tmp_path / "op")
    response = mock.Mock(returncode=0, stdout='{"name":"KEY","value":"mock-private","concealed":true}', stderr="")
    run = mock.Mock(return_value=response)
    monkeypatch.setattr(op_src.subprocess, "run", run)
    assert op_cli.cmd_sync(argparse.Namespace(apply=False)) == 0
    run.assert_called_once()
    cmd = run.call_args.args[0]
    assert cmd[1:7] == ["environment", "secret", "get", "KEY", "--environment", "abc123"]
    assert "--reveal" in cmd and "--format=json" in cmd and "list" not in cmd
    assert "APP_TOKEN" not in os.environ
    output = capsys.readouterr().out
    assert "would export" in output and "mock-private" not in output


@pytest.mark.parametrize("reference", ["op://V/I/F", "environment:///abc123/KEY"])
@pytest.mark.parametrize("kept_by", ["preserve_existing", "override_existing"])
@pytest.mark.parametrize("apply", [False, True])
def test_onepassword_sync_honours_preserve_existing_in_preview_and_apply(monkeypatch, apply, kept_by, reference):
    """The same startup rule binds ``hermes secrets onepassword sync``: a kept name is neither
    advertised as an override nor replaced, and neither the preview nor --apply resolves it,
    so a missing ``op`` fails neither."""
    from agent.secret_sources import onepassword as op_src
    from hermes_cli import onepassword_secrets_cli as op_cli
    op_cfg = {"enabled": True, "env": {"EXISTING_VAR": reference}}
    cfg = {"secrets": {"onepassword": op_cfg}}
    if kept_by == "preserve_existing":
        cfg["secrets"]["preserve_existing"] = ["EXISTING_VAR"]
    else:
        op_cfg["override_existing"] = False
    monkeypatch.setattr(op_cli, "load_config", lambda: cfg)
    monkeypatch.setenv("EXISTING_VAR", "mine")
    monkeypatch.setattr(op_src, "find_op", lambda binary_path="": None)  # no op installed
    monkeypatch.setattr(op_src.subprocess, "run", mock.Mock(side_effect=AssertionError("op must not run")))
    rows = {}
    monkeypatch.setattr(op_cli, "print_table", lambda console, headers, r, warnings=(): rows.update(r))
    assert op_cli.cmd_sync(argparse.Namespace(apply=apply)) == 0
    assert os.environ["EXISTING_VAR"] == "mine"
    assert "skip" in rows["EXISTING_VAR"]

