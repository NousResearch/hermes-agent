"""`hermes vault confirm`: manages ``vault.confirm_logins``, the sites whose saved logins need the user's
approval on every fill. Entries are normalized to origins, deduplicated, removable, and ``*`` covers every
login. `hermes vault grants` lists and revokes the grants an "Always" answer left."""

from __future__ import annotations

import argparse

import hermes_yaml as yaml
import pytest


@pytest.fixture
def hermes(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from hermes_cli.subcommands.vault import build_vault_parser

    parser = argparse.ArgumentParser(prog="hermes")
    build_vault_parser(parser.add_subparsers())

    def run(*argv):
        args = parser.parse_args(["vault", *argv])
        args.func(args)

    def saved():
        from hermes_cli.config import load_config

        return load_config().get("vault", {}).get("confirm_logins")

    yield run, saved, tmp_path


def test_no_args_on_a_fresh_config_says_nothing_needs_approval(hermes, capsys):
    run, saved, _ = hermes
    run("confirm")
    assert "No sites need approval" in capsys.readouterr().out
    assert not saved()


def test_add_normalizes_to_origins_and_dedupes(hermes, capsys):
    run, saved, _ = hermes
    run("confirm", "bank.example", "https://mail.example/inbox")
    run("confirm", "https://bank.example")  # same site again
    assert saved() == ["https://bank.example", "https://mail.example"]
    out = capsys.readouterr().out
    assert "https://bank.example" in out and "need your approval" in out


def test_remove_matches_bare_and_full_forms(hermes):
    run, saved, home = hermes
    (home / "config.yaml").write_text("vault:\n  confirm_logins: [bank.example, 'https://mail.example']\n")
    run("confirm", "--remove", "https://bank.example")  # stored by hand as a bare host
    assert saved() == ["https://mail.example"]
    run("confirm", "--remove", "mail.example")
    assert saved() == []


def test_star_means_every_login_and_can_be_removed(hermes, capsys):
    run, saved, _ = hermes
    run("confirm", "bank.example", "*")
    assert "Every saved login needs your approval" in capsys.readouterr().out
    run("confirm", "--remove", "*")
    assert saved() == ["https://bank.example"]


def test_an_unenforceable_existing_entry_is_a_clean_error(hermes, capsys):
    run, saved, home = hermes
    (home / "config.yaml").write_text("vault:\n  confirm_logins: '*'\n")
    run("confirm", "bank.example")
    assert "must be a list" in capsys.readouterr().out
    assert saved() == "*"  # left for the user to fix, never rewritten


def test_bad_site_is_a_clean_error_and_writes_nothing(hermes, capsys):
    run, saved, _ = hermes
    run("confirm", "https://")
    assert "Error" in capsys.readouterr().out
    assert not saved()


def test_grants_list_revoke_and_history(hermes, capsys):
    from agent.vault_login_approval import LoginGrants

    run, _, _ = hermes
    grants = LoginGrants()
    grants.grant("vault_1", "https://www.bank.example", "Bank", days=30)
    grants.grant("vault_2", "https://mail.example", "Mail", days=30)
    grants.audit("approved_always", handle="vault_1", origin="https://www.bank.example", label="Bank")

    run("grants")
    out = capsys.readouterr().out
    assert "Bank" in out and "https://mail.example" in out
    run("grants", "--revoke", "bank.example")
    assert "Revoked 1" in capsys.readouterr().out
    assert [g.handle for g in grants.active()] == ["vault_2"]
    run("grants", "--revoke-all")
    run("grants")
    assert "No active login grants" in capsys.readouterr().out
    run("grants", "--history", "5")
    assert "approved_always" in capsys.readouterr().out
