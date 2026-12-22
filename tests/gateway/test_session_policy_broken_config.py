"""A session policy is never frozen from a config.yaml that could not be loaded.

Regression guard for #165098: a managed worker (desktop/gateway session, cron, Kanban, inbox,
hosted room, a2a) binds the config its owner froze at creation as its only config. If a broken or
unreadable config.yaml could freeze as ``{}``, every ``approvals.deny`` rule would read as absent
for the whole session. ``build_policy`` refuses instead, because it reads the profile's terminal
scope from the same file.
"""
import os

import pytest

DENY = 'approvals:\n  deny:\n    - "./scripts/deploy.sh*"\n'


@pytest.fixture
def config(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    path = home / "config.yaml"
    yield path
    path.chmod(0o600)


def _assert_refused(config):
    from gateway.run import _load_gateway_config
    from gateway.session_policy import build_policy
    from terminal_backends.terminal_scope import TerminalPolicyUnavailable
    with pytest.raises(TerminalPolicyUnavailable):
        build_policy({"source": "cli", "cwd": str(config.parent)}, _load_gateway_config(config))


def test_build_policy_refuses_a_config_that_does_not_parse(config):
    config.write_text(DENY + "model: [unclosed\n", encoding="utf-8")
    _assert_refused(config)


@pytest.mark.parametrize("root", ("- " + DENY.replace("\n  ", "\n    "), "just a string\n"))
def test_build_policy_refuses_a_config_whose_root_is_not_a_mapping(config, root):
    """It parses, but the loaders read it as ``{}``: the session would freeze no rules."""
    config.write_text(root, encoding="utf-8")
    _assert_refused(config)


@pytest.mark.parametrize("root", ("[]\n", "''\n", "false\n", "{}\n"))
def test_build_policy_accepts_an_empty_root(config, root):
    """Every loader reads an empty root as an empty config with nothing lost: no refusal."""
    from gateway.run import _load_gateway_config
    from gateway.session_policy import build_policy
    config.write_text(root, encoding="utf-8")
    build_policy({"source": "cli", "cwd": str(config.parent)}, _load_gateway_config(config))


def test_build_policy_freezes_unquoted_yaml_dates_as_iso_text(config):
    """YAML reads ``2026-01-01`` as a date, which JSON cannot hold; the session must still open."""
    import json

    from gateway.run import _load_gateway_config
    from gateway.session_policy import build_policy
    config.write_text("pricing_overrides:\n  - model: m\n    multiplier: 0.8\n    effective_from: 2026-01-01\n"
                      "    effective_until: 2027-01-01T08:00:00Z\n", encoding="utf-8")
    policy = build_policy({"source": "cli", "cwd": str(config.parent)}, _load_gateway_config(config))
    frozen = json.loads(policy.config_json)["pricing_overrides"][0]
    assert (frozen["effective_from"], frozen["effective_until"]) == ("2026-01-01", "2027-01-01T08:00:00+00:00")


@pytest.mark.platforms("posix")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a mode-000 file")
def test_build_policy_refuses_a_config_it_cannot_read(config):
    config.write_text(DENY, encoding="utf-8")
    config.chmod(0)
    _assert_refused(config)
