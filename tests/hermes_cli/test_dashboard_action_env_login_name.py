"""A dashboard gateway action for its own named profile keeps the launch dashboard login's username.

The named-profile branch of ``_profile_action_environment`` starts from the Tier-1 scrub, which
strips ``HERMES_DASHBOARD_BASIC_AUTH_USERNAME``. A ``hermes -p work dashboard`` (or a pooled
``serve``) restarting its own hand-started gateway passes that env to the child that starts the
replacement, so a name only the launch env held (``password_hash`` in config.yaml) must survive
there, as ``gateway_child_env`` keeps it. Another profile's gateway never gets it.
"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.mark.parametrize(("launch", "action", "expected"), [
    ("work", ["-p", "work", "gateway", "restart"], "operator"),
    ("work", ["-p", "work", "gateway", "start"], "operator"),
    (None, ["-p", "work", "gateway", "restart"], None),  # the root dashboard acting for a routed profile
    ("work", ["-p", "work", "skills", "list"], None),  # not a gateway action
])
def test_dashboard_gateway_action_keeps_the_login_name_for_its_own_profile_only(
        tmp_path, monkeypatch, launch, action, expected):
    root = tmp_path / "hermes"
    work = root / "profiles" / "work"
    work.mkdir(parents=True)
    (work / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(work if launch else root))
    monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_USERNAME", "operator")
    import hermes_constants
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)

    from hermes_cli.web_server_gateway import _profile_action_environment

    env = _profile_action_environment(action)
    assert env["HERMES_HOME"] == str(work)
    assert env.get("HERMES_DASHBOARD_BASIC_AUTH_USERNAME") == expected


@pytest.mark.parametrize(("action", "expected"), [
    (["-p", "work", "gateway", "restart"], "operator"),
    (["-p", "other", "gateway", "restart"], None),
])
def test_a_pooled_backend_serving_another_profile_keeps_it_for_the_launch_profile_only(
        tmp_path, monkeypatch, action, expected):
    """A pooled ``--profile work serve`` binds the served profile as a scope override while the
    process env stays work's: the launch profile, not the override, decides who gets the name."""
    import hermes_constants
    import hermes_scope

    root = tmp_path / "hermes"
    for name in ("work", "other"):
        (root / "profiles" / name).mkdir(parents=True)
        (root / "profiles" / name / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "work"))
    monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_USERNAME", "operator")
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)

    from hermes_cli.web_server_gateway import _profile_action_environment

    token = hermes_scope.push_state(home=str(root / "profiles" / "other"))
    try:
        env = _profile_action_environment(action)
    finally:
        hermes_scope.pop_state(token)
    assert env["HERMES_HOME"] == str(root / "profiles" / action[1])
    assert env.get("HERMES_DASHBOARD_BASIC_AUTH_USERNAME") == expected


@pytest.mark.parametrize(("action", "expected"), [
    (["-p", "other", "gateway", "restart"], "from-shell"),
    (["-p", "other", "skills", "list"], None),
])
def test_a_gateway_started_for_the_served_profile_keeps_what_only_the_shell_exported(
        tmp_path, monkeypatch, action, expected):
    """A key the launch config names may exist only in the launching shell, and the served profile may
    use it outside a credential field: its gateway keeps it, any other action's child does not."""
    import hermes_constants
    import hermes_scope

    root = tmp_path / "hermes"
    for name, config in (("work", "providers:\n  corp:\n    api_key_env: CORP_CRED\n"), ("other", "{}\n")):
        (root / "profiles" / name).mkdir(parents=True)
        (root / "profiles" / name / "config.yaml").write_text(config, encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "work"))
    monkeypatch.setenv("CORP_CRED", "from-shell")
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)

    from hermes_cli.web_server_gateway import _profile_action_environment

    token = hermes_scope.push_state(home=str(root / "profiles" / "other"))
    try:
        env = _profile_action_environment(action)
    finally:
        hermes_scope.pop_state(token)
    assert env.get("CORP_CRED") == expected
