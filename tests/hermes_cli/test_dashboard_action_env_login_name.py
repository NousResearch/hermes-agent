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
