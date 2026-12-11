"""Unscoped ``${VAR}`` config refs for a served profile on a multi-profile host (#133044).

``hermes serve`` serves several profile homes from one process while ``os.environ`` keeps the
LAUNCH profile's credentials. An unscoped config load for a served profile must leave its refs
unexpanded (fail closed like ``get_secret``) instead of filling them with the launch values.
"""

import json

import agent.secret_scope as ss
import hermes_cli.config as cfg
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


def _served_home(monkeypatch, tmp_path):
    launch = tmp_path / ".hermes"
    served = launch / "profiles" / "b"
    served.mkdir(parents=True)
    doc = {"mcp_servers": {"slack": {"auth": {"client_secret": "${SLACK_MCP_CLIENT_SECRET}"}}}}
    (served / "config.yaml").write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("SLACK_MCP_CLIENT_SECRET", "launch-value")
    monkeypatch.setattr(ss, "_MULTIPLEX_ACTIVE", True)
    monkeypatch.setattr(ss, "_AUTO_PINNED_HOME", None)
    return served


def test_served_profile_load_config_never_takes_the_launch_value(monkeypatch, tmp_path):
    served = _served_home(monkeypatch, tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_DB", "launch-db")
    token = set_hermes_home_override(str(served))
    try:
        secret = cfg.load_config()["mcp_servers"]["slack"]["auth"]["client_secret"]
        kanban = cfg._expand_env_vars("${HERMES_KANBAN_DB}")
    finally:
        reset_hermes_home_override(token)
    assert secret == "${SLACK_MCP_CLIENT_SECRET}"
    assert kanban == "launch-db"  # process-global names still expand


def test_served_profile_load_config_takes_its_own_env_value(monkeypatch, tmp_path):
    """#141266: an override-only read (cron recovery, log routing) resolves the served profile's
    own ``.env`` value instead of warning it "is not set" or borrowing the launch value."""
    served = _served_home(monkeypatch, tmp_path)
    (served / ".env").write_text("SLACK_MCP_CLIENT_SECRET=served-value\n", encoding="utf-8")
    token = set_hermes_home_override(str(served))
    try:
        secret = cfg.load_config()["mcp_servers"]["slack"]["auth"]["client_secret"]
    finally:
        reset_hermes_home_override(token)
    assert secret == "served-value"


def test_launch_profile_and_scoped_reads_still_resolve(monkeypatch, tmp_path):
    served = _served_home(monkeypatch, tmp_path)
    # The launch profile's own unscoped read keeps os.environ.
    assert cfg._expand_env_vars("${SLACK_MCP_CLIENT_SECRET}") == "launch-value"
    token = set_hermes_home_override(str(served))
    scope = ss.set_secret_scope({"SLACK_MCP_CLIENT_SECRET": "served-value"}, profile_home=str(served))
    try:
        assert cfg._expand_env_vars("${env:SLACK_MCP_CLIENT_SECRET}") == "served-value"
    finally:
        ss.reset_secret_scope(scope)
        reset_hermes_home_override(token)
    # Without multiplexing the legacy environ read under a foreign override stands.
    monkeypatch.setattr(ss, "_MULTIPLEX_ACTIVE", False)
    token = set_hermes_home_override(str(served))
    try:
        assert cfg._expand_env_vars("${SLACK_MCP_CLIENT_SECRET}") == "launch-value"
    finally:
        reset_hermes_home_override(token)


def test_served_profile_config_read_builds_its_secret_scope_once(monkeypatch, tmp_path):
    """Ten distinct refs in one served-profile config read build that profile's secret scope once,
    on a cold load and on a cache hit alike, not once per reference."""
    served = _served_home(monkeypatch, tmp_path)
    names = [f"SERVED_REF_{i}" for i in range(10)]
    doc = {"mcp_servers": {n.lower(): {"auth": {"client_secret": f"${{{n}}}"}} for n in names}}
    (served / "config.yaml").write_text(json.dumps(doc), encoding="utf-8")
    (served / ".env").write_text("".join(f"{n}=v{i}\n" for i, n in enumerate(names)), encoding="utf-8")
    builds = []
    real_build = ss.build_profile_secret_scope
    monkeypatch.setattr(ss, "build_profile_secret_scope", lambda home, **kw: builds.append(home) or real_build(home, **kw))
    token = set_hermes_home_override(str(served))
    try:
        cold = cfg.load_config()
        cold_builds = len(builds)
        cfg.load_config()
        hit_builds = len(builds) - cold_builds
    finally:
        reset_hermes_home_override(token)
    assert [cold["mcp_servers"][n.lower()]["auth"]["client_secret"] for n in names] == [f"v{i}" for i in range(10)]
    assert (cold_builds, hit_builds) == (1, 1)
