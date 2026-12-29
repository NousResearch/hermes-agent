"""A profile gate is a PLATFORM prefix plus a gate-shaped suffix; an operator's own variable that
merely contains ``_ALLOWED_`` is script data and must survive the routed-child strip (#119539)."""

import os

from terminal_backends.local import build_subprocess_env, strip_launch_profile_env
from terminal_backends.local_env_policy import is_profile_gate_env


def test_operator_allowlist_shaped_vars_are_not_gates_but_platform_gates_are():
    # Same suffix shape on both sides — only the owner prefix decides.
    assert not is_profile_gate_env("DEMO_ALLOWED_SENDER")
    assert not is_profile_gate_env("ACCESS_ALLOWED_CALLBACK_ACE_TYPE")
    assert not is_profile_gate_env("HERMES_MEDIA_ALLOW_DIRS")
    for gate in ("DISCORD_ALLOWED_CHANNELS", "TELEGRAM_GROUP_ALLOWED_CHATS", "GATEWAY_ALLOW_ALL_USERS",
                 "WHATSAPP_GROUP_ALLOW_FROM", "QQ_GROUP_ALLOWED_USERS", "IRC_ALLOW_ALL_USERS"):
        assert is_profile_gate_env(gate), gate


def test_routed_no_agent_script_env_keeps_operator_allowlist_and_drops_platform_gate(tmp_path, monkeypatch):
    """The cron ``no_agent`` spawn seam: a child built for ANOTHER profile drops Hermes gates but
    keeps the operator's script data, whatever its name looks like."""
    from agent.secret_scope import build_profile_secret_scope, reset_secret_scope, set_secret_scope
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    launch = tmp_path / ".hermes"
    other = launch / "profiles" / "other"
    other.mkdir(parents=True)
    (other / ".env").write_text("OTHER_MARKER=1\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("DEMO_ALLOWED_SENDER", "someone@example.com")
    monkeypatch.setenv("DISCORD_ALLOWED_CHANNELS", "111")

    ht = set_hermes_home_override(str(other))
    st = set_secret_scope(build_profile_secret_scope(other), profile_home=str(other))
    try:
        env = build_subprocess_env(strip_launch_profile=True)
    finally:
        reset_secret_scope(st)
        reset_hermes_home_override(ht)
    assert env.get("DEMO_ALLOWED_SENDER") == "someone@example.com"
    assert "DISCORD_ALLOWED_CHANNELS" not in env
    assert os.environ["DISCORD_ALLOWED_CHANNELS"] == "111"  # the strip never mutates the process env


def test_routed_child_gets_no_credential_the_launch_profiles_config_names(tmp_path, monkeypatch):
    """A custom endpoint's key lives under a name only that profile's config.yaml knows. Supplied by
    the launch environment (a unit file, a container), it is in ``os.environ`` for every profile the
    process serves, and the scrub asks the BOUND profile's config which names are credentials."""
    from agent.secret_scope import build_profile_secret_scope, reset_secret_scope, set_secret_scope
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from terminal_backends.local import served_profile_child_env

    launch = tmp_path / ".hermes"
    other = launch / "profiles" / "other"
    other.mkdir(parents=True)
    (launch / "config.yaml").write_text(
        "model:\n  provider: custom\n  base_url: http://127.0.0.1:9/v1\n  api_key: ${CORP_GATEWAY_CRED}\n"
        "providers:\n  corp:\n    api_key_env: CORP_PROVIDER_CRED\n", encoding="utf-8")
    (other / "config.yaml").write_text("model:\n  provider: custom\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("CORP_GATEWAY_CRED", "launch-gateway")
    monkeypatch.setenv("CORP_PROVIDER_CRED", "launch-provider")
    monkeypatch.setenv("OPERATOR_SCRIPT_DATA", "kept")

    ht = set_hermes_home_override(str(other))
    st = set_secret_scope(build_profile_secret_scope(other), profile_home=str(other))
    try:
        built = build_subprocess_env(strip_launch_profile=True)
        served = served_profile_child_env(target_home=other, inherit_credentials=True)
    finally:
        reset_secret_scope(st)
        reset_hermes_home_override(ht)

    for env in (built, served):
        assert "CORP_GATEWAY_CRED" not in env and "CORP_PROVIDER_CRED" not in env
        assert env.get("OPERATOR_SCRIPT_DATA") == "kept"


def _two_homes(tmp_path, monkeypatch, launch_config, other_config):
    launch = tmp_path / ".hermes"
    other = launch / "profiles" / "other"
    other.mkdir(parents=True)
    (launch / "config.yaml").write_text(launch_config, encoding="utf-8")
    (other / "config.yaml").write_text(other_config, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    return other


def test_numbered_launch_credential_goes_and_process_wide_names_stay(tmp_path, monkeypatch):
    """The credential pool rotates ``<NAME>_2`` with ``<NAME>``; a credential field that builds a path
    from ``${HOME}`` or ``${USER}`` does not make those names credentials."""
    other = _two_homes(tmp_path, monkeypatch,
                       "model:\n  provider: custom\n  api_key: ${CORP_GATEWAY_CRED}\n"
                       "platforms:\n  demo:\n    signing_key: ${HOME}/keys/${USER}.pem\n", "model: {}\n")
    monkeypatch.setenv("CORP_GATEWAY_CRED_2", "launch-second")
    env = strip_launch_profile_env({**os.environ, "HOME": "/home/me", "USER": "me"}, other)
    assert "CORP_GATEWAY_CRED_2" not in env
    assert (env["HOME"], env["USER"]) == ("/home/me", "me")


def test_restarted_sibling_gateway_keeps_what_the_shell_exported(tmp_path, monkeypatch):
    """An update restarts a sibling's gateway from the user's shell, whose exported key may be the
    only copy: the gateway gets it also when the launch config names it and the sibling uses it
    outside a credential field. Any other child for that profile keeps only what both declare."""
    from hermes_cli.gateway_restart_env import profile_gateway_restart_env

    shared = "  shared:\n    api_key_env: SHARED_CORP_CRED\n"
    other = _two_homes(tmp_path, monkeypatch,
                       "providers:\n" + shared + "  std:\n    api_key_env: GROQ_API_KEY\n"
                       "  corp:\n    api_key_env: CORP_PROVIDER_CRED\n",
                       "providers:\n" + shared + "  second:\n    api_key_env: CORP_PROVIDER_CRED_2\n")
    needed = ("SHARED_CORP_CRED", "SHARED_CORP_CRED_2", "GROQ_API_KEY", "CORP_PROVIDER_CRED_2")
    for name in (*needed, "CORP_PROVIDER_CRED"):
        monkeypatch.setenv(name, "from-shell")
    restarted = profile_gateway_restart_env(str(other))
    assert {name for name in (*needed, "CORP_PROVIDER_CRED") if restarted.get(name) != "from-shell"} == set()
    env = strip_launch_profile_env(dict(os.environ), other)  # the rule is back once the restart env is built
    assert {name for name in needed if env.get(name) == "from-shell"} == set(needed)
    assert "CORP_PROVIDER_CRED" not in env
