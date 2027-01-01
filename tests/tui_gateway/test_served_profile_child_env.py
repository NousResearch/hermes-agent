"""A child spawned FOR a served profile carries that profile's env, never the launch profile's.

Under ``gateway.multiplex_profiles`` one process serves several profiles and ``os.environ`` holds the
LAUNCH profile's ``.env``. Every ``hermes -p X`` / helper child (slash worker, relay delivery, A2A
forward, ``key_cmd`` helper, browser driver) must start from X's env: X's home pinned, X's own
secrets, and none of the launch profile's residue. The same build reaches every site through
``served_profile_child_env``; the slash worker is spawned through its production class here.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agent.secret_scope import set_multiplex_active
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

_PROBE = ("import json,os;print(json.dumps({k:os.environ.get(k) for k in "
          "('HERMES_HOME','A_MARKER','B_MARKER','TERMINAL_ENV','HERMES_MODEL','FIRECRAWL_API_KEY',"
          "'BROWSER_USE_API_KEY')}))")


@pytest.fixture
def mux_homes(tmp_path, monkeypatch):
    """Launch home A (its .env mirrored into os.environ, as the multiplexer loads it) and served home B."""
    a = tmp_path / ".hermes"
    b = a / "profiles" / "b"
    b.mkdir(parents=True)
    (a / ".env").write_text("A_MARKER=a\nHERMES_MODEL=a-model\nTERMINAL_ENV=docker\nFIRECRAWL_API_KEY=a-fc\n"
                            "BROWSER_USE_API_KEY=a-bu\n", encoding="utf-8")
    (b / ".env").write_text("B_MARKER=b\nFIRECRAWL_API_KEY=b-fc\nBROWSER_USE_API_KEY=b-bu\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(a))
    for key, val in (("A_MARKER", "a"), ("HERMES_MODEL", "a-model"), ("TERMINAL_ENV", "docker"),
                     ("FIRECRAWL_API_KEY", "a-fc"), ("BROWSER_USE_API_KEY", "a-bu")):
        monkeypatch.setenv(key, val)
    monkeypatch.delenv("B_MARKER", raising=False)
    set_multiplex_active(True)
    try:
        yield a, b
    finally:
        set_multiplex_active(False)


def _child_view(env: dict) -> dict:
    out = subprocess.run([sys.executable, "-c", _PROBE], env=env, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    return json.loads(out.stdout.strip().splitlines()[-1])


def _assert_is_b_env(seen: dict, b: Path, *, with_secrets: bool):
    assert seen["HERMES_HOME"] == str(b)
    assert seen["A_MARKER"] is None and seen["TERMINAL_ENV"] is None and seen["HERMES_MODEL"] is None
    assert seen["B_MARKER"] == ("b" if with_secrets else None)


def test_slash_worker_child_runs_in_the_served_profiles_env(mux_homes, monkeypatch):
    """The real ``_SlashWorker`` spawn, observed from INSIDE the child: B's home and secrets, no A residue."""
    from tui_gateway import server

    a, b = mux_homes
    captured = {}

    class _Popen:
        def __init__(self, argv, **kw):
            captured["env"] = kw["env"]
            self.stdout = self.stderr = iter(())
            self.stdin = None

        def poll(self):
            return 0

    with monkeypatch.context() as m:  # restored before the probe child spawns through the real Popen
        m.setattr(server, "spawn_owned", lambda argv, purpose, **kw: _Popen(argv, **kw))
        token = set_hermes_home_override(str(b))
        try:
            server._SlashWorker("sess", "", profile_home=str(b))
        finally:
            reset_hermes_home_override(token)
        served_env = captured["env"]
        # Outside multiplex the launch profile's own worker keeps its env untouched.
        set_multiplex_active(False)
        server._SlashWorker("sess", "", profile_home=None)
        assert captured["env"]["A_MARKER"] == "a" and captured["env"]["HERMES_HOME"] == str(a)
    _assert_is_b_env(_child_view(served_env), b, with_secrets=True)


def test_launch_profile_worker_spawns_with_own_home_after_multiplex_flip(mux_homes, monkeypatch):
    """After ``set_multiplex_active`` (first foreign-profile request), the launch profile's own worker
    must still spawn under ITS home — ``served_profile_child_env(target_home=None, inherit_credentials=True)``
    raises ``UnscopedSecretError`` by design once multiplexing is on, so the spawn site must pass the
    launch home explicitly when no served home is set (regression for #115427)."""
    from tui_gateway import server

    a, _b = mux_homes
    monkeypatch.setattr(server, "_hermes_home", str(a))  # launch profile home, captured at import
    captured = {}

    class _Popen:
        def __init__(self, argv, **kw):
            captured["env"] = kw["env"]
            self.stdout = self.stderr = iter(())
            self.stdin = None

        def poll(self):
            return 0

    with monkeypatch.context() as m:
        m.setattr(server, "spawn_owned", lambda argv, purpose, **kw: _Popen(argv, **kw))
        # Multiplex is already active (mux_homes fixture). profile_home=None = launch-profile session.
        server._SlashWorker("sess", "", profile_home=None)
    # No UnscopedSecretError: the worker is launched under the launch profile's own home, not routed.
    env = captured["env"]
    assert env["HERMES_HOME"] == str(a)
    assert env["A_MARKER"] == "a"  # launch residual retained (target is not a routed/foreign home)


def test_helper_children_resolve_secrets_through_the_served_profile(mux_homes):
    """``key_cmd`` helpers and the browser driver spawned during B's turn see B's key, never A's."""
    from agent.command_token_source import _mint
    from gateway.run import _profile_runtime_scope
    from browser.session import build_browser_env
    from tools.browser_use_cli import _base_subprocess_env

    _a, b = mux_homes
    helper = (f"{sys.executable} -c \"import os;print(os.environ.get('B_MARKER','-')+'|'"
              f"+os.environ.get('A_MARKER','-')+'|'+os.environ.get('HERMES_HOME',''))\"")
    with _profile_runtime_scope(b, hydrate_secrets=False):
        token, _ttl = _mint(helper, "b-provider")
        browser_env = build_browser_env()
        harness_env = _base_subprocess_env()
    assert token == f"b|-|{b}"
    seen = _child_view(browser_env)
    _assert_is_b_env(seen, b, with_secrets=False)  # provider tier stays scrubbed for the browser
    assert seen["FIRECRAWL_API_KEY"] is None and seen["BROWSER_USE_API_KEY"] is None  # no provider keys
    # The browser_exec harness child carries its own credential: B's, never the launch profile's.
    seen = _child_view(harness_env)
    _assert_is_b_env(seen, b, with_secrets=False)
    assert seen["BROWSER_USE_API_KEY"] == "b-bu" and seen["FIRECRAWL_API_KEY"] is None


def test_model_driving_children_carry_the_served_profiles_provider_key(mux_homes, monkeypatch):
    """An ACP agent and ``codex app-server`` started during B's turn drive a model with B's key, never the
    launch profile's; B's own bot token stays stripped like any Tier-1 secret."""
    import agent.transports.codex_app_server as codex
    from agent.acp_client import _build_subprocess_env
    from gateway.run import _profile_runtime_scope
    _a, b = mux_homes
    with (b / ".env").open("a", encoding="utf-8") as f:
        f.write("TELEGRAM_BOT_TOKEN=b-bot\n")
    captured = {}

    def _capture(key):
        def _stop(*_args, env=None, **_kw):
            captured[key] = env
            raise RuntimeError("captured")
        return _stop

    monkeypatch.setattr(codex.subprocess, "Popen", _capture("codex"))
    with _profile_runtime_scope(b, hydrate_secrets=False):
        captured["acp"] = _build_subprocess_env()
        with pytest.raises(RuntimeError, match="captured"):
            codex.CodexAppServerClient()
    for key in ("acp", "codex"):
        env = captured[key]
        assert (env.get("FIRECRAWL_API_KEY"), env.get("B_MARKER")) == ("b-fc", "b"), key
        assert env.get("A_MARKER") is None and env.get("TELEGRAM_BOT_TOKEN") is None, key


def test_a_dashboard_chat_for_another_profile_starts_with_none_of_the_launch_profiles_residue(mux_homes, monkeypatch):
    # The chat is Hermes for that profile: it loads the profile's own .env and sources itself. A passthrough
    # name a skill registered must not make it read a secret while no profile scope is bound.
    import hermes_cli.main_tui_launch as tui_launch
    import hermes_cli.web_server_profiles as web_profiles
    from hermes_cli.web_server_chat import _resolve_chat_argv
    from hermes_constants import get_scratch_dir
    from terminal_backends.env_passthrough import clear_env_passthrough, register_env_passthrough

    a, b = mux_homes
    monkeypatch.setattr(tui_launch, "_make_tui_argv", lambda *_a, **_k: (["node"], str(a)))
    monkeypatch.setattr(web_profiles, "_resolve_profile_dir", lambda _name: b)
    with (a / ".env").open("a", encoding="utf-8") as f:
        f.write("MY_PRIVATE=a-private\nTERMINAL_CUSTOM_SECRET=a-terminal\nTERMINAL_DOCKER_ENV={\"K\": \"a-key\"}\n")
    monkeypatch.setenv("MY_PRIVATE", "a-private")
    monkeypatch.setenv("TERMINAL_CUSTOM_SECRET", "a-terminal")
    monkeypatch.setenv("TERMINAL_DOCKER_ENV", '{"K": "a-key"}')
    monkeypatch.setenv("TERMINAL_SSH_USER", "operator-user")
    for home in (a, b):  # profile home mode: HOME is the profile's own home dir
        (home / "home").mkdir(exist_ok=True)
        (home / "config.yaml").write_text("terminal:\n  home_mode: profile\n", encoding="utf-8")
    launch_scratch = str(get_scratch_dir(a))
    for name in ("TMPDIR", "HERMES_SCRATCH_DIR"):  # what Hermes exports for the launch home
        monkeypatch.setenv(name, launch_scratch)
    for name in ("TMP", "TEMP"):
        monkeypatch.delenv(name, raising=False)
    register_env_passthrough(["THIRD_PARTY_CUSTOM"])
    try:
        _argv, _cwd, env = _resolve_chat_argv(profile="b")
    finally:
        clear_env_passthrough()

    assert env["HERMES_HOME"] == str(b) and env.get("TERMINAL_SSH_USER") == "operator-user"
    assert [env.get(n) for n in ("FIRECRAWL_API_KEY", "MY_PRIVATE", "A_MARKER", "HERMES_MODEL",
                                 "TERMINAL_CUSTOM_SECRET")] == [None] * 5
    assert "a-key" not in env.get("TERMINAL_DOCKER_ENV", "")  # B's own bridged value, if any
    assert env["TMPDIR"] == str(get_scratch_dir(b)) != launch_scratch
    assert env["HOME"] == str(b / "home")


@pytest.mark.parametrize("bound", [False, True])
def test_a_model_driving_child_of_the_launch_profile_keeps_its_keys_and_no_vault_token(tmp_path, monkeypatch, bound):
    # The launch profile's own child, unscoped or in its own bound scope: process-env keys (systemd,
    # op run) still flow, the 1Password bootstrap token does not (the overlay path restores it).
    from agent.secret_scope import reset_secret_scope, set_secret_scope
    from terminal_backends.local import served_model_cli_env

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "from-systemd")
    monkeypatch.setenv("OP_SERVICE_ACCOUNT_TOKEN", "ops-token")
    token = set_secret_scope({"OPENAI_API_KEY": "from-systemd"}) if bound else None
    try:
        env = served_model_cli_env()
    finally:
        if token is not None:
            reset_secret_scope(token)

    assert (env.get("OPENAI_API_KEY"), env.get("OP_SERVICE_ACCOUNT_TOKEN")) == ("from-systemd", None)


def test_an_unscoped_model_driving_child_under_multiplex_is_the_launch_profiles(mux_homes):
    # No override and no scope: nothing names another profile, so it starts as before instead of raising.
    from terminal_backends.local import served_model_cli_env

    assert served_model_cli_env().get("FIRECRAWL_API_KEY") == "a-fc"


@pytest.mark.parametrize("override", [False, True])
def test_a_scope_stamped_for_another_profile_names_the_home_and_its_scrub_policy(mux_homes, override):
    # B renames its vault token: B's policy, not the launch profile's, decides what is Tier-1.
    from agent.secret_scope import build_profile_secret_scope, reset_secret_scope, set_secret_scope
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from terminal_backends.local import served_model_cli_env

    _a, b = mux_homes
    (b / "config.yaml").write_text("secrets:\n  onepassword:\n    service_account_token_env: CUSTOM_VAULT_TOKEN\n",
                                   encoding="utf-8")
    with (b / ".env").open("a", encoding="utf-8") as f:
        f.write("CUSTOM_VAULT_TOKEN=b-vault\n")
    home = set_hermes_home_override(str(b)) if override else None
    token = set_secret_scope(build_profile_secret_scope(b), profile_home=str(b))
    try:
        env = served_model_cli_env()
    finally:
        reset_secret_scope(token)
        if home is not None:
            reset_hermes_home_override(home)

    assert (env["HERMES_HOME"], env.get("FIRECRAWL_API_KEY"), env.get("A_MARKER")) == (str(b), "b-fc", None)
    assert env.get("CUSTOM_VAULT_TOKEN") is None


def test_the_acp_help_probe_runs_with_the_acp_childs_env(mux_homes, monkeypatch):
    import agent.acp_client as acp
    from gateway.run import _profile_runtime_scope

    _a, b = mux_homes
    seen = {}

    def _run(argv, *, env=None, **_kw):
        seen["env"] = env
        return subprocess.CompletedProcess(argv, 0, stdout="--acp", stderr="")

    monkeypatch.setattr(acp.subprocess, "run", _run)
    monkeypatch.setattr(acp, "_ACP_PROBE_CACHE", {})
    with _profile_runtime_scope(b, hydrate_secrets=False):
        assert acp._acp_supported("fake-cli", ["--acp"]) is True

    assert (seen["env"].get("FIRECRAWL_API_KEY"), seen["env"].get("A_MARKER")) == ("b-fc", None)
