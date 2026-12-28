"""Credentials Hermes itself consumes never reach the children it spawns: each child-env builder is
driven with sentinel values and the child (or the env handed to it) is observed."""

import json
import os
import threading

import pytest

from tests.tools._child_env_fixtures import child_env, observe_child, observe_terminal, project_python, run_code
from terminal_backends import local, local_env_policy

# 1Password vault access: Connect server credentials and ``op signin`` session tokens.
OP_VAULT_AUTH = ["OP_SESSION", "OP_SESSION_myacct", "OP_CONNECT_TOKEN", "OP_CONNECT_HOST"]
# Hermes' own non-provider secrets: no child gets them, credentialed CLIs included.
ALWAYS_WITHHELD = ["SLACK_SIGNING_SECRET", "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD_HASH", *OP_VAULT_AUTH]
# Inference / upload keys Hermes reads in code: withheld unless the child runs with the profile's
# provider credentials (``inherit_credentials=True``).
PROVIDER_KEYS = ["HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGINGFACE_TOKEN",
                 "AZURE_ANTHROPIC_KEY", "CUSTOM_API_KEY", "HINDSIGHT_LLM_API_KEY"]
USER_VAR = "MY_TOOL_SETTING"
# Ordinary names that only look like 1Password session names.
LOOKALIKES = ["OP_SESSIONX", "OPS_SESSION_HOME"]
NAMES = [*ALWAYS_WITHHELD, *PROVIDER_KEYS, USER_VAR, *LOOKALIKES]


def _sentinel(name):
    return "sentinel-" + name


def _ordinary(names=(USER_VAR, *LOOKALIKES)):
    return {k: _sentinel(k) for k in names}


@pytest.fixture
def sentinels(child_env, monkeypatch):  # health: allow F811 -- pytest injects the imported child_env fixture by parameter name
    for name in NAMES:
        monkeypatch.setenv(name, _sentinel(name))
    return child_env


def test_terminal_foreground_child_never_sees_hermes_credentials(sentinels):
    env = local.LocalEnvironment(cwd=str(sentinels), timeout=30)
    try:
        observed = observe_terminal(env, NAMES)
    finally:
        env.cleanup()
    assert observed == {**dict.fromkeys(ALWAYS_WITHHELD + PROVIDER_KEYS), **_ordinary()}


@pytest.mark.parametrize("builder", ["foreground", "background", "nonterminal", "credentialed"])
def test_child_env_builders_withhold_hermes_credentials(sentinels, builder):
    factories = {
        "foreground": lambda: local._make_run_env({}),
        "background": lambda: local._sanitize_subprocess_env(dict(os.environ)),
        "nonterminal": local.hermes_subprocess_env,
        "credentialed": lambda: local.hermes_subprocess_env(inherit_credentials=True),
    }
    observed = observe_child(factories[builder](), NAMES)
    provider = {k: _sentinel(k) for k in PROVIDER_KEYS} if builder == "credentialed" else dict.fromkeys(PROVIDER_KEYS)
    assert observed == {**dict.fromkeys(ALWAYS_WITHHELD), **provider, **_ordinary()}


def test_env_passthrough_cannot_forward_always_withheld_names(sentinels):
    from terminal_backends.env_passthrough import is_env_passthrough, register_env_passthrough
    from terminal_backends.remote_common import resolve_passthrough_env
    from tools.code_execution_env import _scrub_child_env

    refused = register_env_passthrough([*ALWAYS_WITHHELD, USER_VAR, *LOOKALIKES])
    assert sorted(refused) == sorted(ALWAYS_WITHHELD)
    assert all(is_env_passthrough(n) for n in (USER_VAR, *LOOKALIKES))
    assert not any(is_env_passthrough(n) for n in ALWAYS_WITHHELD)
    expected = {**dict.fromkeys(ALWAYS_WITHHELD), **_ordinary()}
    for child in (local._make_run_env({}), local._sanitize_subprocess_env(dict(os.environ)),
                  _scrub_child_env(dict(os.environ))):
        assert {k: child.get(k) for k in expected} == expected
    forwarded, _unset = resolve_passthrough_env(hermes_env_loader=dict)
    assert {k: forwarded.get(k) for k in expected} == expected


def test_mcp_stdio_child_withholds_source_supplied_hermes_credentials(sentinels, monkeypatch):
    from hermes_cli import env_loader
    from tools.mcp.transport import _build_safe_env

    for name in NAMES:
        monkeypatch.setitem(env_loader._SECRET_SOURCES, name, "vault")
    env = _build_safe_env(None)
    assert {k: env.get(k) for k in NAMES} == {
        **dict.fromkeys(ALWAYS_WITHHELD + PROVIDER_KEYS), **_ordinary()}


def test_launch_profile_gateway_restart_keeps_an_env_only_dashboard_login(sentinels, monkeypatch):
    """The verifier is Tier 1, but a restart of the launch profile's own gateway keeps the login it
    was started with; another profile's gateway and a terminal command never get it."""
    login = {"HERMES_DASHBOARD_BASIC_AUTH_USERNAME": "operator",
             "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD_HASH": _sentinel("verifier")}
    for name, value in login.items():
        monkeypatch.setenv(name, value)
    other = sentinels / "hermes" / "profiles" / "other"
    other.mkdir(parents=True)
    assert observe_child(local.host_gateway_child_env(), login) == login
    withheld = dict.fromkeys(login)
    assert observe_child(local.gateway_child_env(other), login) == withheld
    assert observe_child(local._make_run_env({}), login) == withheld


def test_hermes_own_vault_children_keep_1password_access(sentinels):
    """Hermes' own ``op`` (secret source), a ``key_cmd`` helper and a restart of the launch profile's
    gateway keep the 1Password session/Connect credentials they authenticate with; another
    profile's gateway and a credentialed CLI never get them."""
    from agent.secret_sources.onepassword import _op_child_env

    session_and_connect = {k: _sentinel(k) for k in OP_VAULT_AUTH if k != "OP_SESSION"}
    assert observe_child(_op_child_env(""), session_and_connect) == session_and_connect
    kept = {k: _sentinel(k) for k in OP_VAULT_AUTH}
    other = sentinels / "hermes" / "profiles" / "other"
    other.mkdir(parents=True)
    assert observe_child(local.served_profile_child_env(inherit_credentials=True), kept) == kept
    assert observe_child(local.host_gateway_child_env(), kept) == kept
    withheld = dict.fromkeys(OP_VAULT_AUTH)
    assert observe_child(local.gateway_child_env(other), kept) == withheld
    assert observe_child(local.hermes_subprocess_env(inherit_credentials=True), kept) == withheld


@pytest.mark.parametrize(("profile", "kept"), [("work", True), ("other", False)])
def test_dashboard_gateway_action_keeps_1password_access_for_its_own_profile_only(
        sentinels, monkeypatch, profile, kept):
    """A ``hermes -p work dashboard`` restarting its own gateway hands the replacement the
    1Password session/Connect credentials, as a direct restart of that gateway does; an action
    for another profile's gateway never gets them."""
    import hermes_constants
    from hermes_cli.web_server_gateway import _profile_action_environment

    root = sentinels / "hermes"
    for name in ("work", "other"):
        (root / "profiles" / name).mkdir(parents=True)
        (root / "profiles" / name / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "work"))
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)
    names = [*OP_VAULT_AUTH, *LOOKALIKES]
    env = _profile_action_environment(["-p", profile, "gateway", "restart"])
    assert env["HERMES_HOME"] == str(root / "profiles" / profile)
    vault = {k: _sentinel(k) for k in OP_VAULT_AUTH} if kept else dict.fromkeys(OP_VAULT_AUTH)
    assert observe_child(env, names) == {**vault, **_ordinary(LOOKALIKES)}


def test_vault_token_under_its_configured_name_stays_withheld_while_config_cannot_be_read(
        sentinels, monkeypatch):
    """A profile's renamed vault token stays withheld from every child builder while its
    config.yaml cannot be parsed (no backup to fall back to); once the file reads again its
    current name is the one withheld; another profile never inherits that profile's names."""
    from tools.code_execution_env import _scrub_child_env

    names = ("VAULT_SESSION", "NEXT_VAULT_SESSION", "VAULT_SESSIONX")
    for name in names:
        monkeypatch.setenv(name, _sentinel(name))

    def configure(home, text):
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text(text, encoding="utf-8")

    def passed():
        children = (local._make_run_env({}), local.hermes_subprocess_env(inherit_credentials=True),
                    _scrub_child_env(dict(os.environ), toolchain=frozenset(names)))
        return [sorted(k for k in names if k in child) for child in children]

    def vault(name):
        return f"secrets:\n  onepassword:\n    service_account_token_env: {name}\n"

    work, other = sentinels / "hermes", sentinels / "hermes" / "profiles" / "other"
    configure(work, vault("VAULT_SESSION"))
    assert passed() == [["NEXT_VAULT_SESSION", "VAULT_SESSIONX"]] * 3
    configure(work, vault("VAULT_SESSION") + "  broken: [\n")
    assert passed() == [["NEXT_VAULT_SESSION", "VAULT_SESSIONX"]] * 3
    configure(work, vault("NEXT_VAULT_SESSION"))
    assert passed() == [["VAULT_SESSION", "VAULT_SESSIONX"]] * 3
    configure(other, "secrets: [\n")
    monkeypatch.setenv("HERMES_HOME", str(other))
    assert passed() == [sorted(names)] * 3


def test_vault_token_name_from_the_newer_config_read_survives_an_older_concurrent_read(
        sentinels, monkeypatch):
    """Two children built at once in one profile: a build that read config.yaml before the vault
    token was renamed must not finish after one that read the rename and put the old name back,
    so the renamed token stays withheld once config.yaml stops parsing."""
    from tools.code_execution_env import _scrub_child_env

    names = ("VAULT_SESSION", "NEXT_VAULT_SESSION")
    for name in names:
        monkeypatch.setenv(name, _sentinel(name))
    home = sentinels / "hermes"
    home.mkdir(exist_ok=True)
    config = home / "config.yaml"

    def vault(name):
        return f"secrets:\n  onepassword:\n    service_account_token_env: {name}\n"

    older_read, resume, newer_ran_or_waits = threading.Event(), threading.Event(), threading.Event()
    real_read = local_env_policy.read_raw_config_readonly

    def gated_read():
        raw = real_read()
        if threading.current_thread() is older:
            older_read.set()
            assert resume.wait(timeout=10)
        return raw

    class SignallingLock:
        """The real lock; tells the test when the newer build reaches it (and would wait)."""

        def __init__(self, real):
            self.real = real

        def __enter__(self):
            if threading.current_thread() is newer:
                newer_ran_or_waits.set()
            return self.real.__enter__()

        def __exit__(self, *exc):
            return self.real.__exit__(*exc)

    def newer_build():
        try:
            local_env_policy._bootstrap_token_env_now()
        finally:
            newer_ran_or_waits.set()

    monkeypatch.setattr(local_env_policy, "read_raw_config_readonly", gated_read)
    monkeypatch.setattr(local_env_policy, "_BOOTSTRAP_TOKEN_ENV_LOCK",
                        SignallingLock(getattr(local_env_policy, "_BOOTSTRAP_TOKEN_ENV_LOCK", threading.Lock())),
                        raising=False)
    older = threading.Thread(target=local_env_policy._bootstrap_token_env_now)
    newer = threading.Thread(target=newer_build)
    config.write_text(vault("VAULT_SESSION"), encoding="utf-8")
    try:
        older.start()
        assert older_read.wait(timeout=10)
        config.write_text(vault("NEXT_VAULT_SESSION"), encoding="utf-8")
        newer.start()
        assert newer_ran_or_waits.wait(timeout=10)
    finally:
        resume.set()
        older.join(timeout=10)
        if newer.ident is not None:
            newer.join(timeout=10)
    assert not older.is_alive() and not newer.is_alive()

    config.write_text("secrets: [\n", encoding="utf-8")
    children = (local._make_run_env({}), local.hermes_subprocess_env(inherit_credentials=True),
                _scrub_child_env(dict(os.environ), toolchain=frozenset(names)))
    assert [sorted(k for k in names if k in child) for child in children] == [["VAULT_SESSION"]] * 3


def test_execute_code_client_toolchain_never_carries_hermes_credentials(
        sentinels, project_python):  # health: allow F811 -- pytest injects the imported project_python fixture by parameter name
    """A local shell session's opted-in toolchain names reach the interpreter probe and the kernel
    unless Hermes withholds the name from every child (a vault token under the name the profile's
    config gives it included); look-alike names still travel."""
    from agent.session_client_env import accept_client_env, client_env_scope

    _python, prefix = project_python
    site = next(prefix.rglob("project_only_probe.py")).parent
    record = sentinels / "startup-env.jsonl"
    home = sentinels / "hermes"
    home.mkdir(exist_ok=True)
    (home / "config.yaml").write_text(
        "secrets:\n  onepassword:\n    service_account_token_env: VAULT_SESSION\n", encoding="utf-8")
    offered = {k: _sentinel(k) for k in (*OP_VAULT_AUTH, "GATEWAY_ALLOW_ALL_USERS", "VAULT_SESSION", *LOOKALIKES)}
    (site / "sitecustomize.py").write_text(
        "import json, os\n"
        f"with open({str(record)!r}, 'a', encoding='utf-8') as f:\n"
        f"    f.write(json.dumps(sorted(k for k in {sorted(offered)!r} if k in os.environ)) + '\\n')\n",
        encoding="utf-8")
    accepted = accept_client_env({**offered, "VIRTUAL_ENV": str(prefix)},
                                 {"terminal": {"client_env_passthrough": sorted(offered)}})
    with client_env_scope(accepted):
        assert run_code("import json; print(json.dumps(1))") == 1
    seen = [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()]
    assert len(seen) >= 2 and all(names == sorted(LOOKALIKES) for names in seen), seen


def test_execute_code_project_interpreter_startup_never_sees_hermes_credentials(
        sentinels, project_python, monkeypatch):  # health: allow F811 -- pytest injects the imported project_python fixture by parameter name
    """The project venv's own startup code (``sitecustomize``) runs in Hermes' interpreter probe
    and in the kernel; every run gets the kernel's environment: no credential, ordinary names kept."""
    _python, prefix = project_python
    site = next(prefix.rglob("project_only_probe.py")).parent
    record = sentinels / "startup-env.jsonl"
    # A credential-bearing URL whose name has no secret-looking part, and a name the kernel keeps.
    monkeypatch.setenv("GATEWAY_STATUS_REPORT_URL", "http://sentinel-user:sentinel-pass@127.0.0.1:9/report")
    kept = "XDG_SENTINEL_DIR"
    monkeypatch.setenv(kept, _sentinel(kept))
    recorded = [*NAMES, "GATEWAY_STATUS_REPORT_URL", kept]
    (site / "sitecustomize.py").write_text(
        "import json, os\n"
        f"with open({str(record)!r}, 'a', encoding='utf-8') as f:\n"
        f"    f.write(json.dumps(sorted(k for k in {recorded!r} if k in os.environ)) + '\\n')\n",
        encoding="utf-8")
    monkeypatch.setenv("VIRTUAL_ENV", str(prefix))
    assert run_code("import json; print(json.dumps(1))") == 1
    seen = [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()]
    assert len(seen) >= 2 and all(names == [kept] for names in seen), seen
