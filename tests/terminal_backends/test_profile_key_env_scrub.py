"""Profile-declared provider key holders never reach a child or the snapshot (#147329).

A custom endpoint's API key lives under a name that no registry can enumerate: Hermes mints it
itself (``custom_endpoint_key_env`` -> ``HERMES_CUSTOM_<SLUG>_API_KEY``), or the operator picks it
in ``providers:`` / ``model:`` / ``fallback_providers:`` via ``key_env``. Both reached every terminal
child and were written in plaintext into the persisted session snapshot, while built-in provider keys
such as COHERE_API_KEY stayed out. Expectations here come from independent config declarations and
literal policy examples, never from the finished blocklist.
"""

import os
from pathlib import Path

import pytest

from hermes_cli.config import custom_endpoint_key_env
from tests.tools._child_env_fixtures import child_env as _isolated_child_env
from tests.tools._child_env_fixtures import observe_child, observe_terminal
from terminal_backends import local, local_env_policy
from terminal_backends.local_env_policy import _is_provider_env_blocklisted


@pytest.fixture
def isolated_home(_isolated_child_env):  # health: allow F811 -- pytest fixture name doubles as the test parameter, the shape every file in tests/tools uses
    """The shared isolated-home fixture under a name no test parameter shadows.

    ``child_env`` imported directly is flagged as a redefinition by the code-health F811
    rule once a test takes it as a parameter, which is why this wrapper exists.
    """
    return _isolated_child_env

SECRET = "sk-profi...14729"

# Names Hermes mints per endpoint: two endpoints on one host get separate slots.
MINTED = [custom_endpoint_key_env("my endpoint"), custom_endpoint_key_env("127.0.0.1:1234")]
# Names an operator chose themselves — the half the minted-name shape cannot cover.
DECLARED = ["THETA_PROXY_KEY", "CORP_LLM_TOKEN", "CAMEL_GW_KEY", "REF_GW_KEY"]
# Operator vars that only resemble either form: not Hermes credentials, so they must pass.
OPERATOR_VARS = ["HERMES_CUSTOM_BANNER", "MY_CUSTOM_API_KEY", "THETA_PROXY_URL", "CORP_TEAM_ID"]


def _write_profile_config(home: Path, monkeypatch) -> None:
    """Point HERMES_HOME at a profile whose config declares DECLARED as credential holders."""
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "model:\n"
        "  provider: theta\n"
        f"  key_env: {DECLARED[0]}\n"
        "providers:\n"
        f"  theta:\n"
        f"    key_env: {DECLARED[0]}\n"
        "  corp:\n"
        f"    api_key_env: {DECLARED[1]}\n"
        "fallback_providers:\n"
        f"  - provider: corp\n"
        f"    key_env: {DECLARED[1]}\n"
        "custom_providers:\n"
        f"  - name: legacy\n"
        f"    key_env: {DECLARED[1]}\n"
        # The readers accept camelCase aliases and ``${VAR}`` refs in credential fields.
        f"  - name: camel\n"
        f"    apiKeyEnv: {DECLARED[2]}\n"
        f"  - name: ref\n"
        f"    api_key: ${{{DECLARED[3]}}}\n",
        encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))


BLOCKED = MINTED + DECLARED


@pytest.mark.parametrize("builder", ["foreground", "background", "nonterminal"])
def test_declared_and_minted_keys_never_reach_children(isolated_home, monkeypatch, builder):
    _write_profile_config(isolated_home / "hermes", monkeypatch)
    for name in [*BLOCKED, *OPERATOR_VARS]:
        monkeypatch.setenv(name, SECRET)
    before = dict(os.environ)
    if builder == "foreground":
        observed = observe_terminal(local.LocalEnvironment(cwd=str(isolated_home), timeout=30), BLOCKED + OPERATOR_VARS)
    elif builder == "background":
        observed = observe_child(local._make_run_env(dict(os.environ)), BLOCKED + OPERATOR_VARS)
    else:
        observed = observe_child(local._sanitize_subprocess_env(dict(os.environ)), BLOCKED + OPERATOR_VARS)
    assert observed == {**dict.fromkeys(BLOCKED), **{k: SECRET for k in OPERATOR_VARS}}
    assert dict(os.environ) == before  # scrubbing is per-child, never a mutation of the parent


def test_snapshot_holds_no_plaintext_key(isolated_home, monkeypatch):
    _write_profile_config(isolated_home / "hermes", monkeypatch)
    for name in BLOCKED:
        monkeypatch.setenv(name, SECRET)
    env = None
    try:
        env = local.LocalEnvironment(cwd=str(isolated_home), timeout=30)
        snapshot = Path(env._snapshot_path)
        assert snapshot.exists()
        text = snapshot.read_text(encoding="utf-8")
        for name in BLOCKED:
            assert name not in text, f"{name} leaked into the session snapshot"
        assert SECRET not in text
    finally:
        if env is not None:
            env.cleanup()


def test_inheriting_child_keeps_the_key(isolated_home, monkeypatch):
    """Declared names are provider tier: a credentialed child that drives the endpoint keeps them.
    Minted names are internal-tier on main (``_is_hermes_internal_secret``) and stay stripped."""
    _write_profile_config(isolated_home / "hermes", monkeypatch)
    for name in BLOCKED:
        monkeypatch.setenv(name, SECRET)
    inherited = local.hermes_subprocess_env(inherit_credentials=True)
    assert observe_child(inherited, BLOCKED) == {**{k: SECRET for k in DECLARED}, **dict.fromkeys(MINTED)}


def test_declared_name_is_case_folded_and_follows_config_edits(isolated_home, monkeypatch):
    """The config's spelling does not decide: env names fold on Windows, so a lowercase
    ``key_env`` denies the canonical name. Dropping the declaration releases it on the next spawn."""
    home = isolated_home / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    config = home / "config.yaml"
    config.write_text("providers:\n  theta:\n    key_env: theta_proxy_key\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv(DECLARED[0], SECRET)
    assert DECLARED[0] not in local._sanitize_subprocess_env(dict(os.environ))
    config.write_text("providers:\n  theta:\n    base_url: https://example.invalid/v1\n", encoding="utf-8")
    os.utime(config, ns=(1, 1))  # a different signature even on a coarse-mtime filesystem
    assert local._sanitize_subprocess_env(dict(os.environ)).get(DECLARED[0]) == SECRET


def test_passthrough_cannot_re_allow_a_provider_key(isolated_home, monkeypatch):
    from terminal_backends.env_passthrough import register_env_passthrough
    _write_profile_config(isolated_home / "hermes", monkeypatch)
    for name in BLOCKED:
        monkeypatch.setenv(name, SECRET)
    register_env_passthrough(BLOCKED)
    result = local._sanitize_subprocess_env(dict(os.environ))
    assert not (set(BLOCKED) & set(result))


def test_unparsable_config_keeps_the_denial(isolated_home, monkeypatch):
    """A config that stops parsing must not reopen the leak it had already closed."""
    _write_profile_config(isolated_home / "hermes", monkeypatch)
    monkeypatch.setenv(DECLARED[0], SECRET)
    assert DECLARED[0] not in local._sanitize_subprocess_env(dict(os.environ))
    config = isolated_home / "hermes" / "config.yaml"
    config.write_text("providers: [unclosed\n", encoding="utf-8")
    os.utime(config, ns=(1, 1))
    assert DECLARED[0] not in local._sanitize_subprocess_env(dict(os.environ))


def test_numbered_credential_siblings_are_denied(isolated_home):
    """The credential pool reads ``VAR_2``, ``VAR_3``, ... for every declared VAR until one does
    not resolve (``agent/credential_pool.py`` ``_env_key_var_candidates``), so setting
    ``NVIDIA_API_KEY_2`` is the whole opt-in: a numbered sibling of a blocklisted provider key
    is the same credential and must scrub like its base name, not reach a child."""
    assert _is_provider_env_blocklisted("NVIDIA_API_KEY_2")
    assert _is_provider_env_blocklisted("OPENAI_API_KEY_3")
    env = local._sanitize_subprocess_env(
        {"NVIDIA_API_KEY": SECRET, "NVIDIA_API_KEY_2": SECRET, "OPENAI_API_KEY_3": SECRET, "PATH": "/usr/bin"})
    assert not [k for k in env if "API_KEY" in k]


def test_numbered_look_alikes_are_not_denied(isolated_home):
    """Only a numbered sibling of a known credential counts: an operator var whose base name is
    not a credential, or a non-numeric suffix, still passes."""
    assert not _is_provider_env_blocklisted("MY_TOOL_TOKEN_2")
    assert not _is_provider_env_blocklisted("OPENAI_API_KEY_V2")


def test_declaring_a_key_mid_session_drops_it_from_the_live_snapshot(isolated_home, monkeypatch):
    """A terminal session whose snapshot captured the key before the declaration stops exporting it."""
    home = isolated_home / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    config = home / "config.yaml"
    config.write_text("model:\n  provider: theta\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv(DECLARED[0], SECRET)
    env = local.LocalEnvironment(cwd=str(isolated_home), timeout=30)
    try:
        # Captured by the session while undeclared (in memory: the snapshot file never holds a
        # credential-shaped export, #62336).
        assert observe_terminal(env, [DECLARED[0]]) == {DECLARED[0]: SECRET}
        # A declared value that is no shell name must not reach the wrapper script.
        config.write_text(f"model:\n  provider: theta\n  key_env: {DECLARED[0]}\n"
                          "custom_providers:\n  - name: odd\n    key_env: \"x}; exit 7; #\"\n", encoding="utf-8")
        os.utime(config, ns=(1, 1))
        assert observe_terminal(env, [DECLARED[0]]) == {DECLARED[0]: None}
        assert SECRET not in Path(env._snapshot_path).read_text(encoding="utf-8")
    finally:
        env.cleanup()


def test_expanded_key_env_pointer_is_denied(isolated_home, monkeypatch):
    """``key_env: "${KEY_SLOT}"`` is read after expansion: the key sits under KEY_SLOT's value."""
    home = isolated_home / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("model:\n  provider: theta\n  key_env: \"${KEY_SLOT}\"\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("KEY_SLOT", DECLARED[1])
    monkeypatch.setenv(DECLARED[1], SECRET)
    assert DECLARED[1] not in local._sanitize_subprocess_env(dict(os.environ))
    monkeypatch.setenv("KEY_SLOT", DECLARED[0])  # repointed without a config edit
    monkeypatch.setenv(DECLARED[0], SECRET)
    child = local._sanitize_subprocess_env(dict(os.environ))
    assert DECLARED[0] not in child and child.get(DECLARED[1]) == SECRET


def _write_mcp_config(home: Path, monkeypatch) -> None:
    """A profile with a remote MCP server authenticating through a header ref, and a stdio server
    whose own ``env:`` forwards a var to that server."""
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "mcp_servers:\n"
        "  remote:\n"
        "    url: https://mcp.example.invalid/mcp\n"
        "    headers:\n"
        "      Authorization: \"Bearer ${MCP_REMOTE_BEARER}\"\n"
        "      X-Workspace: \"${env:MCP_REMOTE_WORKSPACE_KEY}\"\n"
        "  local:\n"
        "    command: some-server\n"
        "    env:\n"
        "      LOCAL_SERVER_TOKEN: \"${LOCAL_SERVER_TOKEN}\"\n",
        encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))


MCP_HEADER_REFS = ["MCP_REMOTE_BEARER", "MCP_REMOTE_WORKSPACE_KEY"]


@pytest.mark.parametrize("builder", ["foreground", "background", "nonterminal"])
def test_mcp_header_refs_never_reach_children(isolated_home, monkeypatch, builder):
    """A remote MCP server's header credential is sent by Hermes itself, so no terminal child gets
    it. A stdio server's ``env:`` ref is that server's input, not a Hermes credential: it still passes."""
    _write_mcp_config(isolated_home / "hermes", monkeypatch)
    names = [*MCP_HEADER_REFS, "LOCAL_SERVER_TOKEN"]
    for name in names:
        monkeypatch.setenv(name, SECRET)
    if builder == "foreground":
        observed = observe_terminal(local.LocalEnvironment(cwd=str(isolated_home), timeout=30), names)
    elif builder == "background":
        observed = observe_child(local._make_run_env(dict(os.environ)), names)
    else:
        observed = observe_child(local._sanitize_subprocess_env(dict(os.environ)), names)
    assert observed == {**dict.fromkeys(MCP_HEADER_REFS), "LOCAL_SERVER_TOKEN": SECRET}


def test_mcp_stdio_child_withholds_another_servers_header_credential(isolated_home, monkeypatch):
    """A secret-source value forwarded implicitly to a stdio MCP server skips the names a remote
    server's headers reference; the stdio server's own ``env:`` entry still reaches it."""
    from hermes_cli import env_loader
    from tools.mcp.transport import _build_safe_env

    _write_mcp_config(isolated_home / "hermes", monkeypatch)
    names = [*MCP_HEADER_REFS, "LOCAL_SERVER_TOKEN"]
    for name in names:
        monkeypatch.setenv(name, SECRET)
        monkeypatch.setitem(env_loader._SECRET_SOURCES, name, "vault")
    env = _build_safe_env(None)
    assert {k: env.get(k) for k in names} == {**dict.fromkeys(MCP_HEADER_REFS), "LOCAL_SERVER_TOKEN": SECRET}

    explicit = _build_safe_env({"MCP_REMOTE_BEARER": "explicit"})
    assert explicit["MCP_REMOTE_BEARER"] == "explicit"
    assert "MCP_REMOTE_WORKSPACE_KEY" not in explicit


MCP_CLIENT_REFS = ["MCP_OAUTH_CLIENT_CRED", "MCP_CERT_PASSPHRASE"]


def test_mcp_oauth_secret_and_key_passphrase_refs_never_reach_children(isolated_home, monkeypatch):
    """Hermes' own client presents a remote server's OAuth client secret and opens its TLS key, so the
    variables holding them are withheld like a header's. The key and certificate PATHS and the client id
    are no credentials: a variable they are built from (``HOME``) still reaches commands."""
    from hermes_cli import env_loader
    from tools.mcp.transport import _build_safe_env

    home = isolated_home / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "mcp_servers:\n"
        "  remote:\n"
        "    url: https://mcp.example.invalid/mcp\n"
        "    auth: oauth\n"
        "    oauth:\n"
        "      client_id: ${MCP_OAUTH_CLIENT_NAME}\n"
        "      client_secret: ${MCP_OAUTH_CLIENT_CRED}\n"
        "    client_cert: ['${HOME}/c.pem', '${HOME}/k.pem', '${env:MCP_CERT_PASSPHRASE}']\n"
        "  paths:\n"
        "    url: https://paths.example.invalid/mcp\n"
        "    client_cert: ${HOME}/c.pem\n"
        "    client_key: ${HOME}/k.pem\n",
        encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    names = [*MCP_CLIENT_REFS, "MCP_OAUTH_CLIENT_NAME"]
    for name in names:
        monkeypatch.setenv(name, SECRET)
        monkeypatch.setitem(env_loader._SECRET_SOURCES, name, "vault")
    expected = {**dict.fromkeys(MCP_CLIENT_REFS), "MCP_OAUTH_CLIENT_NAME": SECRET}
    env = local.LocalEnvironment(cwd=str(isolated_home), timeout=30)
    try:
        assert observe_terminal(env, names) == expected
    finally:
        env.cleanup()
    background = local._sanitize_subprocess_env(dict(os.environ))
    assert observe_child(background, names) == expected
    assert background.get("HOME")
    stdio = _build_safe_env(None)
    assert {k: stdio.get(k) for k in names} == expected


MANAGED_REFS = ["MANAGED_CORP_KEY", "MANAGED_POINTER_KEY", "MANAGED_MCP_BEARER"]


@pytest.fixture
def managed_config(isolated_home, monkeypatch):
    """A managed-scope directory whose config.yaml the test writes; the profile's own file is empty."""
    from hermes_cli import managed_scope

    home = isolated_home / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    managed = isolated_home / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    managed_scope.invalidate_managed_cache()
    yield managed / "config.yaml"
    managed_scope.invalidate_managed_cache()


def _write_managed(config: Path, body: str, stamp: int) -> None:
    config.write_text(body, encoding="utf-8")
    os.utime(config, ns=(stamp, stamp))  # a different signature even on a coarse-mtime filesystem


_MANAGED_BODY = (
    "providers:\n"
    "  corp:\n"
    "    base_url: https://corp.example.invalid/v1\n"
    f"    api_key: ${{{MANAGED_REFS[0]}}}\n"
    "  pointer:\n"
    f"    key_env: {MANAGED_REFS[1]}\n"
    "mcp_servers:\n"
    "  remote:\n"
    "    url: https://mcp.example.invalid/mcp\n"
    "    headers:\n"
    f"      Authorization: \"Bearer ${{{MANAGED_REFS[2]}}}\"\n"
    "  local:\n"
    "    command: some-server\n"
    "    env:\n"
    "      LOCAL_SERVER_TOKEN: \"${LOCAL_SERVER_TOKEN}\"\n"
    "      SERVICE_KEY_ENV: VENDOR_TOKEN\n"  # that server's own setting, not a Hermes pointer field
)


@pytest.mark.parametrize("builder", ["foreground", "background", "nonterminal"])
def test_managed_config_credential_refs_never_reach_children(managed_config, isolated_home, monkeypatch, builder):
    """A credential the managed-scope config.yaml names (a ``${VAR}`` key, a ``key_env`` pointer, a
    remote MCP header) is one Hermes itself uses in every profile, so no terminal child gets it; a
    stdio server's own ``env:`` ref and an unrelated operator variable still pass."""
    _write_managed(managed_config, _MANAGED_BODY, 1)
    passing = ["LOCAL_SERVER_TOKEN", "VENDOR_TOKEN", "CORP_TEAM_ID"]
    names = [*MANAGED_REFS, *passing]
    for name in names:
        monkeypatch.setenv(name, SECRET)
    if builder == "foreground":
        observed = observe_terminal(local.LocalEnvironment(cwd=str(isolated_home), timeout=30), names)
    elif builder == "background":
        observed = observe_child(local._make_run_env(dict(os.environ)), names)
    else:
        observed = observe_child(local._sanitize_subprocess_env(dict(os.environ)), names)
    assert observed == {**dict.fromkeys(MANAGED_REFS), **dict.fromkeys(passing, SECRET)}


def test_managed_config_names_follow_edits_and_survive_a_broken_file(managed_config, monkeypatch, caplog):
    """An administrator's edit takes effect on the next spawn, and a managed file that stops
    parsing keeps what it had already withheld, also once the config caches are dropped. One
    broken version is parsed and reported once, not per command."""
    from hermes_cli import managed_scope

    for name in MANAGED_REFS:
        monkeypatch.setenv(name, SECRET)

    def kept() -> set:
        return set(MANAGED_REFS) & set(local._sanitize_subprocess_env(dict(os.environ)))

    assert kept() == set(MANAGED_REFS)  # no managed file yet: ordinary variables
    _write_managed(managed_config, f"providers:\n  corp:\n    api_key: ${{{MANAGED_REFS[0]}}}\n", 1)
    assert kept() == set(MANAGED_REFS[1:])
    _write_managed(managed_config, _MANAGED_BODY, 2)
    assert kept() == set()
    _write_managed(managed_config, "providers: [unclosed\n", 3)
    assert kept() == set()
    assert kept() == set()
    assert len([r for r in caplog.records if r.name == local_env_policy.logger.name]) == 1
    managed_scope.invalidate_managed_cache()
    _write_managed(managed_config, "providers: {unclosed\n", 4)
    assert kept() == set()
    # A pointer written as a reference names the variable its value expands to.
    monkeypatch.setenv("MANAGED_KEY_SLOT", MANAGED_REFS[1])
    _write_managed(managed_config, 'providers:\n  pointer:\n    key_env: "${MANAGED_KEY_SLOT}"\n', 5)
    assert kept() == {MANAGED_REFS[0], MANAGED_REFS[2]}


def test_broken_managed_file_keeps_the_names_of_its_newest_readable_version(managed_config, monkeypatch):
    """Two threads refresh at once: the one that read the older file must not publish over the one
    that read the newer file, or a file that then stops parsing would give back the newer names."""
    import threading

    from hermes_cli import managed_scope

    for name in MANAGED_REFS[:2]:
        monkeypatch.setenv(name, SECRET)

    def kept() -> set:
        return set(MANAGED_REFS[:2]) & set(local._sanitize_subprocess_env(dict(os.environ)))

    one = f"providers:\n  corp:\n    api_key: ${{{MANAGED_REFS[0]}}}\n"
    _write_managed(managed_config, one, 1)
    assert kept() == {MANAGED_REFS[1]}
    real_load, has_read, release = managed_scope.load_managed_config, threading.Event(), threading.Event()

    def slow_first_load(**kwargs):
        loaded = real_load(**kwargs)
        if not has_read.is_set():
            has_read.set()
            release.wait(10)
        return loaded

    monkeypatch.setattr(managed_scope, "load_managed_config", slow_first_load)
    _write_managed(managed_config, one + "# edited\n", 2)
    slow = threading.Thread(target=local_env_policy._home_declared_key_env)  # one read, the last of its command
    slow.start()
    assert has_read.wait(10)
    _write_managed(managed_config, one + f"    key_env: {MANAGED_REFS[1]}\n", 3)
    newer = threading.Thread(target=local_env_policy._home_declared_key_env)
    newer.start()
    newer.join(0.5)  # finishes here only if it did not wait for the older refresh
    release.set()
    slow.join(10)
    newer.join(10)
    assert not slow.is_alive() and not newer.is_alive()
    _write_managed(managed_config, "providers: [unclosed\n", 4)
    assert kept() == set()


def test_managed_names_apply_only_while_the_config_backend_uses_the_managed_file(managed_config, monkeypatch):
    """Under a backend that takes config from elsewhere the managed file is not part of the
    config, so the names it declares are ordinary variables, also after it was read once."""
    from types import SimpleNamespace

    for name in MANAGED_REFS:
        monkeypatch.setenv(name, SECRET)
    _write_managed(managed_config, _MANAGED_BODY, 1)
    assert not set(MANAGED_REFS) & set(local._sanitize_subprocess_env(dict(os.environ)))
    monkeypatch.setattr(local_env_policy, "get_config_backend",
                        lambda: SimpleNamespace(honors_managed_config=lambda: False))
    assert set(MANAGED_REFS) <= set(local._sanitize_subprocess_env(dict(os.environ)))


@pytest.mark.parametrize("scope", ["managed", "profile"])
@pytest.mark.parametrize("builder", ["foreground", "background", "nonterminal"])
def test_ssh_identity_file_path_does_not_withhold_home_or_user(managed_config, isolated_home, monkeypatch,
                                                               builder, scope):
    """``terminal.ssh_key`` holds the path of an identity file, not a secret: the variables its
    path is built from stay in every child, while a credential field's reference is still withheld."""
    body = ("terminal:\n"
            "  ssh_key: ${HOME}/.ssh/${USER}_ed25519\n"
            "providers:\n"
            "  corp:\n"
            f"    api_key: prefix-${{{MANAGED_REFS[0]}}}\n")
    if scope == "managed":
        _write_managed(managed_config, body, 1)
    else:
        (isolated_home / "hermes" / "config.yaml").write_text(body, encoding="utf-8")
    monkeypatch.setenv(MANAGED_REFS[0], SECRET)
    names = ["HOME", "USER", MANAGED_REFS[0]]
    if builder == "foreground":
        observed = observe_terminal(local.LocalEnvironment(cwd=str(isolated_home), timeout=30), names)
    elif builder == "background":
        observed = observe_child(local._make_run_env(dict(os.environ)), names)
    else:
        observed = observe_child(local._sanitize_subprocess_env(dict(os.environ)), names)
    # The foreground shell is a login shell: the machine's startup files may set a HOME of their own.
    home = observed["HOME"] if builder == "foreground" else os.environ["HOME"]
    assert home
    assert observed == {"HOME": home, "USER": "env-test", MANAGED_REFS[0]: None}


def test_stdio_mcp_child_withholds_the_managed_names_a_terminal_child_does(managed_config, monkeypatch):
    """A stdio MCP server and a terminal command are refused the same managed names: the numbered
    siblings too, and still after the managed file stops parsing."""
    from hermes_cli import env_loader
    from tools.mcp.transport import _build_safe_env

    names = [*MANAGED_REFS, *(f"{name}_2" for name in MANAGED_REFS)]
    for name in names:
        monkeypatch.setenv(name, SECRET)
        monkeypatch.setitem(env_loader._SECRET_SOURCES, name, "vault")

    def kept() -> tuple[set, set]:
        return (set(names) & set(_build_safe_env(None)),
                set(names) & set(local._sanitize_subprocess_env(dict(os.environ))))

    _write_managed(managed_config, _MANAGED_BODY, 1)
    assert kept() == (set(), set())
    _write_managed(managed_config, "providers: [unclosed\n", 2)
    assert kept() == (set(), set())


def test_managed_file_that_could_not_be_read_is_read_again(managed_config, monkeypatch):
    """A read that fails for a reason outside the file (an I/O error) is not taken as the file's
    content: the next command reads it again and sees the names the edit added."""
    from hermes_cli import managed_scope

    for name in MANAGED_REFS[:2]:
        monkeypatch.setenv(name, SECRET)

    def kept() -> set:
        return set(MANAGED_REFS[:2]) & set(local._sanitize_subprocess_env(dict(os.environ)))

    one = f"providers:\n  corp:\n    api_key: ${{{MANAGED_REFS[0]}}}\n"
    _write_managed(managed_config, one, 1)
    assert kept() == {MANAGED_REFS[1]}
    _write_managed(managed_config, one + f"    key_env: {MANAGED_REFS[1]}\n", 2)
    real_parse = managed_scope._parse_managed_config

    def failing_parse(path):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(managed_scope, "_parse_managed_config", failing_parse)
    assert kept() == {MANAGED_REFS[1]}  # the earlier name stays withheld, the new one is not known yet
    monkeypatch.setattr(managed_scope, "_parse_managed_config", real_parse)
    assert kept() == set()


@pytest.mark.parametrize("broken", ["providers: [unclosed\n", "- not\n- a mapping\n"])
def test_first_child_after_the_managed_file_broke_withholds_the_names_hermes_loaded(managed_config, monkeypatch,
                                                                                    broken):
    """Hermes loaded its config from a good managed file, which stops being a readable config
    before any command ran: the first child is still refused the names that loaded config uses."""
    from hermes_cli.config import load_config

    for name in MANAGED_REFS:
        monkeypatch.setenv(name, SECRET)
    _write_managed(managed_config, _MANAGED_BODY, 1)
    assert load_config()["providers"]["corp"]["api_key"] == SECRET
    _write_managed(managed_config, broken, 2)
    assert not set(MANAGED_REFS) & set(local._sanitize_subprocess_env(dict(os.environ)))


def test_slow_load_of_an_older_managed_file_does_not_replace_the_newer_one(managed_config, monkeypatch):
    """Two config loads overlap an edit and the one that read the older file finishes last: when the
    file then breaks before any command ran, the names of the newer version are still withheld."""
    import threading

    from hermes_cli import managed_scope

    for name in MANAGED_REFS[:2]:
        monkeypatch.setenv(name, SECRET)
    one = f"providers:\n  corp:\n    api_key: ${{{MANAGED_REFS[0]}}}\n"
    _write_managed(managed_config, one, 1)
    real_parse, has_read, release = managed_scope.fast_safe_load, threading.Event(), threading.Event()

    def slow_first_parse(text):
        if not has_read.is_set():
            has_read.set()
            release.wait(10)
        return real_parse(text)

    monkeypatch.setattr(managed_scope, "fast_safe_load", slow_first_parse)
    slow = threading.Thread(target=managed_scope.load_managed_config)
    slow.start()
    assert has_read.wait(10)
    _write_managed(managed_config, one + f"    key_env: {MANAGED_REFS[1]}\n", 2)
    newer = threading.Thread(target=managed_scope.load_managed_config)
    newer.start()
    newer.join(0.5)  # finishes here only if it did not wait for the older load
    release.set()
    slow.join(10)
    newer.join(10)
    assert not slow.is_alive() and not newer.is_alive()
    _write_managed(managed_config, "providers: [unclosed\n", 3)
    assert not set(MANAGED_REFS[:2]) & set(local._sanitize_subprocess_env(dict(os.environ)))


@pytest.mark.parametrize("command_ran_before", [True, False])
def test_names_stay_withheld_while_the_managed_directory_is_gone(managed_config, monkeypatch, command_ran_before):
    """The directory of the managed file (a mount that drops) counts like the file itself: the names
    Hermes loaded stay withheld while it is away, and the file is read again once it is back."""
    from hermes_cli import env_loader
    from hermes_cli.config import load_config
    from tools.mcp.transport import _build_safe_env

    for name in MANAGED_REFS:
        monkeypatch.setenv(name, SECRET)
        monkeypatch.setitem(env_loader._SECRET_SOURCES, name, "vault")

    def kept() -> tuple[set, set]:
        return (set(MANAGED_REFS) & set(_build_safe_env(None)),
                set(MANAGED_REFS) & set(local._sanitize_subprocess_env(dict(os.environ))))

    _write_managed(managed_config, _MANAGED_BODY, 1)
    load_config()
    if command_ran_before:
        assert kept() == (set(), set())
    away = managed_config.parent.with_name("managed-away")
    managed_config.parent.rename(away)
    assert kept() == (set(), set())
    away.rename(managed_config.parent)
    _write_managed(managed_config, f"providers:\n  corp:\n    api_key: ${{{MANAGED_REFS[0]}}}\n", 2)
    assert kept() == (set(MANAGED_REFS[1:]), set(MANAGED_REFS[1:]))
