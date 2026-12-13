"""Plugin-declared ``strip_env_keys`` must be applied on the foreground command path.

``_make_run_env`` builds the child environment for the ordinary ``terminal`` tool
(``LocalEnvironment._run_bash``), long-lived spawns and the file-search subprocess. It
passed a hardcoded ``frozenset()`` as the plugin-strip set to ``_scrubbed_env``, so a
plugin's declared ``strip_env_keys`` were silently ignored there while the background
``_sanitize_subprocess_env`` path honoured the same union. A registered strip-only
provider therefore had no effect on the surface a model-authored command runs on.
"""

import pytest

from agent import terminal_env_registry as reg
from agent.terminal_env_provider import TerminalEnvironmentProvider
from tests.tools._child_env_fixtures import child_env, observe_child, observe_terminal
from terminal_backends import local

STRIP_KEYS = ("PLUGIN_TERMINAL_TOKEN", "PLUGIN_TERMINAL_TRAIL")
KEPT_KEY = "OPERATOR_APP_KEY"


class _StripOnlyProvider(TerminalEnvironmentProvider):
    """Declares credential names to strip but provides no backend of its own."""

    name = "striponly"
    display_name = "StripOnly"
    is_remote = False
    is_container = False

    @property
    def strip_env_keys(self):
        return frozenset(STRIP_KEYS)

    def is_available(self):
        return False

    def create_environment(self, **kwargs):
        raise RuntimeError("strip-only provider: no environment of its own")


@pytest.fixture
def registered():
    reg._reset_for_tests()
    reg.register_provider(_StripOnlyProvider())
    try:
        yield
    finally:
        reg._reset_for_tests()


def test_foreground_child_env_strips_plugin_declared_keys(child_env, registered):  # health: allow F811 -- pytest resolves the fixture by its parameter name
    """The real child process observes the declared keys gone and other vars intact."""
    source = {key: "value-" + key for key in (*STRIP_KEYS, KEPT_KEY)}
    observed = observe_child(local._make_run_env(source), [*STRIP_KEYS, KEPT_KEY, "HERMES_HOME"])
    # HERMES_HOME also proves the child ran under the fixture's isolated home, not the operator's.
    assert observed == {**dict.fromkeys(STRIP_KEYS), KEPT_KEY: "value-" + KEPT_KEY,
                        "HERMES_HOME": str(child_env / "hermes")}


def test_foreground_child_env_keeps_operator_vars_without_a_provider(child_env):  # health: allow F811 -- pytest resolves the fixture by its parameter name
    """No registered provider: nothing plugin-declared is stripped, so the keys survive."""
    source = {key: "value-" + key for key in (*STRIP_KEYS, KEPT_KEY)}
    observed = observe_child(local._make_run_env(source), [*STRIP_KEYS, KEPT_KEY, "HERMES_HOME"])
    assert observed == {**{key: "value-" + key for key in (*STRIP_KEYS, KEPT_KEY)},
                        "HERMES_HOME": str(child_env / "hermes")}


def test_a_terminal_opened_before_registration_drops_the_key_it_captured(child_env):  # health: allow F811 -- pytest resolves the fixture by its parameter name
    """A provider registering after a terminal captured the key (lazy discovery, plugin reload)
    must not have it restored from that terminal's session snapshot on the next command."""
    import os

    reg._reset_for_tests()
    lower = STRIP_KEYS[1].lower()  # a strip key matches in any case, here and in the run env
    env = None
    try:
        os.environ.update({key: "value-" + key for key in (*STRIP_KEYS, KEPT_KEY, lower)})
        env = local.LocalEnvironment(cwd=str(child_env), timeout=30)
        assert observe_terminal(env, [STRIP_KEYS[0], lower]) == {
            STRIP_KEYS[0]: "value-" + STRIP_KEYS[0], lower: "value-" + lower}
        reg.register_provider(_StripOnlyProvider())
        assert observe_terminal(env, [*STRIP_KEYS, lower, KEPT_KEY]) == {
            **dict.fromkeys((*STRIP_KEYS, lower)), KEPT_KEY: "value-" + KEPT_KEY}
    finally:
        if env is not None:
            env.cleanup()
        reg._reset_for_tests()


def test_a_scoped_passthrough_name_in_another_case_is_still_stripped(child_env, registered):  # health: allow F811 -- pytest resolves the fixture by its parameter name
    """The routed profile's scope keeps its file's case; a declared strip key matches any case,
    as it does for names already in the env (Windows env blocks are case-insensitive)."""
    from agent import secret_scope
    from terminal_backends import env_passthrough

    lower = STRIP_KEYS[0].lower()
    env_passthrough.register_env_passthrough([lower])
    token = secret_scope.set_secret_scope({lower: "scoped-secret"})
    try:
        assert observe_child(local._make_run_env({}), [lower]) == {lower: None}
    finally:
        secret_scope.reset_secret_scope(token)


def test_execute_code_and_remote_passthrough_drop_declared_keys_even_when_opted_in(child_env, registered):  # health: allow F811 -- pytest resolves the fixture by its parameter name
    """A skill or config passthrough naming a declared strip key must not hand it to the
    execute_code child or forward it into a docker/remote sandbox, as on the local terminal."""
    import os

    from terminal_backends import env_passthrough
    from terminal_backends.remote_common import resolve_passthrough_env
    from tools.code_execution_env import _scrub_child_env

    lower = STRIP_KEYS[1].lower()
    env_passthrough.register_env_passthrough([STRIP_KEYS[0], lower, KEPT_KEY])
    os.environ.update({STRIP_KEYS[0]: "s0", lower: "s1", KEPT_KEY: "kept"})
    names = [STRIP_KEYS[0], lower, KEPT_KEY]
    assert observe_child({**_scrub_child_env(dict(os.environ)), "PATH": os.environ["PATH"]}, names) == {
        STRIP_KEYS[0]: None, lower: None, KEPT_KEY: "kept"}
    forwarded, _unset = resolve_passthrough_env(hermes_env_loader=dict)
    assert forwarded == {KEPT_KEY: "kept"}
    # docker_forward_env is the operator's explicit opt-in: it still forwards a declared key
    # (an iterator, as the signature's Iterable allows, must not be consumed before the check).
    forwarded, _unset = resolve_passthrough_env(explicit_forward=iter([STRIP_KEYS[0]]), hermes_env_loader=dict)
    assert forwarded == {STRIP_KEYS[0]: "s0", KEPT_KEY: "kept"}
    # A name only the routed profile's scope holds takes the scoped-additions path.
    from agent import secret_scope

    scoped_only = STRIP_KEYS[0].lower()
    env_passthrough.register_env_passthrough([scoped_only])
    token = secret_scope.set_secret_scope({scoped_only: "scoped-secret"})
    try:
        assert scoped_only not in _scrub_child_env(dict(os.environ))
    finally:
        secret_scope.reset_secret_scope(token)


def test_a_shell_profile_export_in_another_case_is_stripped(child_env, registered):  # health: allow F811 -- pytest resolves the fixture by its parameter name
    """The login-shell snapshot captures what ``~/.bash_profile`` exports, in the operator's
    spelling; a strip key matches in any case, so neither the in-memory secret handoff (token-shaped
    names) nor the snapshot file (other names) may restore it into a later command."""
    spellings = [STRIP_KEYS[0].lower(), STRIP_KEYS[1].lower(), STRIP_KEYS[0].title(), STRIP_KEYS[1]]
    (child_env / ".bash_profile").write_text(
        "".join(f"export {name}=profile-{name}\n" for name in spellings), encoding="utf-8")
    env = local.LocalEnvironment(cwd=str(child_env), timeout=30)
    try:
        for _ in range(2):  # the second command sources the snapshot the first one re-dumped
            assert observe_terminal(env, spellings) == dict.fromkeys(spellings)
    finally:
        env.cleanup()


def test_ssh_unsets_an_opted_in_strip_key_the_routed_profile_lacks(child_env, registered):  # health: allow F811 -- pytest resolves the fixture by its parameter name
    """Under multiplex a passthrough name the routed profile lacks is unset on the shared remote
    shell, so the account's own export (or another profile's) cannot answer for it. A declared
    strip key is never forwarded, so it must still be unset rather than left to the remote."""
    import os

    from agent import secret_scope
    from terminal_backends import env_passthrough
    from terminal_backends.ssh import SSHEnvironment

    env_passthrough.register_env_passthrough([STRIP_KEYS[0], KEPT_KEY])
    os.environ[STRIP_KEYS[0]] = "remote-account-own"  # the remote shell inherits it
    ssh = SSHEnvironment.__new__(SSHEnvironment)
    # A local shell stands in for sshd: it joins the remote argv into one line and evaluates it.
    ssh._build_ssh_command = lambda extra_args=None, send_env=(): ["bash", "-c", 'eval "$*"', "sshd"]
    ssh.get_temp_dir = lambda: str(child_env)
    secret_scope.set_multiplex_active(True)
    token = secret_scope.set_secret_scope({KEPT_KEY: "routed"})
    try:
        proc = ssh._run_bash(f'printf "%s|%s" "${{{STRIP_KEYS[0]}-unset}}" "${{{KEPT_KEY}-unset}}"')
        out, _ = proc.communicate(timeout=30)
    finally:
        secret_scope.reset_secret_scope(token)
        secret_scope.set_multiplex_active(False)
    assert proc.returncode == 0, out
    assert out == "unset|routed"
