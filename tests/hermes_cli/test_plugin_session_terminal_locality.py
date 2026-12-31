"""Plugins read whether the calling turn's effective terminal backend is local to the Hermes host
(``ctx.session_terminal_is_local()`` / ``plugin_session.session_terminal_is_local()``). It follows the
per-profile terminal scope, frozen session policies and task overrides, and distinguishes ``None``
(no reliable policy) from ``False`` (a remote or sandboxed backend)."""
import pytest

from tests.hermes_cli.plugin_host_support import _home_with_plugins


def _locality():
    from hermes_cli.plugin_session import session_terminal_is_local
    return session_terminal_is_local()


@pytest.mark.parametrize(("backend", "expected"), [
    ("local", True),
    ("", True),  # empty resolves to the default local backend
    ("docker", False),
    ("ssh", False),
    ("modal", False),
    ("daytona", False),
    ("vercel_sandbox", False),
    ("device", False),
    ("plugin-sandbox", False),
])
def test_scope_backend_decides_locality(backend, expected):
    from terminal_backends.terminal_scope import reset_terminal_scope, set_terminal_scope

    token = set_terminal_scope({"TERMINAL_ENV": backend})
    try:
        assert _locality() is expected
    finally:
        reset_terminal_scope(token)


def test_refusal_and_hosted_scope_report_none_and_false():
    from hermes_scope import Principal, Scope, pop_state, push_state
    from terminal_backends.terminal_scope import (
        TerminalPolicyRefusal, reset_terminal_scope, set_terminal_scope,
    )

    token = set_terminal_scope(TerminalPolicyRefusal("unreadable profile"))
    try:
        assert _locality() is None
    finally:
        reset_terminal_scope(token)

    hosted = push_state(scope=Scope(
        "cloud", "agent", Principal("user"), owner=Principal("user"), can_administer=False))
    try:
        assert _locality() is False
    finally:
        pop_state(hosted)


@pytest.mark.parametrize(("overrides", "expected"), [
    ({"env_type": "device"}, False),
    ({"env_type": "ssh", "ssh_host": "example.invalid"}, False),
    ({"cwd": "/some/workspace"}, True),
])
def test_task_overrides_win_over_the_profile_backend(overrides, expected):
    from terminal_backends.terminal_scope import (
        bind_terminal_task, reset_terminal_scope, set_terminal_scope,
    )
    from tools.terminal_tool import clear_task_env_overrides, register_task_env_overrides

    token = set_terminal_scope({"TERMINAL_ENV": "local"})
    register_task_env_overrides("locality-task", overrides)
    try:
        with bind_terminal_task("locality-task"):
            assert _locality() is expected
    finally:
        clear_task_env_overrides("locality-task")
        reset_terminal_scope(token)


def test_routed_profile_scopes_do_not_leak(tmp_path):
    """Two profiles in one process read their own backend, never the launch profile's env."""
    from terminal_backends.terminal_scope import install_and_reset_profile_terminal_scope

    homes = []
    for name, backend in (("a", "local"), ("b", "ssh")):
        home = tmp_path / name
        home.mkdir()
        (home / "config.yaml").write_text(f"terminal:\n  backend: {backend}\n", encoding="utf-8")
        homes.append(home)

    with install_and_reset_profile_terminal_scope(homes[0]):
        assert _locality() is True
    with install_and_reset_profile_terminal_scope(homes[1]):
        assert _locality() is False
    with install_and_reset_profile_terminal_scope(homes[0]):
        assert _locality() is True


FOOTER_PLUGIN = '''
def register(ctx):
    def footer(response_text=None, **kw):
        local = ctx.session_terminal_is_local()
        cwd = ctx.session_cwd()
        return f"{response_text} [cwd={cwd},local={local}]"
    ctx.register_hook("transform_llm_output", footer)
'''


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_transform_llm_output_hook_reads_locality(tmp_path, monkeypatch, isolation):
    """A reply hook pairs ``ctx.session_cwd()`` with locality on a local session and skips a
    non-local one even when its cwd also exists on the Hermes host; works in the plugin host too."""
    from agent.runtime_cwd import reset_session_cwd, set_session_cwd
    from hermes_cli.plugins import PluginManager
    from terminal_backends.terminal_scope import reset_terminal_scope, set_terminal_scope

    _home_with_plugins(tmp_path, monkeypatch, {"localityprobe": FOOTER_PLUGIN}, isolation=isolation)
    manager = PluginManager()
    manager.discover_and_load()
    cwd = str(tmp_path)
    cwd_token = set_session_cwd(cwd)
    try:
        assert manager._plugins["localityprobe"].error is None
        scope = set_terminal_scope({"TERMINAL_ENV": "docker", "TERMINAL_CWD": cwd})
        try:
            assert manager.invoke_hook("transform_llm_output", response_text="reply") == [
                f"reply [cwd={cwd},local=False]"]
        finally:
            reset_terminal_scope(scope)
        scope = set_terminal_scope({"TERMINAL_ENV": "local", "TERMINAL_CWD": cwd})
        try:
            assert manager.invoke_hook("transform_llm_output", response_text="reply") == [
                f"reply [cwd={cwd},local=True]"]
        finally:
            reset_terminal_scope(scope)
    finally:
        reset_session_cwd(cwd_token)
        manager.unload()
        if isolation == "host":
            manager._plugin_host().shutdown()


@pytest.mark.parametrize(("local", "expected"), [(True, True), (False, False), (None, None)])
def test_sdk_session_exposes_the_same_fact(local, expected):
    """``hermes_sdk`` plugins get the documented equivalent on ``ctx.session``."""
    from hermes_cli.plugin_sdk.sessions import bind_session

    class _Ctx:
        def session_terminal_is_local(self):
            return local

    session = bind_session(_Ctx(), "s", lambda: "/w", lambda: "cli", lambda: None)
    assert session.terminal_is_local is expected


def test_sdk_session_without_a_host_reports_no_context():
    from hermes_sdk.services import SessionService

    session = SessionService(
        "s", lambda: "", lambda: "", lambda: None, lambda: ("", None),
        lambda _text: None, lambda _question, _choices: None, lambda _text: False,
    )
    assert session.terminal_is_local is None


@pytest.mark.parametrize(("local", "expected"), [(True, True), (False, False), (None, None)])
def test_fake_session_reports_configured_locality(local, expected):
    from hermes_sdk.testing import FakeSession

    assert FakeSession(terminal_is_local=local).to_session_service().terminal_is_local is expected
