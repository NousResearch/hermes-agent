"""``cron.plugin_api.agent_scheduling_allowed`` / ``ctx.cron_agent_scheduling_allowed()``: whether a
plugin may defer a follow-up cron job from inside a cron run, read from the target profile only."""

from __future__ import annotations

import pytest

import hermes_yaml as yaml
from cron.plugin_api import agent_scheduling_allowed
from hermes_constants import get_hermes_home


def _write_config(home, cron) -> None:
    home.mkdir(parents=True, exist_ok=True)
    doc = {} if cron is None else {"cron": cron}
    (home / "config.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")


@pytest.mark.parametrize("cron, allowed", [
    (None, False),
    ({}, False),
    ({"allow_agent_scheduling": False}, False),
    ({"allow_agent_scheduling": True}, True),
    ("not-a-mapping", False),
])
def test_the_active_profile_setting_decides(cron, allowed):
    _write_config(get_hermes_home(), cron)
    assert agent_scheduling_allowed() is allowed


@pytest.mark.parametrize("active, named", [(True, False), (False, True)])
def test_each_profile_answers_from_its_own_config_only(tmp_path, active, named):
    active_home = get_hermes_home()
    named_home = tmp_path / "profiles-root" / "work"
    _write_config(active_home, {"allow_agent_scheduling": active})
    _write_config(named_home, {"allow_agent_scheduling": named})

    assert agent_scheduling_allowed() is active
    assert agent_scheduling_allowed(home=named_home) is named
    assert agent_scheduling_allowed(home=str(named_home)) is named
    assert agent_scheduling_allowed(home=active_home) is active
    # The explicit home was bound only for that call: the active profile reads its own again.
    assert agent_scheduling_allowed() is active


def test_a_named_profile_without_the_setting_never_inherits_the_active_one(tmp_path):
    _write_config(get_hermes_home(), {"allow_agent_scheduling": True})
    bare = tmp_path / "bare-profile"
    bare.mkdir()  # no config.yaml at all
    assert agent_scheduling_allowed(home=bare) is False
    assert agent_scheduling_allowed() is True


def test_a_missing_home_is_refused_and_not_created(tmp_path):
    missing = tmp_path / "no-such-profile"
    assert agent_scheduling_allowed(home=missing) is False
    assert not missing.exists()


def test_an_unreadable_config_fails_closed_even_after_it_once_allowed(tmp_path):
    home = get_hermes_home()
    _write_config(home, {"allow_agent_scheduling": True})
    assert agent_scheduling_allowed() is True
    (home / "config.yaml").write_text("cron: {allow_agent_scheduling: true\n  : [broken", encoding="utf-8")
    assert agent_scheduling_allowed() is False

    other = tmp_path / "other"
    _write_config(other, {"allow_agent_scheduling": True})
    assert agent_scheduling_allowed(home=other) is True
    (other / "config.yaml").write_text("- just\n- a list\n", encoding="utf-8")
    assert agent_scheduling_allowed(home=other) is False


def test_ctx_reads_the_plugins_profile_in_process():
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    ctx = PluginContext(PluginManifest(name="demo"), PluginManager())
    _write_config(get_hermes_home(), {"allow_agent_scheduling": False})
    assert ctx.cron_agent_scheduling_allowed() is False
    _write_config(get_hermes_home(), {"allow_agent_scheduling": True})
    assert ctx.cron_agent_scheduling_allowed() is True


HOSTED_PLUGIN = '''
from cron.plugin_api import agent_scheduling_allowed


def register(ctx):
    ctx.register_hook("post_llm_call", lambda **kw: [ctx.cron_agent_scheduling_allowed(),
                                                       type(ctx.cron_agent_scheduling_allowed()).__name__])
'''


@pytest.mark.platforms("any")  # the host is a child process
def test_a_hosted_plugin_reads_it_through_ctx(tmp_path, monkeypatch):
    from hermes_cli.plugins import PluginManager
    from tests.hermes_cli.plugin_host_support import _home_with_plugins

    home = _home_with_plugins(tmp_path / "plugins", monkeypatch, {"hostedpolicy": HOSTED_PLUGIN}, isolation="host")
    plugins_cfg = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    manager = PluginManager()
    manager.discover_and_load()
    try:
        assert manager._plugins["hostedpolicy"].error is None
        assert manager.invoke_hook("post_llm_call", session_id="s") == [[False, "bool"]]
        (home / "config.yaml").write_text(yaml.safe_dump(
            {**plugins_cfg, "cron": {"allow_agent_scheduling": True}}), encoding="utf-8")
        assert manager.invoke_hook("post_llm_call", session_id="s") == [[True, "bool"]]
    finally:
        manager.unload()
        manager._plugin_host().shutdown()


@pytest.mark.parametrize("ambient, own", [(True, False), (False, True)])
def test_ctx_reads_its_own_named_profile_not_the_ambient_one_in_process(tmp_path, monkeypatch, ambient, own):
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    default_home = tmp_path / "default"
    work_home = tmp_path / "profiles" / "work"
    _write_config(default_home, {"allow_agent_scheduling": ambient})
    _write_config(work_home, {"allow_agent_scheduling": own})
    monkeypatch.setenv("HERMES_HOME", str(default_home))

    ctx = PluginContext(PluginManifest(name="demo"), PluginManager(scope_key=str(work_home), owner_home=work_home))
    assert ctx.cron_agent_scheduling_allowed() is own
    assert agent_scheduling_allowed() is ambient


@pytest.mark.platforms("any")  # the host is a child process
@pytest.mark.parametrize("ambient, own", [(True, False), (False, True)])
def test_a_hosted_named_profile_plugin_reads_its_own_profile(tmp_path, monkeypatch, ambient, own):
    from hermes_cli import plugins as plugins_mod
    from hermes_cli.plugins import PluginManager

    default_home = tmp_path / "default"
    work_home = tmp_path / "profiles" / "work"
    plugin_dir = work_home / "plugins" / "workpolicy"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(yaml.safe_dump({"name": "workpolicy", "version": "1.0"}), encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(HOSTED_PLUGIN, encoding="utf-8")
    _write_config(default_home, {"allow_agent_scheduling": ambient})
    (work_home / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"enabled": ["workpolicy"], "isolation": "host"},
        "cron": {"allow_agent_scheduling": own}}), encoding="utf-8")
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_HOME", str(default_home))
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: bundled)

    manager = PluginManager(scope_key=str(work_home), owner_home=work_home)
    manager.discover_and_load()
    try:
        assert manager._plugins["workpolicy"].error is None
        # The caller binds no home for the work profile: the answer is still work's own setting.
        assert manager.invoke_hook("post_llm_call", session_id="s") == [[own, "bool"]]
    finally:
        manager.unload()
        manager._plugin_host().shutdown()


@pytest.mark.parametrize("has_config", [False, True])
def test_managed_toolsets_and_scheduling_agree_with_cron(tmp_path, monkeypatch, has_config):
    """Only the scheduling opt-in needs a user file, even when managed."""
    from hermes_cli import managed_scope
    from tests.cron.test_cron_memory_contract import _run_job_patches
    from tests.cron.test_scheduler import _run_owned_job

    home = tmp_path / "profile"
    home.mkdir()
    if has_config:
        _write_config(home, None)
    managed = tmp_path / "managed"
    managed.mkdir()
    settings = {
        "cron": {"allow_agent_scheduling": True},
        "agent": {"disabled_toolsets": ["memory"]},
        "platform_toolsets": {"cron": ["file", "cronjob"]},
        "known_builtin_toolsets": {"cron": ["wake"]},  # offered and declined: no back-fill
    }
    (managed / "config.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    managed_scope.invalidate_managed_cache()
    try:
        assert agent_scheduling_allowed(home=home) is has_config
        job = {"id": "managed", "name": "managed", "prompt": "hi", "model": "test-model"}
        with _run_job_patches(home) as (db, agent):
            _run_owned_job(job, home, db)
        kwargs = agent.call_args.kwargs
        assert set(kwargs["enabled_toolsets"]) == {"file", "cronjob"}
        assert "memory" in kwargs["disabled_toolsets"]
        assert ("cronjob" not in kwargs["disabled_toolsets"]) is has_config
    finally:
        monkeypatch.delenv("HERMES_MANAGED_DIR", raising=False)
        managed_scope.invalidate_managed_cache()


def test_a_frozen_worker_answers_only_for_its_own_profile(tmp_path, monkeypatch):
    from agent import safe_worker_policy

    other = tmp_path / "other"
    _write_config(other, {"allow_agent_scheduling": True})
    _write_config(get_hermes_home(), {"allow_agent_scheduling": False})
    monkeypatch.setattr(safe_worker_policy, "worker_config_snapshot",
                        lambda: {"cron": {"allow_agent_scheduling": True}})
    # Another profile's files are off limits to a frozen worker: fail closed, never its snapshot.
    assert agent_scheduling_allowed(home=other) is False
    # Its own profile (implicit or named) answers from the snapshot, as cron does in that worker.
    assert agent_scheduling_allowed() is True
    assert agent_scheduling_allowed(home=get_hermes_home()) is True


def test_agent_scheduling_allowed_does_not_hydrate_target_profile_secrets(tmp_path, monkeypatch):
    """Reading one boolean for another profile must never hydrate its secrets or run external secret sources."""
    from agent import runtime_scope
    from hermes_cli import env_loader

    other = tmp_path / "other"
    _write_config(other, {"allow_agent_scheduling": True})
    calls = []
    real_bind = runtime_scope.bind_profile_scope

    def spy_bind(home, *, hydrate_secrets=True):
        calls.append(hydrate_secrets)
        return real_bind(home, hydrate_secrets=hydrate_secrets)

    monkeypatch.setattr(runtime_scope, "bind_profile_scope", spy_bind)
    monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources",
                        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("secret sources must not run")))
    assert agent_scheduling_allowed(home=other) is True
    assert calls == [False]


def test_agent_scheduling_allowed_returns_false_on_config_backend_unavailable(tmp_path, monkeypatch):
    """ConfigBackendUnavailable inherits SystemExit; the policy check must still fail closed."""
    from hermes_cli import config_backend, config_effective

    def fail_backend(*a, **kw):
        raise config_backend.ConfigBackendUnavailable("remote config backend down")

    _write_config(get_hermes_home(), {"allow_agent_scheduling": True})
    monkeypatch.setattr(config_effective, "load_user_config_effective", fail_backend)
    assert agent_scheduling_allowed() is False
    monkeypatch.setattr(config_backend, "config_exists", fail_backend)
    assert agent_scheduling_allowed() is False
