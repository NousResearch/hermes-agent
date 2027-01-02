"""Mobile script defaults are resolved once, when the job is created."""
import json

import pytest

from cron.scheduler import _resolve_delivery_targets
from cron.scheduler_preflight import _preflight_check_delivery
from gateway.platform_registry import PlatformEntry, platform_registry
from gateway.session_context import clear_session_vars, set_session_vars
from gateway.session_surface import surface_turn_scope
from tests.tools.cronjob_approval_support import _asking, cron_store_env
from tools.cronjob_tools import cronjob


@pytest.fixture
def cron_store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda *a, **kw: None)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "check.py").write_text("print('ok')\n")
    yield from cron_store_env(tmp_path, monkeypatch)


@pytest.fixture
def create_job(tmp_path, cron_store):
    scope = platform_registry.current_scope_key()

    def create(*, kind="mobile", settings=None, connected=lambda cfg: True, deliver=None, script=True, platform="local",
               destination=True, approve=False):
        push = {"script_cron_default": True} if settings is None else settings
        (tmp_path / "config.yaml").write_text(json.dumps({"platforms": {"push": push}}))
        # The connector supplies a home via pairing, even without one in config.yaml.
        seed = {"home_channel": {"chat_id": "device"}} if destination else None
        entry = PlatformEntry(name="push", label="Push", adapter_factory=lambda cfg: None,
                              check_fn=lambda: True, is_connected=connected,
                              env_enablement_fn=lambda: seed)
        platform_registry.register(entry, scope=scope)
        tokens = set_session_vars(platform=platform, chat_id="local-test", session_id="local-test")
        try:
            with surface_turn_scope({"client": {"kind": kind, "name": "test"}}):
                task = {"no_agent": True, "script": "check.py"} if script else {"prompt": "Check the weather"}
                result = json.loads(cronjob(action="create", schedule="every 1h", deliver=deliver,
                                            approve=approve, **task))
            assert result["success"], result
            return cron_store.get_job(result["job_id"])
        finally:
            clear_session_vars(tokens)

    try:
        yield create
    finally:
        platform_registry.unregister("push", scope=scope)


def test_mobile_script_keeps_chat_and_adds_one_push(create_job, monkeypatch):
    asked = _asking(monkeypatch, "once")
    job = create_job(approve=True)
    assert len(asked) == 1
    assert "this chat" in asked[0][1] and "push" in asked[0][1]
    assert _preflight_check_delivery(job) is None
    assert [(t["platform"], t["chat_id"]) for t in _resolve_delivery_targets(job)] == [
        ("local", "local-test"), ("push", "device")]


def test_changing_the_default_only_affects_new_jobs(create_job, cron_store):
    first = create_job()
    assert create_job(settings={})["deliver"] == "origin"
    assert cron_store.get_job(first["id"])["deliver"] == "origin,push"


def _unavailable(cfg):
    raise OSError("push pairing unavailable")


@pytest.mark.parametrize("options", [
    {"settings": {}}, {"settings": {"enabled": False, "script_cron_default": True}},
    {"settings": {"script_cron_default": False}}, {"settings": {"script_cron_default": "false"}},
    {"destination": False}, {"connected": lambda cfg: False}, {"connected": None},
    {"settings": {"enabled": True, "script_cron_default": True}, "connected": _unavailable},
    {"kind": "desktop"},
    {"script": False}, {"platform": "telegram"}, {"deliver": "origin"}, {"deliver": "local"},
    {"deliver": "push"}, {"deliver": "origin,push"},
])
def test_mobile_default_preserves_other_delivery_choices(create_job, options):
    assert create_job(**options)["deliver"] == options.get("deliver", "origin")
