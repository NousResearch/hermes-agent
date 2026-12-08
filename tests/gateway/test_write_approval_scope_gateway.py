"""Messaging-gateway ``/skills approval background`` and ``/memory approval background`` persist the
boolean gate and the scope into the routed profile's config.yaml, and ``/skills`` keeps answering."""

from __future__ import annotations

import pytest

import gateway.run as gateway_run
import hermes_yaml as yaml
from gateway.config import GatewayConfig
from gateway.run import GatewayRunner, _profile_runtime_scope


class _Runner(GatewayRunner):
    def __init__(self):  # skip GatewayRunner.__init__: only the dispatcher + slash mixins are exercised
        self.config = GatewayConfig(multiplex_profiles=True)

    def _session_key_for_source(self, _source):
        return "k"

    def _evict_cached_agent(self, _session_key):
        pass

    def _resolve_profile_home_for_source(self, _source):
        return getattr(self, "routed_home", gateway_run._gateway_config_home())

    async def slash(self, name: str, args: str) -> str:
        event = _Event(args)
        handled, reply = await self._hm_dispatch_canonical_command(event, event.source, "k", name)
        assert handled
        return reply


class _Event:
    def __init__(self, args: str = ""):
        self._args = args
        self.source = object()

    def get_command_args(self) -> str:
        return self._args


@pytest.fixture
def home(tmp_path, monkeypatch):
    hermes_home = tmp_path / "home"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text("agent:\n  reasoning_effort: medium\n")
    monkeypatch.setattr(gateway_run, "_hermes_home", hermes_home)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    return hermes_home


@pytest.mark.asyncio
async def test_gateway_background_sets_gate_and_scope_and_keeps_skills_reachable(home):
    runner = _Runner()
    runner.routed_home = home
    with _profile_runtime_scope(home):
        reply = await runner.slash("skills", "approval background")
        assert "set to 'on' (background writes only" in reply
        await runner.slash("memory", "approval background")
        # The boolean gate is on, so /skills review keeps answering (no "approval is off" detour).
        assert "No pending skills writes" in await runner.slash("skills", "pending")
    saved = yaml.safe_load((home / "config.yaml").read_text())
    for section in ("skills", "memory"):
        assert saved[section]["write_approval"] is True
        assert saved[section].get("write_approval_scope") == "background"
    assert saved["agent"]["reasoning_effort"] == "medium"  # unrelated keys untouched


@pytest.mark.asyncio
async def test_gateway_on_resets_scope_and_off_keeps_it(home):
    runner = _Runner()
    runner.routed_home = home
    with _profile_runtime_scope(home):
        await runner.slash("skills", "approval background")
        await runner.slash("skills", "approval on")
        assert yaml.safe_load((home / "config.yaml").read_text())["skills"].get("write_approval_scope") == "all"
        await runner.slash("skills", "approval background")
        await runner.slash("skills", "approval off")
    skills = yaml.safe_load((home / "config.yaml").read_text())["skills"]
    assert skills["write_approval"] is False
    assert skills.get("write_approval_scope") == "background"



@pytest.mark.asyncio
async def test_gateway_saves_the_mode_as_one_keyed_write(home, monkeypatch):
    """One write_config_keys call with both keys: a remote backend's one CAS edit (a locked key refuses
    all of it) and the file backend's one replacement."""
    import hermes_cli.config_backend as backend

    calls, real = [], backend.write_config_keys

    def spy(path, updates, *, exact):
        assert exact is True  # the exact-effect check rides with the one keyed write
        calls.append(dict(updates))
        return real(path, updates, exact=exact)

    monkeypatch.setattr(backend, "write_config_keys", spy)
    runner = _Runner()
    runner.routed_home = home
    with _profile_runtime_scope(home):
        await runner.slash("skills", "approval background")
    assert calls == [{"skills.write_approval_scope": "background", "skills.write_approval": True}]


@pytest.mark.asyncio
async def test_gateway_reports_a_locked_scope_and_saves_nothing(home, monkeypatch):
    """Scope locked by an upper level: the keyed write refuses the whole mode, the gate keeps its old
    value, and the reply never confirms a mode that was not saved."""
    import hermes_cli.config_backend as backend

    def locked(path, updates, **_):
        raise backend.ConfigLockedError("skills.write_approval_scope", "managed")

    monkeypatch.setattr(backend, "write_config_keys", locked)
    before = (home / "config.yaml").read_bytes()
    runner = _Runner()
    runner.routed_home = home
    with _profile_runtime_scope(home):
        reply = await runner.slash("skills", "approval on")
    assert "Failed to set skills.write_approval" in reply and "set to 'on'" not in reply
    assert "locked by the managed level" in reply  # the lock itself was reported, not a stub error
    assert "skills.write_approval was not changed." in reply
    assert (home / "config.yaml").read_bytes() == before


@pytest.mark.asyncio
async def test_gateway_confirms_a_saved_mode_when_eviction_fails(home):
    """The mode is saved before the cached agent is evicted: an eviction failure is logged, and the
    reply still confirms the saved mode (it never claims an unsaved change)."""
    runner = _Runner()
    runner.routed_home = home

    def boom(_key):
        raise RuntimeError("evict failed")

    runner._evict_cached_agent = boom
    with _profile_runtime_scope(home):
        reply = await runner.slash("skills", "approval background")
    assert "set to 'on' (background writes only" in reply
    assert yaml.safe_load((home / "config.yaml").read_text())["skills"]["write_approval_scope"] == "background"


@pytest.mark.asyncio
async def test_gateway_refuses_an_edit_after_the_pre_save_check(home, monkeypatch):
    """The gateway's keyed write validates the document it loaded: a shadowing key added after the
    pre-save check refuses the write and the reply says it was not changed."""
    import hermes_cli.write_approval_commands as wac

    path = home / "config.yaml"
    path.write_text("skills:\n  write_approval: false\n  write_approval_scope: background\n", encoding="utf-8")

    def check_then_editor_edits(subsystem, settings):
        path.write_text("skills.write_approval_scope: background\n" + path.read_text(encoding="utf-8"), encoding="utf-8")

    monkeypatch.setattr(wac, "_managed_refusal", check_then_editor_edits)
    runner = _Runner()
    runner.routed_home = home
    with _profile_runtime_scope(home):
        reply = await runner.slash("skills", "approval on")
    assert "layout" in reply and "skills.write_approval was not changed." in reply and "set to 'on'" not in reply
    assert yaml.safe_load(path.read_text())["skills"]["write_approval"] is False
