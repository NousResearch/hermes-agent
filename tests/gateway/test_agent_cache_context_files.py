"""Editing SOUL.md or a project context file must rebuild the gateway's cached agent.

The cached AIAgent freezes its system prompt at build time (identity from SOUL.md, rules from
AGENTS.md / CLAUDE.md / .cursorrules). The cache signature must therefore see those files:
otherwise a gateway chat keeps answering with the old prompt after the user edits SOUL.md
(#179375)."""

import os
import threading
from types import SimpleNamespace


def _make_turn(tmp_path, monkeypatch):
    from gateway.run import GatewayRunner
    from gateway.run_turn_runner import TurnRunner

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    # A real gateway home is initialized at startup (default SOUL.md + dirs); the turn init creates
    # the default SOUL.md on first use, so seed it here to keep the digest stable across calls.
    soul = tmp_path / "SOUL.md"
    if not soul.exists():
        soul.write_text("default identity\n", encoding="utf-8")
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._agent_cache = {}
    runner._agent_cache_lock = threading.Lock()
    runner._refresh_fallback_model = lambda: None
    runner._idle_compact_after_for_source = lambda *_: 0
    runner._enforce_agent_cache_cap = lambda: None
    ctx = SimpleNamespace(session_key="gateway-chat", session_id="chat", source=None, _interrupt_depth=0,
                          user_config={}, enabled_toolsets=[], interim_assistant_messages_enabled=False)
    turn = TurnRunner(runner, ctx)
    route = {"model": "test-model", "runtime": {"provider": "openrouter", "base_url": "", "api_mode": ""}}
    return turn, route


def _resolve(turn, route):
    return turn._resolve_turn_agent(route, "gateway", "", 10, None, {})


def _stub_fresh_build(turn):
    fresh = SimpleNamespace(model="test-model", compression_idle_compact_after_seconds=0)
    turn._build_fresh_agent = lambda *a, **k: fresh
    turn._release_evicted_agent = lambda *a, **k: None
    return fresh


def test_editing_soul_md_rebuilds_the_cached_agent(tmp_path, monkeypatch):
    soul = tmp_path / "SOUL.md"
    soul.write_text("Always answer in haiku.\n", encoding="utf-8")
    turn, route = _make_turn(tmp_path, monkeypatch)
    first = _stub_fresh_build(turn)
    agent, reused = _resolve(turn, route)
    assert reused is False and agent is first
    # Seed the cache with an agent built for the current SOUL.md, then confirm it is reused.
    _, reused = _resolve(turn, route)
    assert reused is True, "unchanged context files must keep the cached agent"

    soul.write_text("Answer in plain English.\n", encoding="utf-8")
    fresh = _stub_fresh_build(turn)
    agent, reused = _resolve(turn, route)
    assert reused is False, "editing SOUL.md must rebuild the cached agent (frozen system prompt)"
    assert agent is fresh


def test_editing_project_context_file_rebuilds_the_cached_agent(tmp_path, monkeypatch):
    agents_md = tmp_path / "AGENTS.md"
    agents_md.write_text("Use tabs.\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    turn, route = _make_turn(tmp_path, monkeypatch)
    _stub_fresh_build(turn)
    _resolve(turn, route)
    _, reused = _resolve(turn, route)
    assert reused is True

    agents_md.write_text("Use two spaces.\n", encoding="utf-8")
    fresh = _stub_fresh_build(turn)
    agent, reused = _resolve(turn, route)
    assert reused is False, "editing AGENTS.md must rebuild the cached agent"
    assert agent is fresh


def test_fingerprint_changes_on_same_size_same_mtime_edit(tmp_path):
    from agent.context_file_sources import context_identity_fingerprint

    soul = tmp_path / "SOUL.md"
    soul.write_text("abc\n", encoding="utf-8")
    before = context_identity_fingerprint(cwd=str(tmp_path), home_override=tmp_path)
    stat = soul.stat()
    soul.write_text("abd\n", encoding="utf-8")
    os.utime(soul, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    after = context_identity_fingerprint(cwd=str(tmp_path), home_override=tmp_path)
    assert before != after


def test_fingerprint_follows_loaded_context_type_not_shadowed_file(tmp_path, monkeypatch):
    from agent.context_file_sources import context_identity_fingerprint

    monkeypatch.chdir(tmp_path)
    (tmp_path / "AGENTS.override.md").write_text("", encoding="utf-8")
    agents_md = tmp_path / "AGENTS.md"
    agents_md.write_text("rule one\n", encoding="utf-8")
    shadowed = tmp_path / "CLAUDE.md"
    shadowed.write_text("shadowed\n", encoding="utf-8")

    before = context_identity_fingerprint(cwd=str(tmp_path), home_override=tmp_path)
    agents_md.write_text("rule two\n", encoding="utf-8")
    after_agents_edit = context_identity_fingerprint(cwd=str(tmp_path), home_override=tmp_path)
    assert after_agents_edit != before, "the empty override must not hide the loaded AGENTS.md"

    shadowed.write_text("still shadowed\n", encoding="utf-8")
    assert context_identity_fingerprint(cwd=str(tmp_path), home_override=tmp_path) == after_agents_edit


def test_fingerprint_can_ignore_soul_and_project_files(tmp_path):
    from agent.context_file_sources import context_identity_fingerprint

    soul = tmp_path / "SOUL.md"
    soul.write_text("one\n", encoding="utf-8")
    agents_md = tmp_path / "AGENTS.md"
    agents_md.write_text("rules\n", encoding="utf-8")
    digest = context_identity_fingerprint(cwd=str(tmp_path), home_override=tmp_path,
                                         include_project=False, include_soul=False)
    soul.write_text("two\n", encoding="utf-8")
    agents_md.write_text("other rules\n", encoding="utf-8")
    assert context_identity_fingerprint(cwd=str(tmp_path), home_override=tmp_path,
                                        include_project=False, include_soul=False) == digest
