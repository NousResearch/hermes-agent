"""Hypothesis property tests for attempt ownership, feasibility, and user-anchor helpers (zero mocks)."""

from __future__ import annotations

from types import SimpleNamespace

from hypothesis import given
from hypothesis import strategies as st

from agent.compaction.transcript_anchors import (
    _ensure_compressed_has_user_turn,
    _is_real_user_message,
    _pruned_skill_reload_notice,
    _stamp_scoped_twins,
    conversation_history_after_compression,
)
from agent.compaction.attempt import (
    _claim_compressor_attempt, _compressor_attempt_is_current, _snapshot_compressor_attempt_state,
)
from agent.compaction._feasibility import _direct_messages_for_pre_compress_memory, _emit_feasibility_notice


class _PluginEngine:
    """A plain third-party engine: its attempt ownership is kept beside it."""


@given(n_claims=st.integers(min_value=2, max_value=10))
def test_only_latest_claimed_attempt_is_current(n_claims: int):
    comp = _PluginEngine()
    tokens = [_claim_compressor_attempt(comp) for _ in range(n_claims)]
    for t in tokens[:-1]:
        assert not _compressor_attempt_is_current(comp, t)
    assert _compressor_attempt_is_current(comp, tokens[-1])


@given(
    n_user=st.integers(min_value=0, max_value=5),
    n_tool=st.integers(min_value=0, max_value=5),
)
def test_direct_messages_for_pre_compress_memory_excludes_tools_and_system(n_user: int, n_tool: int):
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(n_user):
        msgs.append({"role": "user", "content": f"u{i}"})
        msgs.append({"role": "assistant", "content": f"a{i}"})
    for j in range(n_tool):
        msgs.append({"role": "tool", "tool_call_id": f"t{j}", "content": "res"})
    out = _direct_messages_for_pre_compress_memory(msgs)
    assert all(m["role"] in {"user", "assistant"} for m in out)
    assert len(out) == 2 * n_user


@given(msg=st.text(min_size=1, max_size=80))
def test_emit_feasibility_notice_dedupes_identical_messages(msg: str):
    emitted: list[str] = []
    agent = SimpleNamespace(_emit_warning=emitted.append, _last_feasibility_notice=None)
    _emit_feasibility_notice(agent, msg)
    _emit_feasibility_notice(agent, msg)
    assert emitted == [msg]


@given(
    user_text=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789 ", min_size=1, max_size=80).filter(str.strip),
)
def test_ensure_compressed_has_user_turn_inserts_or_preserves_anchor(user_text: str):
    orig = [{"role": "user", "content": user_text}, {"role": "assistant", "content": "ok"}]
    compressed = [{"role": "assistant", "content": "summary"}]
    outcome = _ensure_compressed_has_user_turn(orig, compressed)
    assert outcome in {"inserted", "merged"}
    assert any(_is_real_user_message(m) for m in compressed)
    assert _ensure_compressed_has_user_turn(orig, compressed) == "already_present"


@given(
    skills=st.lists(
        st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=1, max_size=20),
        min_size=1,
        max_size=5,
        unique=True,
    )
)
def test_pruned_skill_reload_notice_lists_every_pruned_skill(skills: list[str]):
    from agent.compaction.stubs import _skill_pruned_marker
    import agent.compaction.skills as _skills
    from unittest.mock import patch

    with patch.object(_skills, "_pruned_skill_availability", lambda: (set(skills), set())):
        msgs = [{"role": "user", "content": "\n".join(_skill_pruned_marker(s) for s in skills)}]
        notice = _pruned_skill_reload_notice(msgs)
    for s in skills:
        assert s in notice


@given(in_place=st.booleans())
def test_conversation_history_after_compression_respects_in_place_flag(in_place: bool):
    agent = SimpleNamespace(_last_compaction_in_place=in_place)
    msgs = [{"role": "user", "content": "hi"}]
    out = conversation_history_after_compression(agent, msgs)
    if in_place:
        assert out == msgs
        assert out is not msgs
    else:
        assert out is None


def test_snapshot_compressor_attempt_state_returns_dict():
    comp = SimpleNamespace(compression_count=3)
    snap = _snapshot_compressor_attempt_state(comp)
    assert isinstance(snap, dict)


def test_stamp_scoped_twins_is_safe_on_empty_lists():
    assert _stamp_scoped_twins([], {}) is None


# --- pruned-skill availability validation (#131487) ---------------------------------------------------------


def _availability(monkeypatch, available: set[str] | None, skill_md_paths: set[str] | None = None):
    """Pin the availability snapshot: ``None`` models a discovery failure, a set the loadable names."""
    import agent.compaction.skills as _skills

    snapshot = None if available is None else (available, skill_md_paths or set())
    monkeypatch.setattr(_skills, "_pruned_skill_availability", lambda: snapshot)
    return _skills


def _skill_view_pair(call_id: str, name: str) -> list[dict]:
    import json

    return [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function",
             "function": {"name": "skill_view", "arguments": json.dumps({"name": name})}}]},
        {"role": "tool", "tool_call_id": call_id, "content": "instructions " + "x" * 6000},
    ]


def test_loadable_skill_names_fail_open_when_discovery_raises(monkeypatch):
    """Discovery raising keeps every candidate name instead of silently dropping real notices."""
    import agent.compaction.skills as _skills
    import tools.skills_tool as _st

    def _boom(*args, **kwargs):
        raise RuntimeError("catalog unavailable")

    monkeypatch.setattr(_st, "find_all_skills", _boom)
    assert _skills._pruned_skill_availability() is None
    names = ["alpha", "03-fine-tuning/beta", "plug:live"]
    assert _skills._loadable_skill_names(names) == names


def test_loadable_skill_names_drops_missing_and_disabled_keeps_valid(monkeypatch):
    """A confirmed-missing name and a disabled name (absent from the catalog) are dropped; a valid one is kept."""
    _skills = _availability(monkeypatch, {"alpha", "03-fine-tuning/beta"})
    out = _skills._loadable_skill_names(["alpha", "ghost", "disabled-one", "03-fine-tuning/beta"])
    assert out == ["alpha", "03-fine-tuning/beta"]


def test_loadable_skill_names_preserves_qualified_and_path_forms(monkeypatch):
    """``plugin:skill`` and exact-path lookup forms survive; only confirmed-missing ones drop."""
    _skills = _availability(monkeypatch, {"beta", "03-fine-tuning/beta", "plug:live"})
    out = _skills._loadable_skill_names(["plug:live", "03-fine-tuning/beta", "plug:gone"])
    assert out == ["plug:live", "03-fine-tuning/beta"]


def test_loadable_skill_names_plugin_registry_down_falls_back_to_local_path(monkeypatch):
    """When the plugin registry itself is unavailable, a qualified name still passes via its local ``ns/bare`` path."""
    import agent.compaction.skills as _skills
    import hermes_cli.plugins as _plugins

    def _boom():
        raise RuntimeError("plugins down")

    monkeypatch.setattr(_plugins, "discover_plugins", _boom)
    monkeypatch.setattr(_skills, "_pruned_skill_availability", lambda: ({"ns/bare"}, set()))
    assert _skills._loadable_skill_names(["ns:bare", "ns:missing"]) == ["ns:bare"]


def test_loadable_skill_names_matches_path_forms_against_located_skill_files(monkeypatch):
    """A relative path (``dir/name``), a flat ``name.md`` and an absolute skill dir are load names the
    catalog itself does not list, so they are matched against the located SKILL.md files instead."""
    located = {
        "/Users/me/.hermes/skills/03-fine-tuning/axolotl/SKILL.md",
        "/Users/me/.hermes/skills/legacy-notes.md",
        "/opt/extra/gpu/SKILL.md",
    }
    _skills = _availability(monkeypatch, {"axolotl", "gpu"}, located)
    out = _skills._loadable_skill_names([
        "03-fine-tuning/axolotl", "legacy-notes", "legacy-notes.md", "/opt/extra/gpu",
        "03-fine-tuning/ghost", "notes/legacy-notes",
    ])
    assert out == ["03-fine-tuning/axolotl", "legacy-notes", "legacy-notes.md", "/opt/extra/gpu"]


def test_reload_notice_does_not_resurrect_a_dropped_marker(monkeypatch):
    """A name absent from the catalog is dropped from the notice and stays dropped on repeated compactions."""
    _skills = _availability(monkeypatch, {"live-skill"})
    from agent.compaction.stubs import _skill_pruned_marker

    msgs = [{"role": "user", "content": _skill_pruned_marker("live-skill") + "\n" + _skill_pruned_marker("dead-skill")}]
    first = _pruned_skill_reload_notice(msgs)
    assert "live-skill" in first and "dead-skill" not in first
    # Next compaction sees the previous notice as transcript text: the dead marker must not come back.
    second = _pruned_skill_reload_notice([{"role": "user", "content": first}])
    assert "dead-skill" not in second


def test_fallback_summary_filters_missing_names_and_does_not_resurrect_them(monkeypatch):
    """The deterministic fallback validates the combined ghosted + previous-summary names (one snapshot)."""
    from agent.compaction.context_compressor import ContextCompressor

    _skills = _availability(monkeypatch, {"live-skill"})
    comp = ContextCompressor(model="test-model", config_context_length=100_000, quiet_mode=True)
    turns = _skill_view_pair("c1", "live-skill") + _skill_view_pair("c2", "dead-skill")
    comp._previous_summary = (
        "## Pruned Skills\n" + _skills._skill_pruned_marker("dead-skill"))
    summary = comp._build_static_fallback_summary(turns, reason="test outage")
    assert "skill_view(name='live-skill')" in summary
    assert "skill_view(name='dead-skill')" not in summary
    # Repeat compaction carrying the filtered summary forward: still no resurrection.
    comp2 = ContextCompressor(model="test-model", config_context_length=100_000, quiet_mode=True)
    comp2._previous_summary = summary
    again = comp2._build_static_fallback_summary([], reason="test outage")
    assert "skill_view(name='dead-skill')" not in again


def test_fallback_summary_fail_open_keeps_names_when_discovery_raises(monkeypatch):
    import agent.compaction.skills as _skills
    import tools.skills_tool as _st

    monkeypatch.setattr(_st, "find_all_skills", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
    from agent.compaction.context_compressor import ContextCompressor

    comp = ContextCompressor(model="test-model", config_context_length=100_000, quiet_mode=True)
    turns = _skill_view_pair("c1", "fabricated-skill")
    summary = comp._build_static_fallback_summary(turns, reason="test outage")
    assert "skill_view(name='fabricated-skill')" in summary
