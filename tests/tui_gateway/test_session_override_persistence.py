"""Explicit session-scoped overrides survive idle reaping (PR #98901).

A `config.set model|reasoning --session` for a non-live session persists a
`session_override` marker into the row's model_config. On resume that marker
must beat the Bot Mode / follow-profile exemptions in
`_stored_session_runtime_overrides`, or the pin is silently dropped.
"""
import json

from tui_gateway import server


def _row(**kw):
    base = {"id": "s1", "title": "chat", "model": "old-model", "model_config": {}}
    base.update(kw)
    return base


def test_row_has_explicit_override():
    assert server._row_has_explicit_override(None) is False
    assert server._row_has_explicit_override(_row()) is False
    marked = _row(model_config=json.dumps({"session_override": True, "model": "m"}))
    assert server._row_has_explicit_override(marked) is True
    # dict form (not just JSON text) also counts
    assert server._row_has_explicit_override(
        _row(model_config={"session_override": True})) is True
    # per-leg form: either leg alone counts
    assert server._row_has_explicit_override(
        _row(model_config={"session_override": {"reasoning": True}})) is True
    assert server._row_has_explicit_override(
        _row(model_config={"session_override": {}})) is False


def test_explicit_override_beats_room_plumbing_exemption():
    """A Bot Mode plumbing row with an explicit pin still restores the pin."""
    row = _row(model="pinned-model", model_config=json.dumps({
        "room_plumbing": True,
        "session_override": True,
        "model": "pinned-model",
        "provider": "nous",
    }))
    overrides = server._stored_session_runtime_overrides(row)
    assert overrides.get("model_override", {}).get("model") == "pinned-model"
    assert overrides.get("provider_override") == "nous"


def test_explicit_override_beats_follow_profile_exemption():
    """A follow-profile canonical row with an explicit pin still restores the pin."""
    row = _row(title="Bot Chat", model="pinned-model", model_config=json.dumps({
        "follow_profile_config": True,
        "session_override": True,
        "model": "pinned-model",
        "provider": "nous",
    }))
    overrides = server._stored_session_runtime_overrides(row)
    assert overrides.get("model_override", {}).get("model") == "pinned-model"


def test_no_marker_no_override_for_exempt_rows():
    """Without the marker the exemptions still apply (no behavior change)."""
    row = _row(model_config=json.dumps({"room_plumbing": True, "model": "m"}))
    assert server._stored_session_runtime_overrides(row) == {}


def test_reasoning_only_leg_restores_only_reasoning_on_exempt_row():
    """A reasoning-only pin on a plumbing row restores reasoning; the model still
    follows the profile (a stale model leg must not pin it)."""
    row = _row(model="stored-model", model_config=json.dumps({
        "room_plumbing": True,
        "session_override": {"reasoning": True},
        "model": "stored-model",
        "provider": "nous",
        "reasoning_config": {"enabled": True, "effort": "high"},
        "service_tier": "priority",
    }))
    overrides = server._stored_session_runtime_overrides(row)
    assert overrides == {"reasoning_config_override": {"enabled": True, "effort": "high"}}


def test_model_only_leg_restores_only_model_on_exempt_row():
    row = _row(model="pinned-model", model_config=json.dumps({
        "room_plumbing": True,
        "session_override": {"model": True},
        "model": "pinned-model",
        "provider": "nous",
        "reasoning_config": {"enabled": True, "effort": "high"},
    }))
    overrides = server._stored_session_runtime_overrides(row)
    assert overrides.get("model_override", {}).get("model") == "pinned-model"
    assert "reasoning_config_override" not in overrides
