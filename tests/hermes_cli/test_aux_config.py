"""Tests for the auxiliary-model configuration UI in ``hermes model``.

Covers the helper functions:
  - ``_save_aux_choice`` writes to config.yaml without touching main model config
  - ``_reset_aux_to_auto`` clears routing fields but preserves timeouts
  - ``_format_aux_current`` renders current task config for the menu
  - ``_AUX_TASKS`` stays in sync with ``DEFAULT_CONFIG["auxiliary"]``

These are pure-function tests — the interactive menu loops are not covered
here (they're stdin-driven curses prompts).
"""

from __future__ import annotations

from hermes_cli.config import load_config
from hermes_cli.main_provider_setup import _DELEGATION_TASK_KEY, _delegation_cfg_as_task, _format_aux_current, _reset_aux_to_auto, _save_aux_choice

# ── Default config ──────────────────────────────────────────────────────────

# ── _format_aux_current ─────────────────────────────────────────────────────

# ── _save_aux_choice ────────────────────────────────────────────────────────

def test_save_aux_choice_persists_to_config_yaml(tmp_path, monkeypatch):
    """Saving a task writes provider/model/base_url/api_key to auxiliary.<task>."""
    from pathlib import Path
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / ".hermes").mkdir(exist_ok=True)

    _save_aux_choice(
        "vision", provider="openrouter", model="google/gemini-2.5-flash",
    )
    cfg = load_config()
    v = cfg["auxiliary"]["vision"]
    assert v["provider"] == "openrouter"
    assert v["model"] == "google/gemini-2.5-flash"
    assert v["base_url"] == ""
    assert v["api_key"] == ""

# ── _reset_aux_to_auto ──────────────────────────────────────────────────────

# ── Menu dispatch ───────────────────────────────────────────────────────────

# ── Delegation entry (top-level `delegation.*`, not `auxiliary.*`) ──────────

def _isolate_home(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / ".hermes").mkdir(exist_ok=True)

def test_save_delegation_writes_top_level_section(tmp_path, monkeypatch):
    """Delegation picks write to delegation.*, never auxiliary.delegation."""
    _isolate_home(tmp_path, monkeypatch)

    _save_aux_choice(
        _DELEGATION_TASK_KEY, provider="openrouter", model="google/gemini-3-flash",
    )
    cfg = load_config()
    d = cfg["delegation"]
    assert d["provider"] == "openrouter"
    assert d["model"] == "google/gemini-3-flash"
    assert d["base_url"] == ""
    assert d["api_key"] == ""
    aux = cfg.get("auxiliary", {})
    entry = aux.get("delegation", {}) if isinstance(aux, dict) else {}
    assert not (isinstance(entry, dict) and entry.get("provider")), (
        "delegation routing leaked into auxiliary.delegation"
    )

def test_save_delegation_auto_stores_empty_provider(tmp_path, monkeypatch):
    """'auto' (inherit parent) persists as empty strings — never the literal
    'auto', which delegate_tool would resolve as a provider name."""
    _isolate_home(tmp_path, monkeypatch)

    _save_aux_choice(_DELEGATION_TASK_KEY, provider="openrouter", model="m")
    _save_aux_choice(_DELEGATION_TASK_KEY, provider="auto", model="", base_url="", api_key="")
    cfg = load_config()
    d = cfg["delegation"]
    assert d["provider"] == ""
    assert d["model"] == ""
    assert d["base_url"] == ""
    assert d["api_key"] == ""

def test_reset_aux_clears_delegation_routing_preserves_settings(tmp_path, monkeypatch):
    """Reset-all clears delegation provider/model/base_url/api_key but leaves
    non-routing delegation settings (max_concurrent_children, etc.) alone."""
    from hermes_cli.config import load_config as _lc, save_config

    _isolate_home(tmp_path, monkeypatch)

    cfg = _lc()
    cfg.setdefault("delegation", {})
    cfg["delegation"].update(
        {"provider": "openrouter", "model": "x", "max_concurrent_children": 7}
    )
    save_config(cfg)

    n = _reset_aux_to_auto()
    assert n >= 1

    cfg = _lc()
    d = cfg["delegation"]
    assert d["provider"] == ""
    assert d["model"] == ""
    assert d["max_concurrent_children"] == 7

def test_delegation_cfg_as_task_projection():
    """Projection renders empty provider as auto via _format_aux_current."""
    assert _format_aux_current(_delegation_cfg_as_task({})) == "auto"
    shaped = _delegation_cfg_as_task(
        {"delegation": {"provider": "nous", "model": "Hermes-4.5"}}
    )
    assert _format_aux_current(shaped) == "nous · Hermes-4.5"
    # Non-dict delegation section must not crash
    assert _format_aux_current(_delegation_cfg_as_task({"delegation": "bogus"})) == "auto"


def test_picker_provider_switch_drops_old_endpoint_credentials(tmp_path, monkeypatch):
    """Picking a new provider must not leave the old endpoint's key_env/api_mode behind: the aux
    resolver hands them to whatever provider the block now names (#141832)."""
    import hermes_yaml as yaml
    from agent.auxiliary_client import _resolve_task_provider_model
    _isolate_home(tmp_path, monkeypatch)
    monkeypatch.setenv("OLD_ENDPOINT_KEY", "sk-old-endpoint")
    (tmp_path / ".hermes" / "config.yaml").write_text(yaml.safe_dump({"auxiliary": {"vision": {
        "provider": "custom", "base_url": "https://api.openai.com/v1",
        "key_env": "OLD_ENDPOINT_KEY", "api_mode": "codex_responses"}}}))

    _save_aux_choice("vision", provider="anthropic", model="claude-haiku-4-5")

    assert _resolve_task_provider_model("vision") == ("anthropic", "claude-haiku-4-5", None, None, None)


# ── Video slot ──────────────────────────────────────────────────────────────

def test_video_slot_is_wired_through_the_aux_task_lists():
    """Video is a canonical auxiliary slot: served by the dashboard next to Vision, listed by the
    `hermes model` picker, and backed by a DEFAULT_CONFIG["auxiliary"] block."""
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from hermes_cli.main_provider_setup import _AUX_TASKS
    from hermes_cli.web_server_config import _AUX_TASK_SLOTS, _aux_task_slots

    assert "video" in _AUX_TASK_SLOTS
    assert _AUX_TASK_SLOTS.index("video") == _AUX_TASK_SLOTS.index("vision") + 1
    assert "video" in _aux_task_slots()
    assert "video" in [task for task, _name, _desc in _AUX_TASKS]
    assert DEFAULT_CONFIG["auxiliary"]["video"]["provider"] == "auto"


def test_video_slot_choice_persists_to_config_yaml(tmp_path, monkeypatch):
    """Picking a backend for the Video slot writes auxiliary.video.* without touching Vision."""
    _isolate_home(tmp_path, monkeypatch)

    _save_aux_choice(
        "video", provider="custom", model="gemini-auto", base_url="http://127.0.0.1:1/v1",
    )
    cfg = load_config()
    v = cfg["auxiliary"]["video"]
    assert v["provider"] == "custom"
    assert v["model"] == "gemini-auto"
    assert v["base_url"] == "http://127.0.0.1:1/v1"
    assert cfg["auxiliary"]["vision"]["provider"] == "auto"
    assert cfg["auxiliary"]["vision"]["model"] == ""
