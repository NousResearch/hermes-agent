"""``hermes profile create --clone`` must not hand a new profile the source's standing command approvals.

Invariant, not snapshot: ``command_allowlist`` holds command patterns that SKIP the approval gate
(``tools.approval.save_permanent_allowlist``). Those are the SOURCE operator's decisions, granted for
the SOURCE profile's workload. A clone that inherits them silently gains a blanket bypass — e.g. a
knowledge-base bot that should only read and write documents would inherit ``execute_code`` and could
run arbitrary local Python with no prompt.

The clone starts with NO standing approvals; the operator re-grants what the new profile needs by hand.
Everything else about the clone is unchanged.

Two shapes of the key must be covered, because they need different removal mechanics:
  - a plain mapping entry (block or inline flow form)
  - an entry contributed through a YAML anchor merged in with ``<<`` — the anchor still carries the
    allowlist after the merged view is popped, so the removal has to reach the anchor itself
"""

from __future__ import annotations

from pathlib import Path

import pytest
import hermes_yaml as yaml

import hermes_constants
from hermes_cli.profiles import create_profile

_BASE_CONFIG = {
    "model": {"default": "gpt-5", "provider": "openai"},
    "memory": {"provider": "builtin"},
    "command_allowlist": ["execute_code", "script execution via -e/-c flag"],
    "gateway": {"multiplex_profiles": True, "platform_connect_timeout": 45},
    "agent": {"max_iterations": 20},
}

# A source config whose allowlist arrives through an anchor merged in with ``<<``.
# Popping only the top-level key removes the merged VIEW; the anchor still carries the
# allowlist and the clone's effective config still resolves it.
_ANCHOR_CONFIG = """defaults: &defaults
  command_allowlist:
    - execute_code
  other: keep
model:
  default: gpt-5
  provider: openai
<<: *defaults
"""

_INLINE_CONFIG = """model:
  default: gpt-5
  provider: openai
command_allowlist: [execute_code, script execution via -e/-c flag]
"""


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)
    (root / ".env").write_text("OPENAI_API_KEY=sk-model-key\n", encoding="utf-8")
    (root / "config.yaml").write_text(yaml.safe_dump(_BASE_CONFIG), encoding="utf-8")
    (root / "SOUL.md").write_text("Be helpful.", encoding="utf-8")
    return root


def _cfg(profile_dir: Path) -> dict:
    return yaml.safe_load((profile_dir / "config.yaml").read_text(encoding="utf-8"))


def _write_source_config(home, text: str) -> None:
    (home / "config.yaml").write_text(text, encoding="utf-8")


# ---------------------------------------------------------------- plain mapping entry

def test_clone_does_not_inherit_the_sources_standing_command_approvals(home):
    profile_dir = create_profile("narrow", clone_config=True, no_alias=True)

    cfg = _cfg(profile_dir)
    assert "command_allowlist" not in cfg
    # The source profile keeps its own approvals — the clone must not revoke them.
    assert "command_allowlist" in _cfg(home)


def test_clone_keeps_every_other_config_key(home):
    profile_dir = create_profile("narrow", clone_config=True, no_alias=True)

    cfg = _cfg(profile_dir)
    assert cfg["model"] == _BASE_CONFIG["model"]
    assert cfg["memory"] == _BASE_CONFIG["memory"]
    assert cfg["agent"] == _BASE_CONFIG["agent"]
    # Unrelated gateway knobs survive; only the multiplexer flag is stripped (as before).
    assert cfg["gateway"]["platform_connect_timeout"] == 45
    assert "multiplex_profiles" not in cfg["gateway"]
    assert (profile_dir / "SOUL.md").read_text(encoding="utf-8") == "Be helpful."


def test_clone_all_also_drops_the_allowlist(home):
    profile_dir = create_profile("full", clone_all=True, no_alias=True)

    assert "command_allowlist" not in _cfg(profile_dir)


def test_source_without_an_allowlist_is_unaffected(home):
    cfg = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    cfg.pop("command_allowlist")
    (home / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    profile_dir = create_profile("narrow", clone_config=True, no_alias=True)

    assert "command_allowlist" not in _cfg(profile_dir)
    assert _cfg(profile_dir)["model"] == _BASE_CONFIG["model"]


# ---------------------------------------------------------------- inline flow form

def test_clone_removes_an_inline_flow_allowlist(home):
    _write_source_config(home, _INLINE_CONFIG)

    profile_dir = create_profile("narrow", clone_config=True, no_alias=True)

    assert "command_allowlist" not in _cfg(profile_dir)
    assert _cfg(profile_dir)["model"]["default"] == "gpt-5"


def test_clone_all_removes_an_inline_flow_allowlist(home):
    _write_source_config(home, _INLINE_CONFIG)

    profile_dir = create_profile("full", clone_all=True, no_alias=True)

    assert "command_allowlist" not in _cfg(profile_dir)


# ---------------------------------------------------------------- anchor / merge key

def test_clone_removes_an_allowlist_contributed_by_a_yaml_anchor(home):
    """The anchor still carries the allowlist after the merged view is popped."""
    _write_source_config(home, _ANCHOR_CONFIG)

    profile_dir = create_profile("narrow", clone_config=True, no_alias=True)

    cfg = _cfg(profile_dir)
    assert not cfg.get("command_allowlist")
    # The rest of the anchored mapping survives the removal.
    assert cfg["defaults"]["other"] == "keep"
    assert cfg["model"]["default"] == "gpt-5"


def test_clone_all_removes_an_allowlist_contributed_by_a_yaml_anchor(home):
    _write_source_config(home, _ANCHOR_CONFIG)

    profile_dir = create_profile("full", clone_all=True, no_alias=True)

    cfg = _cfg(profile_dir)
    assert not cfg.get("command_allowlist")
    assert cfg["defaults"]["other"] == "keep"
    assert cfg["model"]["default"] == "gpt-5"


def test_anchor_source_config_keeps_its_own_allowlist(home):
    """Removing the allowlist from the clone must not touch the source profile's file."""
    _write_source_config(home, _ANCHOR_CONFIG)

    create_profile("narrow", clone_config=True, no_alias=True)

    assert _cfg(home).get("command_allowlist") == ["execute_code"]
