from __future__ import annotations

import logging
from types import MappingProxyType

import pytest

from hermes_cli.plugins import (
    PluginContext,
    PluginManager,
    PluginManifest,
)


def _context(manager: PluginManager, name: str = "example-plugin") -> PluginContext:
    return PluginContext(
        PluginManifest(name=name, key=name, source="user"),
        manager,
    )


def _saved(stub: str) -> str:
    from session_rules.media import spillover_names_in_text
    from tools.results import get_spillover_dir
    (name,) = spillover_names_in_text(stub)
    return (get_spillover_dir() / name).read_text(encoding="utf-8")


def test_registration_validates_stable_id_position_budget_and_duplicates():
    manager = PluginManager()
    ctx = _context(manager)

    for invalid_id in ("", "UPPER.case", "has space", "line\nbreak", "x" * 129):
        with pytest.raises(ValueError):
            ctx.register_system_prompt_section(invalid_id, "content")

    with pytest.raises(ValueError):
        ctx.register_system_prompt_section("example.rules", "content", position="priority-17")
    with pytest.raises(ValueError):
        ctx.register_system_prompt_section("example.rules", "content", max_chars=0)

    ctx.register_system_prompt_section("example.rules", "content")
    with pytest.raises(ValueError, match="already registered"):
        _context(manager, "other-plugin").register_system_prompt_section(
            "example.rules", "other content"
        )


def test_render_is_deterministic_bounded_and_session_info_is_read_only():
    manager = PluginManager()
    ctx = _context(manager)
    observed = []

    def render_b(info):
        observed.append(info)
        with pytest.raises(TypeError):
            info["session_id"] = "changed"
        return "B"

    ctx.register_system_prompt_section("example.z", render_b, max_chars=4)
    ctx.register_system_prompt_section("example.a", "A", max_chars=4)
    ctx.register_system_prompt_section("example.too-large", "12345", max_chars=4)

    rendered = manager.render_system_prompt_sections({"session_id": "session-1"})

    assert [item.id for item in rendered] == ["example.a", "example.too-large", "example.z"]
    assert (rendered[0].content, rendered[2].content) == ("A", "B")
    assert _saved(rendered[1].content) == "12345\n"
    assert isinstance(observed[0], MappingProxyType)
    assert observed[0]["session_id"] == "session-1"


def test_render_fails_open_for_callback_failure_wrong_type(caplog):
    manager = PluginManager()
    ctx = _context(manager)

    def boom(_info):
        raise RuntimeError("plugin exploded")

    ctx.register_system_prompt_section("example.boom", boom)
    ctx.register_system_prompt_section("example.wrong", lambda _info: {"not": "text"})
    ctx.register_system_prompt_section("example.good", "kept")

    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        rendered = manager.render_system_prompt_sections({})

    assert [item.id for item in rendered] == ["example.good"]
    assert "plugin exploded" in caplog.text
    assert "returned dict, not str" in caplog.text


def test_a_large_section_gives_way_to_small_ones_and_leaves_its_file():
    """#165919: the shared limit is not spent in ID order, and the same text renders the same bytes."""
    manager = PluginManager()
    ctx = _context(manager)
    ctx.register_system_prompt_section("a.huge", "h" * 900_000)
    small = {f"b.small-{i:02d}": f"{i}" * 6_000 for i in range(3)}
    for section_id, text in small.items():
        ctx.register_system_prompt_section(section_id, text)

    rendered = manager.render_system_prompt_sections({}, 200_000)

    assert [item.id for item in rendered] == ["a.huge", *small]
    assert {item.id: item.content for item in rendered[1:]} == small
    assert "example-plugin" in rendered[0].content and "900,000" in rendered[0].content
    assert _saved(rendered[0].content) == "h" * 900_000 + "\n"
    assert manager.render_system_prompt_sections({}, 200_000) == rendered


def test_config_pins_the_shared_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("plugins:\n  system_prompt_sections_max_chars: 3000\n")
    manager = PluginManager()
    _context(manager).register_system_prompt_section("a.rules", "r" * 5_000)
    assert "is not shown" in manager.render_system_prompt_sections({}, 200_000)[0].content
