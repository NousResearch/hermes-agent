"""Tests for generative ``/theme`` support."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from hermes_cli import themes as theme_mod
from hermes_cli.slash_exec import CommandContext, execute_command


@pytest.fixture()
def hermes_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _contrast(theme: dict, mode: str) -> float:
    palette = theme["palettes"][mode]
    return theme_mod._contrast(
        palette["background"]["hex"], palette["midground"]["hex"]
    )


def test_generate_emits_light_and_dark_palettes(hermes_home: Path):
    theme = theme_mod.generate_theme("sunset gradient")
    assert set(theme["palettes"]) == {"light", "dark"}
    assert theme["mode"] in {"auto", "light", "dark"}
    assert _contrast(theme, "dark") >= 7.0
    assert _contrast(theme, "light") >= 7.0
    # Syntax + terminal maps are flat and usable by xterm.js.
    assert {"background", "foreground", "keyword", "string"} <= set(theme["syntax"])
    assert theme["terminal"]["background"] == theme["palettes"]["dark"]["background"]["hex"]


def test_explicit_mode_switches_active_palette(hermes_home: Path):
    light = theme_mod.generate_theme("soft paper light", mode="light")
    dark = theme_mod.generate_theme("soft paper dark", mode="dark")
    assert light["mode"] == "light"
    assert dark["mode"] == "dark"


def test_image_palette_is_used(tmp_path: Path):
    from PIL import Image

    image = tmp_path / "warm.png"
    Image.new("RGB", (80, 80), (240, 90, 40)).save(image)
    theme = theme_mod.generate_theme("match this screenshot", image=str(image))
    assert theme["source"] == "screenshot"
    assert theme["palettes"]["dark"]["background"]["hex"].startswith("#")


def test_write_list_apply_import_delete(hermes_home: Path):
    reply = theme_mod.theme_command("sunset gradient", home=hermes_home)
    assert "theme: Sunset Gradient" in reply
    assert "saved:" in reply

    themes = theme_mod.list_themes(hermes_home)
    assert [t["name"] for t in themes] == ["sunset-gradient"]

    assert theme_mod.theme_command("apply sunset-gradient", home=hermes_home).startswith("✓ applied")

    exported = hermes_home / "exported" / "sunset.yaml"
    assert "✓ exported" in theme_mod.theme_command(
        "export sunset-gradient " + str(exported), home=hermes_home
    )
    assert exported.is_file()

    # Round-trip through a share code into a fresh home.
    share = theme_mod.share_code(theme_mod.load_theme("sunset-gradient", hermes_home))
    fresh = hermes_home.parent / "fresh-home"
    fresh.mkdir(exist_ok=True)
    result = theme_mod.theme_command(f"import {share}", home=fresh)
    assert "theme: Sunset Gradient" in result
    assert (fresh / "dashboard-themes" / "sunset-gradient.yaml").is_file()


def test_delete_falls_back_to_default(hermes_home: Path):
    theme_mod.theme_command("sunset gradient", home=hermes_home)
    assert "✓ deleted" in theme_mod.theme_command("delete sunset-gradient", home=hermes_home)
    assert theme_mod.list_themes(hermes_home) == []


def test_slash_registry_executes_theme(hermes_home: Path):
    theme_mod.theme_command("deep ocean night", home=hermes_home)
    reply = execute_command("theme", CommandContext(args="list"))
    assert "deep-ocean-night" in reply.text


def test_backend_normaliser_keeps_dual_palettes(hermes_home: Path):
    from hermes_cli.web_server_dashboard import _normalise_theme_definition

    theme = theme_mod.generate_theme("grape violet", mode="dark")
    normalised = _normalise_theme_definition(theme)
    assert set(normalised["palettes"]) == {"light", "dark"}
    assert normalised["mode"] == "dark"
    assert normalised["syntax"]["keyword"] == theme["syntax"]["keyword"]
    assert normalised["terminalBackground"] == theme["terminalBackground"]


def test_backend_discovery_serves_dual_palettes(hermes_home: Path):
    from hermes_cli import web_server_dashboard as dashboard

    theme_mod.theme_command("grape violet", home=hermes_home)
    themes = dashboard._discover_user_themes()
    match = next(t for t in themes if t["name"] == "grape-violet")
    assert set(match["palettes"]) == {"light", "dark"}
    assert match["mode"] == "dark"
    assert "keyword" in match["syntax"]


def test_invalid_mode_rejected(hermes_home: Path):
    with pytest.raises(ValueError):
        theme_mod.generate_theme("anything", mode="sepia")