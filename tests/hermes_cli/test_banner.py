"""Tests for banner toolset name normalization and skin color usage."""

from unittest.mock import patch

import pytest
from rich.console import Console

from hermes_cli import banner
from hermes_cli.config_store import ConfigStore
from tools import schemas as tool_schemas
import tools.mcp.manager


@pytest.fixture(autouse=True)
def _clean_config_caches(monkeypatch):
    ConfigStore.clear_all_caches()
    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG", raising=False)
    monkeypatch.delenv("HERMES_MANAGED_DIR", raising=False)
    yield
    ConfigStore.clear_all_caches()

def test_banner_snapshot_accepts_bom_without_weakening_freshness(tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(banner, "get_git_banner_state", lambda: None)
    monkeypatch.setattr(banner, "get_available_skills", lambda: {"notes": ["café"]})
    tools = [{"function": {"name": "read_file"}}]
    banner.save_banner_snapshot(tools, ["file"], {}, {"read_file": "file"})
    path = banner._banner_snapshot_path()
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    expected = json.loads(raw)
    path.write_text(json.dumps(expected, ensure_ascii=False), encoding="utf-8-sig")
    assert banner.load_banner_snapshot(["file"]) == expected
    assert banner.load_banner_snapshot(["web"]) is None
    (tmp_path / "config.yaml").write_text("display: {skin: mono}", encoding="utf-8")
    assert banner.load_banner_snapshot(["file"]) is None

def test_cprint_falls_back_to_plain_print_when_prompt_toolkit_has_no_console(capsys):
    with patch(
        "prompt_toolkit.print_formatted_text",
        side_effect=RuntimeError("no console screen buffer"),
    ):
        banner.cprint("fallback text")

    assert capsys.readouterr().out == "fallback text\n"

def test_empty_model_shows_no_model_configured(tmp_path, monkeypatch):
    """The banner prints before credentials resolve; with no model it says so rather than guessing."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    with (
        patch.object(tool_schemas, "check_tool_availability", return_value=([], [])),
        patch.object(banner, "get_available_skills", return_value={}),
        patch.object(banner, "get_update_result", return_value=None),
        patch.object(tools.mcp.manager, "get_mcp_status", return_value=[]),
    ):
        console = Console(record=True, force_terminal=False, color_system=None, width=160)
        banner.build_welcome_banner(console=console, model="", cwd="/tmp/project", tools=[],
                                    enabled_toolsets=[], provider="auto")
    assert "no model configured" in console.export_text()


def test_build_welcome_banner_does_not_center_pad_hero_art():
    """A braille hero relies on its own U+2800 padding for symmetry; Rich centering inserts
    ASCII spaces around the left column and distorts the silhouette (#9879). The hero line
    must start flush at the column start."""
    import io
    from types import SimpleNamespace

    skin = SimpleNamespace(banner_hero="[green]\u2800X[/]", banner_logo="")
    buf = io.StringIO()
    with (
        patch.object(tool_schemas, "check_tool_availability", return_value=([], [])),
        patch.object(banner, "get_available_skills", return_value={}),
        patch.object(banner, "get_update_result", return_value=None),
        patch.object(banner, "get_latest_release_tag", return_value=None),
        patch.object(tools.mcp.manager, "get_mcp_status", return_value=[]),
        patch.object(banner, "_active_skin", return_value=skin),
    ):
        console = Console(file=buf, force_terminal=False, color_system=None, width=80)
        banner.build_welcome_banner(console=console, model="m", cwd="/tmp", tools=[],
                                    get_toolset_for_tool=lambda _: None)

    hero_line = next(line for line in buf.getvalue().splitlines() if "\u2800X" in line)
    assert hero_line.startswith("\u2502  \u2800X"), repr(hero_line)


def test_baked_banner_uses_live_identity(monkeypatch):
    from hermes_cli import banner, version_info

    monkeypatch.setattr(version_info, "get_code_identity", lambda: {"short_sha": "a1b2c3d4"})
    assert banner._baked_banner_state() == {"upstream": "a1b2c3d4", "local": "a1b2c3d4", "ahead": 0}


def _render_banner_with_release_link(monkeypatch) -> str:
    """Render the full banner with a fixed release tag, terminal-mode rich, and return raw output."""
    import io

    buf = io.StringIO()
    with (
        patch.object(tool_schemas, "check_tool_availability", return_value=([], [])),
        patch.object(banner, "get_available_skills", return_value={}),
        patch.object(banner, "get_update_result", return_value=None),
        patch.object(banner, "get_latest_release_tag",
                     return_value=("v9.9.9", "https://github.com/NousResearch/hermes-agent/releases/tag/v9.9.9")),
        patch.object(tools.mcp.manager, "get_mcp_status", return_value=[]),
        patch.object(banner, "_active_skin", return_value=None),
    ):
        console = Console(file=buf, force_terminal=True, color_system="truecolor", width=100)
        banner.build_welcome_banner(console=console, model="m", cwd="/tmp", tools=[],
                                    get_toolset_for_tool=lambda _: None)
    return buf.getvalue()


def test_banner_title_hyperlinks_by_default(tmp_path, monkeypatch):
    """No config.yaml: the DEFAULT_CONFIG default links the version label (OSC 8, id param included)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    out = _render_banner_with_release_link(monkeypatch)
    assert "\x1b]8;id=" in out
    assert "releases/tag/v9.9.9\x1b\\" in out


def test_banner_hyperlinks_config_flag_strips_osc8(tmp_path, monkeypatch):
    """display.banner_hyperlinks: false in config.yaml removes the OSC 8 bytes entirely, keeps the label."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("display:\n  banner_hyperlinks: false\n", encoding="utf-8")
    out = _render_banner_with_release_link(monkeypatch)
    assert "\x1b]8;" not in out
    assert "Hermes Agent v" in out


def test_banner_hyperlinks_reads_display_config(tmp_path, monkeypatch):
    """The flag reads display.banner_hyperlinks through the real loader, defaults true, and survives backend outages."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert banner._banner_hyperlinks_enabled() is True

    (tmp_path / "config.yaml").write_text("display:\n  banner_hyperlinks: false\n", encoding="utf-8")
    ConfigStore.clear_all_caches()
    assert banner._banner_hyperlinks_enabled() is False

    from hermes_cli.config_backend import ConfigBackendUnavailable

    def _backend_down():
        raise ConfigBackendUnavailable("backend unavailable")

    monkeypatch.setattr("hermes_cli.config.load_config", _backend_down)
    assert banner._banner_hyperlinks_enabled() is True


def test_format_context_length_rolls_rounded_thousands_into_millions():
    assert banner._format_context_length(999_949) == "999.9K"
    assert banner._format_context_length(999_950) == "1M"
    assert banner._format_context_length(999_999) == "1M"
