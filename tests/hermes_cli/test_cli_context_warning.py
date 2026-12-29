"""Tests for the low context length warning in the CLI banner."""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.model_metadata import MINIMUM_CONTEXT_LENGTH


@pytest.fixture
def _isolate(tmp_path, monkeypatch):
    """Isolate HERMES_HOME so tests don't touch real config."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))


@pytest.fixture
def cli_obj(_isolate):
    """Create a minimal HermesCLI instance for banner testing."""
    with patch("cli.load_cli_config", return_value={
        "display": {"tool_progress": "new"},
        "terminal": {},
    }), patch("cli.get_tool_definitions", return_value=[]), \
         patch("hermes_cli.banner.build_welcome_banner"):
        from cli import HermesCLI
        obj = HermesCLI.__new__(HermesCLI)
        obj.model = "test-model"
        obj.enabled_toolsets = ["hermes-core"]
        obj.compact = False
        obj.console = MagicMock()
        obj.session_id = None
        obj.api_key = "test"
        obj.base_url = ""
        obj.provider = "test"
        obj._provider_source = None
        obj.agent = SimpleNamespace(context_compressor=None)
        return obj


def _set_window(cli_obj, window):
    """A real built-in engine on *window*: the banner reads the window through ``context_snapshot``."""
    from agent.compaction.context_compressor import ContextCompressor
    cli_obj.agent.context_compressor = ContextCompressor(
        model="gpt-4o", config_context_length=window, quiet_mode=True)


class TestLowContextWarning:
    """Tests that the CLI warns about low context lengths."""

    def test_warning_for_below_minimum_context(self, cli_obj):
        """Warning shown when context is below Hermes' minimum."""
        _set_window(cli_obj, 32768)
        with patch("cli.get_tool_definitions", return_value=[]), \
             patch("hermes_cli.banner.build_welcome_banner"):
            cli_obj.show_banner()

        calls = [str(c) for c in cli_obj.console.print.call_args_list]
        warning_calls = [c for c in calls if "too low" in c]
        assert len(warning_calls) == 1
        minimum_calls = [c for c in calls if f"{MINIMUM_CONTEXT_LENGTH:,}" in c]
        assert minimum_calls



    def test_no_warning_at_boundary(self, cli_obj):
        """No warning at exactly Hermes' minimum context length."""
        _set_window(cli_obj, MINIMUM_CONTEXT_LENGTH)
        with patch("cli.get_tool_definitions", return_value=[]), \
             patch("hermes_cli.banner.build_welcome_banner"):
            cli_obj.show_banner()

        calls = [str(c) for c in cli_obj.console.print.call_args_list]
        warning_calls = [c for c in calls if "too low" in c]
        assert len(warning_calls) == 0


    def test_ollama_specific_hint(self, cli_obj):
        """Ollama-specific fix shown when port 11434 detected."""
        _set_window(cli_obj, 4096)
        cli_obj.base_url = "http://localhost:11434/v1"
        with patch("cli.get_tool_definitions", return_value=[]), \
             patch("hermes_cli.banner.build_welcome_banner"):
            cli_obj.show_banner()

        calls = [str(c) for c in cli_obj.console.print.call_args_list]
        ollama_hints = [c for c in calls if "OLLAMA_CONTEXT_LENGTH" in c]
        assert len(ollama_hints) == 1
        assert str(MINIMUM_CONTEXT_LENGTH) in ollama_hints[0]


    def test_generic_hint_for_other_servers(self, cli_obj):
        """Generic fix shown for unknown servers."""
        _set_window(cli_obj, 4096)
        cli_obj.base_url = "http://localhost:8080/v1"
        with patch("cli.get_tool_definitions", return_value=[]), \
             patch("hermes_cli.banner.build_welcome_banner"):
            cli_obj.show_banner()

        calls = [str(c) for c in cli_obj.console.print.call_args_list]
        generic_hints = [c for c in calls if "config.yaml" in c]
        assert len(generic_hints) == 1


    def test_compact_banner_does_not_crash_on_narrow_terminal(self, cli_obj):
        """Compact mode should still have ctx_len defined for warning logic."""
        _set_window(cli_obj, 4096)

        with patch("shutil.get_terminal_size", return_value=os.terminal_size((70, 40))), \
             patch("cli._build_compact_banner", return_value="compact banner"):
            cli_obj.show_banner()

        calls = [str(c) for c in cli_obj.console.print.call_args_list]
        warning_calls = [c for c in calls if "too low" in c]
        assert len(warning_calls) == 1
