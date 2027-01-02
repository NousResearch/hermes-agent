"""Tests for the ``web.prefer_fetch_over_browser`` toggle (issue #34545).

When both the browser and ``web_extract`` are available the model picks which
to use, and it often reaches for the browser even though a plain HTTP fetch
would do.

The toggle, when enabled, appends a directive to ``browser_exec`` (the current
browser surface; ``browser_navigate`` is gone) so non-interactive fetches route
to ``web_extract``. The browser tool stays registered. With the flag off, the
description is left unchanged.
"""
from __future__ import annotations

import pytest

from tools import schemas as model_tools


_BROWSER_DESC = (
    "Drive a real browser for JS pages, logins, forms and clicks."
)


def _fake_definitions(*, include_extract: bool = True):
    """Minimal browser_exec schema, plus the tools the rewrite may name."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "browser_exec",
                "description": _BROWSER_DESC,
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "terminal",
                "description": "Run a shell command.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]
    if include_extract:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "web_extract",
                    "description": "Extract content from a URL.",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        )
    return tools


def _compute(monkeypatch, prefer: bool, *, include_extract: bool = True):
    """Run the uncached computation with a controlled registry + flag."""
    monkeypatch.setattr(
        model_tools.registry,
        "get_definitions",
        lambda *a, **k: _fake_definitions(include_extract=include_extract),
    )
    monkeypatch.setattr(model_tools, "_prefer_fetch_over_browser", lambda: prefer)
    defs = model_tools._compute_tool_definitions(
        enabled_toolsets=["web", "browser"],
        quiet_mode=True,
        skip_tool_search_assembly=True,
    )
    by_name = {d["function"]["name"]: d for d in defs}
    return by_name, by_name["browser_exec"]["function"]["description"]


class TestPreferFetchHelper:
    def test_string_false_stays_off(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"web": {"prefer_fetch_over_browser": "false"}},
        )
        assert model_tools._prefer_fetch_over_browser() is False

    def test_config_true(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"web": {"prefer_fetch_over_browser": True}},
        )
        assert model_tools._prefer_fetch_over_browser() is True

    def test_default_false(self, monkeypatch):
        monkeypatch.setattr("hermes_cli.config.load_config", dict)
        assert model_tools._prefer_fetch_over_browser() is False

    def test_config_load_failure_is_false(self, monkeypatch):
        def _boom():
            raise RuntimeError("config unreadable")

        monkeypatch.setattr("hermes_cli.config.load_config", _boom)
        assert model_tools._prefer_fetch_over_browser() is False

    def test_non_dict_web_section_is_false(self, monkeypatch):
        monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"web": "yes"})
        assert model_tools._prefer_fetch_over_browser() is False


class TestBrowserExecDescriptionRewrite:
    @pytest.fixture(autouse=True)
    def _clear_cache(self):
        model_tools._tool_defs_cache.clear()
        yield
        model_tools._tool_defs_cache.clear()

    def test_directive_appended_when_enabled(self, monkeypatch):
        by_name, desc = _compute(monkeypatch, prefer=True)
        assert "browser_exec" in by_name
        assert "web_extract" in by_name
        assert "configured to prefer web_extract" in desc
        assert _BROWSER_DESC in desc

    def test_directive_absent_when_disabled(self, monkeypatch):
        _by_name, desc = _compute(monkeypatch, prefer=False)
        assert "configured to prefer web_extract" not in desc
        assert desc == _BROWSER_DESC

    def test_directive_absent_without_web_extract(self, monkeypatch):
        by_name, desc = _compute(monkeypatch, prefer=True, include_extract=False)
        assert "web_extract" not in by_name
        assert "configured to prefer web_extract" not in desc
        assert "browser_exec" in by_name

    def test_directive_not_duplicated(self, monkeypatch):
        monkeypatch.setattr(
            model_tools.registry,
            "get_definitions",
            lambda *a, **k: _fake_definitions(),
        )
        monkeypatch.setattr(model_tools, "_prefer_fetch_over_browser", lambda: True)
        defs1 = model_tools._compute_tool_definitions(
            enabled_toolsets=["web", "browser"],
            quiet_mode=True,
            skip_tool_search_assembly=True,
        )
        rewritten = [dict(d) for d in defs1]
        monkeypatch.setattr(
            model_tools.registry,
            "get_definitions",
            lambda *a, **k: rewritten,
        )
        defs2 = model_tools._compute_tool_definitions(
            enabled_toolsets=["web", "browser"],
            quiet_mode=True,
            skip_tool_search_assembly=True,
        )
        desc = {d["function"]["name"]: d for d in defs2}["browser_exec"]["function"]["description"]
        assert desc.count("configured to prefer web_extract") == 1

    def test_public_get_tool_definitions_follows_yaml(self, monkeypatch, tmp_path):
        """The public cached path reads the active profile YAML, not an env override."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("web:\n  prefer_fetch_over_browser: false\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("HERMES_PREFER_FETCH_OVER_BROWSER", "1")
        monkeypatch.setattr("hermes_cli.config.get_config_path", lambda: cfg)
        monkeypatch.setattr(
            model_tools.registry,
            "get_definitions",
            lambda *a, **k: _fake_definitions(),
        )
        model_tools._tool_defs_cache.clear()
        first = model_tools.get_tool_definitions(enabled_toolsets=["web", "browser"], quiet_mode=True)
        second = model_tools.get_tool_definitions(enabled_toolsets=["web", "browser"], quiet_mode=True)
        desc = {d["function"]["name"]: d for d in first}["browser_exec"]["function"]["description"]
        assert "configured to prefer web_extract" not in desc
        assert second[0]["function"]["name"]

        cfg.write_text("web:\n  prefer_fetch_over_browser: true\n", encoding="utf-8")
        model_tools._tool_defs_cache.clear()
        enabled = model_tools.get_tool_definitions(enabled_toolsets=["web", "browser"], quiet_mode=True)
        enabled_desc = {d["function"]["name"]: d for d in enabled}["browser_exec"]["function"]["description"]
        assert "configured to prefer web_extract" in enabled_desc
