"""The Kanban availability gate memoizes the platform walk per saved config version.

``_profile_has_kanban_toolset`` runs on every schema build and skill scan, so the
verdict of the platform-toolsets walk is remembered for an unchanged profile home
and config file, and recomputed when a saved config edit moves the version token.
"""
from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _clean_kanban_memo(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    from tools import kanban_tools

    kanban_tools._KANBAN_PLATFORM_MEMO.clear()
    yield home
    kanban_tools._KANBAN_PLATFORM_MEMO.clear()


def _count_platform_walk(monkeypatch):
    """Wrap the real platform resolver, returning the list of visited platforms."""
    from tools import toolsets

    visited: list[str] = []
    real = toolsets._get_platform_tools

    def counted(config, platform, **kwargs):
        visited.append(platform)
        return real(config, platform, **kwargs)

    monkeypatch.setattr(toolsets, "_get_platform_tools", counted)
    return visited


@pytest.mark.parametrize(
    ("names", "expected"),
    [(["kanban"], True), (["file"], False)],
)
def test_repeated_calls_reuse_one_platform_walk(names, expected, monkeypatch):
    from hermes_cli.config import save_config
    from tools.kanban_tools import _profile_has_kanban_toolset

    save_config({"platform_toolsets": {"telegram": names}})
    visited = _count_platform_walk(monkeypatch)

    verdicts = [_profile_has_kanban_toolset() for _ in range(5)]

    assert verdicts == [expected] * 5
    assert visited == ["telegram"], "the unchanged config must reuse the memoized verdict"


def test_saved_config_edit_recomputes_and_flips_the_verdict(monkeypatch):
    from hermes_cli.config import save_config
    from tools.kanban_tools import _profile_has_kanban_toolset

    save_config({"platform_toolsets": {"telegram": ["kanban"]}})
    visited = _count_platform_walk(monkeypatch)
    assert _profile_has_kanban_toolset() is True
    assert _profile_has_kanban_toolset() is True
    assert visited == ["telegram"]

    save_config({"platform_toolsets": {"telegram": ["file"]}})
    assert _profile_has_kanban_toolset() is False
    assert _profile_has_kanban_toolset() is False
    assert visited == ["telegram", "telegram"]

    save_config({"platform_toolsets": {"telegram": ["kanban"]}})
    assert _profile_has_kanban_toolset() is True
    assert visited == ["telegram", "telegram", "telegram"]


def test_unreadable_token_skips_the_memo_without_changing_the_verdict(monkeypatch):
    from hermes_cli.config import save_config
    from tools import kanban_tools

    save_config({"platform_toolsets": {"telegram": ["kanban"]}})
    visited = _count_platform_walk(monkeypatch)
    monkeypatch.setattr(kanban_tools, "_kanban_config_token", lambda: None)

    assert kanban_tools._profile_has_kanban_toolset() is True
    assert kanban_tools._profile_has_kanban_toolset() is True
    assert visited == ["telegram", "telegram"], "no token must mean no memo hit"
    assert kanban_tools._KANBAN_PLATFORM_MEMO == {}


def test_memo_is_bounded_across_distinct_config_versions(monkeypatch):
    from hermes_cli.config import save_config
    from tools import kanban_tools

    save_config({"platform_toolsets": {"telegram": ["kanban"]}})
    _count_platform_walk(monkeypatch)
    versions = iter(range(100))
    monkeypatch.setattr(
        kanban_tools, "_kanban_config_token", lambda: ("home", next(versions))
    )

    for _ in range(40):
        assert kanban_tools._profile_has_kanban_toolset() is True

    assert 0 < len(kanban_tools._KANBAN_PLATFORM_MEMO) <= 16
