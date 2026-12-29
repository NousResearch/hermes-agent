"""Regression test: _discover_repos_payload excludes kanban/cron session cwds."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from tui_gateway import git_probe
from tui_gateway import server as tui_server


def test_discover_repos_payload_passes_excluded_sources() -> None:
    sessions = MagicMock()
    sessions.distinct_session_cwds.return_value = []
    persistence = SimpleNamespace(sessions=sessions, read_only=True)

    with patch.object(git_probe, "warm_roots"):
        result = tui_server._discover_repos_payload(
            db=None,
            backfill=False,
            include_cached=False,
            persistence=persistence,
        )

    assert result == []
    sessions.distinct_session_cwds.assert_called_once_with(
        exclude_sources=tuple(tui_server._PROJECT_TREE_EXCLUDED_SOURCES),
    )
