"""An api_server session hosted by an interactive viewer (Desktop, dashboard, hermes_browser, gui)
has a human who can answer an approval, so it must NOT resolve as unattended — otherwise the prompt
parks for the full timeout and fails closed despite a reader present (#37284/#87509). A headless
api_server session (no viewer source) stays unattended.

The viewer exception keys off ``HERMES_SESSION_SOURCE``, which api_server fills from the normalized
session source; ``browser`` is deliberately absent because the normalizer maps it to
``hermes_browser`` before it can reach this env.
"""

import pytest

from approval import context as approval_context

# Sources api_server's _normalize_session_source can leave in HERMES_SESSION_SOURCE for an
# interactive viewer. ``browser`` is excluded: it normalizes to ``hermes_browser``.
_INTERACTIVE_VIEWER_SOURCES = ("desktop", "dashboard", "hermes_browser", "gui")
# Sources that leave an api_server session headless (no human watching the turn).
_HEADLESS_SOURCES = ("api_server", "", "cli")


@pytest.fixture
def api_server_session(monkeypatch):
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "api_server")
    return monkeypatch.setenv


@pytest.mark.parametrize("source", _INTERACTIVE_VIEWER_SOURCES)
def test_api_server_interactive_viewer_source_is_not_unattended(api_server_session, source):
    api_server_session("HERMES_SESSION_SOURCE", source)
    assert approval_context._is_unattended_platform_approval_context() is False


@pytest.mark.parametrize("source", _HEADLESS_SOURCES)
def test_api_server_headless_source_is_unattended(api_server_session, source):
    api_server_session("HERMES_SESSION_SOURCE", source)
    assert approval_context._is_unattended_platform_approval_context() is True