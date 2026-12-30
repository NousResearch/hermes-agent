"""The SDK surface Teams reply streaming calls, checked on the real package (skipped where it is not installed)."""

import importlib.util
import inspect

import pytest


def _sdk_installed() -> bool:
    try:
        return importlib.util.find_spec("microsoft_teams.apps") is not None
    except (ImportError, ValueError):
        return False


pytestmark = pytest.mark.skipif(not _sdk_installed(), reason="needs the teams extra (microsoft-teams-apps)")


def test_a_context_sends_and_makes_caller_owned_streams():
    from plugins.platforms.teams.adapter import _suppress_third_party_dotenv
    with _suppress_third_party_dotenv():
        from microsoft_teams.apps.context_streamer import ContextStreamer
        from microsoft_teams.apps.http_stream import HttpStream
        from microsoft_teams.apps.routing import ActivityContext
    assert "placement" in inspect.signature(ContextStreamer.create).parameters
    assert inspect.iscoroutinefunction(ActivityContext.send)
    assert callable(HttpStream.emit) and callable(HttpStream.on_chunk) and inspect.iscoroutinefunction(HttpStream.close)
