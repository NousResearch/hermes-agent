"""Shared fixtures for tests/approval/.

These tests lived in tests/tools/ and ran under its autouse fixtures, which keep the host's Chromium download,
browser-harness install, shared socket dirs and Bot Desktop out of every test. pytest registers the fixtures this
module imports, so both folders share one definition.
"""

from tests.tools.conftest import (
    _clear_web_result_cache,
    _materialize_mcp_sdk_symbols,
    _no_chromium_download,
    _no_host_bot_desktop_autostart,
    _no_host_browser_use_cli,
    _no_shared_temp_socket_dirs,
)

import threading
from functools import partial
from types import SimpleNamespace

import pytest


@pytest.fixture
def native_viewer():
    """Bind a local TUI session turn its viewer submitted, with one attached subscriber; returns the
    subscriber's transport identity (mutate it to model a browser/relayed viewer). Real ContextVars and
    the real ``project_scope_viewer`` rule; only the authority, session and transport are stand-ins."""
    from gateway.session_contract import SessionActor
    from gateway.session_ingress import viewer_turn
    from gateway.session_pending_controls import project_scope_transport
    from gateway.session_policy import _ACTIVE_POLICY

    identity = {"native_bootstrap": True}
    authority = SimpleNamespace(events={"t1": SimpleNamespace(auth_identity=identity)})
    member = SessionActor("owner", "p", frozenset({"session:approve", "session:operator"}), "t1")
    live = SimpleNamespace(subscribers={"t1": member},
                           event_stream=SimpleNamespace(lock=threading.RLock(), private_viewer=None))
    live.event_stream.private_viewer = partial(project_scope_transport, authority, live)
    policy_token = _ACTIVE_POLICY.set(SimpleNamespace(platform="tui", source="tui"))
    viewer_token = viewer_turn.set(live)
    try:
        yield identity
    finally:
        viewer_turn.reset(viewer_token)
        _ACTIVE_POLICY.reset(policy_token)
