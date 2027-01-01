"""A chat keyed "dm" that its adapter later reports as shared (a route saved before the adapter set the
flag, a Matrix direct room that grew) records that on the saved origin: turns rebuilt from the origin
(background-process and watch notifications) must treat the chat as shared too."""
import dataclasses

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner
from gateway.run_status_filter import status_chat_type
from gateway.session import SessionSource, SessionStore, is_single_principal_session


def _store(tmp_path, **config):
    return SessionStore(config=GatewayConfig(**config), sessions_dir=tmp_path / "sessions")


def _background_source(store, key):
    runner = object.__new__(GatewayRunner)
    runner.session_store, runner.config, runner.adapters = store, store.config, {}
    return runner._build_process_event_source({"session_key": key})


@pytest.mark.parametrize("persist_touch", [True, False])
@pytest.mark.parametrize(("later_shared", "shared"), [(True, True), (False, False)])
def test_inbound_shared_flag_reaches_the_saved_origin(tmp_path, persist_touch, later_shared, shared):
    first = SessionSource(platform=Platform.MATRIX, chat_id="!room:example.org", chat_type="dm",
                          user_id="@alice:example.org", user_name="alice")
    store = _store(tmp_path)
    entry = store.get_or_create_session(first)
    later = dataclasses.replace(first, user_id="@bob:example.org", user_name="bob", shared_session=later_shared)
    assert store.get_or_create_session(later, persist_touch=persist_touch).session_id == entry.session_id

    for reader in (store, _store(tmp_path)):  # this process, and one that loads the saved route
        source = _background_source(reader, entry.session_key)
        assert source.user_id == "@alice:example.org"  # the origin keeps its own sender
        assert source.shared_session is shared
        assert status_chat_type(source) == ("group" if shared else "dm")
        assert is_single_principal_session(source) is not shared
    store.close_all_db_handles()


def test_a_shared_origin_stays_shared_when_a_later_message_lacks_the_flag(tmp_path):
    first = SessionSource(platform=Platform.MATRIX, chat_id="!room:example.org", chat_type="dm",
                          user_id="@alice:example.org", shared_session=True)
    store = _store(tmp_path)
    entry = store.get_or_create_session(first)
    store.get_or_create_session(dataclasses.replace(first, shared_session=False))
    assert _background_source(_store(tmp_path), entry.session_key).shared_session is True
    store.close_all_db_handles()


def test_a_group_route_keeps_its_origin(tmp_path):
    """Outside "dm" the flag selects the session key and strips the sender from the route (Telegram
    observe-mode commands): a member's own origin on a group route is left as it was saved."""
    first = SessionSource(platform=Platform.TELEGRAM, chat_id="-100123", chat_type="group", user_id="111")
    store = _store(tmp_path, group_sessions_per_user=False)
    entry = store.get_or_create_session(first)
    observed = dataclasses.replace(first, user_id=None, shared_session=True)
    assert store.get_or_create_session(observed).session_id == entry.session_id
    saved = _store(tmp_path, group_sessions_per_user=False).lookup_by_session_key(entry.session_key).origin
    assert saved.shared_session is False and saved.user_id == "111"
    store.close_all_db_handles()
