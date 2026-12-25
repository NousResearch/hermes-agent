"""SQLite API bindings publish atomically and refuse unreadable stored receipts."""

from __future__ import annotations

import json
from typing import Any

import pytest

from persistence.authority.bindings import NewApiBinding
from persistence.core.errors import AuthorityRefusal
from persistence.core.identity import SessionId
from persistence.sqlite.conversation._store.local import API_BINDING_PREFIX
from tests.persistence_sqlite.authority._admission_support import begin_epoch
from tests.persistence_sqlite.authority.test_runtime_picks import assert_one_write, build_seed

OWNER = "owner-a"
API_SID = "api-conv-1"


def seed(store: Any) -> None:
    build_seed(store, lambda db: begin_epoch(db, OWNER))


def test_bind_api_is_one_write(store):
    from gateway.config import Platform
    from gateway.session import SessionEntry, SessionSource
    from gateway.session_lifecycle import _now

    seed(store)
    # The binding for ``API_SID`` with a declared key, from the gateway's own records.
    route, now = f"agent:main:api_server:dm:{API_SID}", _now()
    source = SessionSource(platform=Platform.API_SERVER, chat_id=API_SID, user_id="api", chat_type="dm")
    entry = SessionEntry(route, API_SID, now, now, origin=source, platform=Platform.API_SERVER).to_dict()
    binding = NewApiBinding(
        session_id=SessionId(API_SID), route=route, storage_source="api_server", title=None, declared_key="declared-1",
        caller_key=None, origin=source.to_dict(), entry=entry,
        receipt={"profile_id": "default", "session_id": API_SID, "route": route, "entry": entry, "declared_key": "declared-1"},
        started_at=now.timestamp())
    assert_one_write(store, lambda: store.bindings.bind_api(epoch=1, binding=binding))


@pytest.mark.parametrize("missing", ["profile_id", "session_id", "route", "entry"])
def test_api_binding_refuses_an_incomplete_receipt(store, missing):
    receipt = {"profile_id": "default", "session_id": API_SID, "route": "route", "entry": {}}
    del receipt[missing]
    key = API_BINDING_PREFIX + API_SID
    raw = json.dumps(receipt)
    store.state_meta.set(key, raw)

    with pytest.raises(AuthorityRefusal) as caught:
        store.bindings.api_binding(SessionId(API_SID))

    assert caught.value.reason == "storage_unavailable"
    assert store.state_meta.get(key) == raw


@pytest.mark.parametrize("invalid", [
    {"route": None},
    {"entry": []},
    {"declared_key": []},
    {"storage_source": None},
    {"room_identity": None},
    {"room_identity": 42},
    {"room_identity": ["home", "room"]},
    {"room_identity": ["home", "room", None, "default"]},
    {"room_generation": "unknown"},
    {"room_generation": None},
    {"room_generation": True},
    {"room_generation": 1.5},
])
def test_api_binding_refuses_malformed_room_receipts(store, invalid):
    receipt = {"profile_id": "default", "session_id": API_SID, "route": "route", "entry": {},
               "storage_source": "bot_room", "room_identity": ["home", "room", "member", "default"], **invalid}
    store.state_meta.set(API_BINDING_PREFIX + API_SID, json.dumps(receipt))

    with pytest.raises(AuthorityRefusal) as caught:
        store.bindings.api_binding(SessionId(API_SID))

    assert caught.value.reason == "storage_unavailable"
