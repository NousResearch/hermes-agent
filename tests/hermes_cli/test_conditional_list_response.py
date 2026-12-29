"""Fast path and off-loop serialization for ``_conditional_list_response``."""
from __future__ import annotations

import asyncio
import datetime
import decimal
import hashlib
import json
import pathlib
import threading
import uuid
from enum import Enum, IntEnum, StrEnum

from fastapi.encoders import jsonable_encoder
from starlette.requests import Request


class _StrSubclassEnum(str, Enum):
    ALPHA = "alpha"


class _StrEnum(StrEnum):
    BETA = "beta"


class _IntEnum(IntEnum):
    THREE = 3


class _PlainEnum(Enum):
    DELTA = "delta"


def _make_request(headers: dict[str, str] | None = None, gzip_minimum: int | None = None) -> Request:
    raw_headers = [(k.lower().encode("latin1"), v.encode("latin1")) for k, v in (headers or {}).items()]
    scope: dict = {"type": "http", "method": "GET", "path": "/test", "headers": raw_headers}
    if gzip_minimum is not None:
        scope["hermes.gzip_minimum"] = gzip_minimum
    return Request(scope)


def _reference_body(payload: dict) -> bytes:
    return json.dumps(
        jsonable_encoder(payload), ensure_ascii=False, allow_nan=False, indent=None, separators=(",", ":")
    ).encode("utf-8")


def test_plain_json_payload_skips_jsonable_encoder_and_matches_bytes_and_etag(monkeypatch):
    from hermes_cli.web_routers import sessions as sessions_mod

    payload = {
        "sessions": [
            {"id": "s1", "title": "héllo 🚀", "count": 42, "score": 1.5, "ok": True, "err": None},
            {"tuple": (1, 2), "se": _StrSubclassEnum.ALPHA, "stre": _StrEnum.BETA, "ie": _IntEnum.THREE},
        ],
        "total": 2,
    }
    expected = _reference_body(payload)
    expected_etag = f'"{hashlib.sha256(expected).hexdigest()}-gzip"'

    def _boom(_obj):
        raise AssertionError("jsonable_encoder should not run for plain-JSON payloads")

    monkeypatch.setattr(sessions_mod, "jsonable_encoder", _boom)

    resp = sessions_mod._conditional_list_response(_make_request(gzip_minimum=10), payload)
    assert resp.status_code == 200
    assert resp.body == expected
    assert resp.headers["etag"] == expected_etag
    assert resp.headers["cache-control"] == "no-cache"

    not_mod = sessions_mod._conditional_list_response(
        _make_request(headers={"If-None-Match": expected_etag}, gzip_minimum=10), payload
    )
    assert not_mod.status_code == 304
    assert not_mod.body == b""
    assert not_mod.headers["etag"] == expected_etag


def test_non_json_payload_falls_back_to_jsonable_encoder_identically():
    from hermes_cli.web_routers import sessions as sessions_mod

    payload = {
        "dt": datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=datetime.UTC),
        "d": datetime.date(2026, 1, 2),
        "dec": decimal.Decimal("1.50"),
        "u": uuid.UUID(int=7),
        "p": pathlib.Path("/tmp/example"),
        "b": b"raw",
        "s": {1},
        "e": _PlainEnum.DELTA,
        datetime.date(2026, 1, 3): "date-key",
    }
    expected = _reference_body(payload)
    resp = sessions_mod._conditional_list_response(_make_request(), payload)
    assert resp.status_code == 200
    assert resp.body == expected
    assert resp.headers["etag"] == f'"{hashlib.sha256(expected).hexdigest()}"'


def test_sa_prefixed_keys_are_stripped_like_jsonable_encoder():
    from hermes_cli.web_routers import sessions as sessions_mod

    payload = {
        "messages": [
            {"id": "m1", "display_metadata": {"_saved": True, "visible": "ok"}},
            {"id": "m2", "nested": [{"_sa_instance_state": "internal", "keep": 1}]},
        ],
        "_sa_top": "drop",
    }
    expected = _reference_body(payload)
    resp = sessions_mod._conditional_list_response(_make_request(), payload)
    assert resp.status_code == 200
    assert resp.body == expected
    assert b"_saved" not in resp.body and b"_sa_instance_state" not in resp.body and b"_sa_top" not in resp.body
    assert resp.headers["etag"] == f'"{hashlib.sha256(expected).hexdigest()}"'


def _seed_one_session(monkeypatch, tmp_path, sid: str = "s-offloop"):
    import hermes_state
    from hermes_state import SessionDB

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(hermes_state, "DEFAULT_DB_PATH", home / "state.db")
    db = SessionDB(db_path=home / "state.db")
    try:
        db.create_session(sid, source="desktop", model="fake-model")
        db.append_message(session_id=sid, role="user", content="hello")
    finally:
        db.close()


def test_get_session_detail_serializes_conditional_response_off_event_loop(monkeypatch, tmp_path):
    from hermes_cli.web_routers import sessions as sessions_mod

    _seed_one_session(monkeypatch, tmp_path)
    real_fn = sessions_mod._conditional_list_response
    seen: list[int] = []

    def _spy(request, payload):
        seen.append(threading.get_ident())
        return real_fn(request, payload)

    monkeypatch.setattr(sessions_mod, "_conditional_list_response", _spy)

    async def _exercise():
        loop_tid = threading.get_ident()
        resp = await sessions_mod.get_session_detail("s-offloop", profile="default", request=_make_request())
        return loop_tid, resp

    loop_tid, resp = asyncio.run(_exercise())
    assert resp.status_code == 200
    assert seen and seen[0] != loop_tid, "get_session_detail serialized on the event loop"


def test_get_session_messages_serializes_conditional_response_off_event_loop(monkeypatch, tmp_path):
    from hermes_cli.web_routers import sessions as sessions_mod

    _seed_one_session(monkeypatch, tmp_path)
    real_fn = sessions_mod._conditional_list_response
    seen: list[int] = []

    def _spy(request, payload):
        seen.append(threading.get_ident())
        return real_fn(request, payload)

    monkeypatch.setattr(sessions_mod, "_conditional_list_response", _spy)

    async def _exercise():
        loop_tid = threading.get_ident()
        resp = await sessions_mod.get_session_messages(
            "s-offloop", profile="default", limit=50, offset=0, order="latest",
            include_compacted=False, inline_images=True, tool_preview_chars=None,
            before_cursor=None, request=_make_request(),
        )
        return loop_tid, resp

    loop_tid, resp = asyncio.run(_exercise())
    assert resp.status_code == 200
    assert seen and seen[0] != loop_tid, "get_session_messages serialized on the event loop"
