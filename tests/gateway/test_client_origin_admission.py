"""Canonical admission, managed-worker restore, and legacy persistence for client_origin."""

import json
from types import SimpleNamespace
import pytest

from gateway.session_managed_worker import worker_turn_scope


@pytest.mark.asyncio
async def test_canonical_admission_commits_normalizes_and_bounds_client_origin(tmp_path, monkeypatch):
    from gateway.response_filters import display_metadata_for_event
    from gateway.session_authority import admission_row
    from gateway.session_controls import AuthorityConnection
    from gateway.session_display import restore_display
    from gateway.session_persistence import authority_persistence
    from tests.gateway.test_surface_admission import _authority

    seen = []

    async def answer(event):
        stray = SimpleNamespace(message_id="other", internal=False, metadata={})
        seen.append(
            (
                event.text,
                display_metadata_for_event(event),
                display_metadata_for_event(stray),
            )
        )
        return "ok"

    authority = await _authority(tmp_path, monkeypatch, answer)
    conn = AuthorityConnection(authority, object(), {"user_id": "owner"})
    try:
        await conn.dispatch({"id": 1, "method": "session.resume", "params": {"session_id": "s"}})
        for rid, extra in (
            ("mac", {"client_origin": {"client_id": "desktop", "input_kind": "keyboard"}}),
            ("phone-mic", {"client_origin": {"client_id": "kyllene", "input_kind": "mic"}}),
            ("untagged", {}),
        ):
            res = await conn.dispatch(
                {
                    "id": 2,
                    "method": "prompt.submit",
                    "params": {
                        "session_id": "s",
                        "submission_id": rid,
                        "text": rid,
                        **extra,
                    },
                }
            )
            assert res.get("result", {}).get("status") == "queued", res
            await authority.sessions["s"].task

        bad = await conn.dispatch(
            {
                "id": 3,
                "method": "prompt.submit",
                "params": {
                    "session_id": "s",
                    "submission_id": "bad",
                    "text": "x",
                    "client_origin": {"client_id": "bad\ninject"},
                },
            }
        )
        assert bad["error"]["message"] == "invalid_params", bad
    finally:
        await conn.close()

    rows = {
        r["request_id"]: r
        for r in (
            admission_row(row)
            for row in authority_persistence(authority).admissions.list(session_id="s", pending_only=False)
        )
    }
    assert rows["mac"]["payload"]["display_v1"] == {
        "client_origin": {"client_id": "desktop", "input_kind": "text"}
    }
    assert rows["phone-mic"]["payload"]["display_v1"] == {
        "client_origin": {"client_id": "kyllene", "input_kind": "voice"}
    }
    assert "display_v1" not in rows["untagged"]["payload"]
    assert restore_display(rows["phone-mic"]["payload"]["display_v1"]) == rows["phone-mic"]["payload"]["display_v1"]
    assert seen == [
        ("mac", {"client_origin": {"client_id": "desktop", "input_kind": "text"}}, {}),
        ("phone-mic", {"client_origin": {"client_id": "kyllene", "input_kind": "voice"}}, {}),
        ("untagged", {}, {}),
    ]


def test_worker_display_kwargs_includes_client_origin_and_title_preview():
    from gateway.session_display import display_turn_scope, worker_display_kwargs

    with display_turn_scope(
        "adm-1",
        {
            "kind": "hidden",
            "title_preview": "preview",
            "client_origin": {"client_id": "desktop", "input_kind": "text"},
        },
    ):
        assert worker_display_kwargs() == {
            "persist_user_display_kind": "hidden",
            "persist_user_display_metadata": {
                "title_preview": "preview",
                "client_origin": {"client_id": "desktop", "input_kind": "text"},
            },
        }


def test_managed_worker_turn_scope_restores_client_origin_and_rejects_invalid_bootstrap():
    from gateway.session_display import worker_display_kwargs

    frame = {
        "route": "r1",
        "scope": {"execution_id": "exec-1"},
        "policy": {
            "request_json": json.dumps(
                {
                    "turn_v1": {
                        "finite": False,
                        "unattended": False,
                        "yolo": False,
                        "display_v1": {
                            "client_origin": {"client_id": "kyllene", "input_kind": "voice"}
                        },
                    }
                }
            )
        },
    }
    with worker_turn_scope(frame):
        assert worker_display_kwargs() == {
            "persist_user_display_metadata": {
                "client_origin": {"client_id": "kyllene", "input_kind": "voice"}
            }
        }

    bad_frame = {
        "route": "r1",
        "scope": {"execution_id": "exec-2"},
        "policy": {
            "request_json": json.dumps(
                {
                    "turn_v1": {
                        "finite": False,
                        "unattended": False,
                        "yolo": False,
                        "display_v1": {
                            "client_origin": {"client_id": "bad\nid", "input_kind": "text"}
                        },
                    }
                }
            )
        },
    }
    with pytest.raises(ValueError, match="invalid_managed_worker_bootstrap"):
        with worker_turn_scope(bad_frame):
            pass


def test_legacy_write_and_persist_submit_user_row_keeps_client_origin_and_accept_metadata(monkeypatch, tmp_path):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import transcript_rows
    from tests.fixtures.storage_seed import seed_session
    from tui_gateway import server

    desktop_origin = {"client_id": "desktop", "input_kind": "text"}
    phone_origin = {"client_id": "kyllene", "input_kind": "voice"}

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    db = open_persistence(profile_scope(home=tmp_path))
    key = seed_session(db, "s-legacy", "tui")
    session = {"session_key": key}
    monkeypatch.setattr(server, "_get_db", lambda: db)
    try:
        server._persist_submit_user_row(session, "hello mac", None, display_metadata={"client_origin": desktop_origin})
        staged = session["_submit_user_row"]
        assert staged["display_metadata"] == {"client_origin": desktop_origin}

        queued_staged = server._write_submit_user_row(
            session,
            "queued phone",
            None,
            accept_metadata={"_queued_prompt": True},
            display_metadata={"client_origin": phone_origin},
        )
        assert queued_staged is not None
        assert queued_staged["display_metadata"] == {"client_origin": phone_origin, "_queued_prompt": True}

        rows = transcript_rows(db, key)
        assert [r["content"] for r in rows] == ["hello mac", "queued phone"]
        assert rows[0]["display_metadata"] == {"client_origin": desktop_origin}
        assert rows[1]["display_metadata"] == {"client_origin": phone_origin, "_queued_prompt": True}
    finally:
        db.close()


def test_submit_precheck_rejects_malformed_origin_and_accepts_kyllene_voice():
    from tui_gateway import server

    _, _, _, bad = server._submit_precheck(
        "1", {"session_id": "s", "text": "hi", "client_origin": {"client_id": "bad\ninject"}}
    )
    assert bad is not None
    assert bad["error"]["code"] == 4000
    assert "client_origin" in bad["error"]["message"]

    _, _, meta, ok = server._submit_precheck(
        "2",
        {
            "session_id": "s",
            "text": "voice from phone",
            "client_origin": {"client_id": "kyllene", "input_kind": "mic"},
        },
    )
    assert ok is None
    assert meta["client_origin"] == {"client_id": "kyllene", "input_kind": "voice"}


def test_nonlocal_platform_turn_stamps_origin_and_local_stays_untagged():
    from gateway.config import Platform
    from gateway.platforms.base import MessageEvent, MessageType
    from gateway.response_filters import _platform_client_origin_metadata
    from gateway.session import SessionSource

    tg_source = SessionSource(platform=Platform.TELEGRAM, chat_id="123")
    tg_text = MessageEvent(text="hi", source=tg_source, message_type=MessageType.TEXT)
    assert _platform_client_origin_metadata(tg_source, tg_text, {}) == {
        "client_origin": {"client_id": "telegram", "input_kind": "text"}
    }

    tg_voice = MessageEvent(text="spoken", source=tg_source, message_type=MessageType.VOICE)
    assert _platform_client_origin_metadata(tg_source, tg_voice, {}) == {
        "client_origin": {"client_id": "telegram", "input_kind": "voice"}
    }

    local_source = SessionSource(platform=Platform.LOCAL, chat_id="s1")
    local_event = MessageEvent(text="hi", source=local_source, message_type=MessageType.TEXT)
    assert _platform_client_origin_metadata(local_source, local_event, {}) == {}

