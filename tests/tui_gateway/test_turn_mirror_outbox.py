"""Durable mirror outbox: idempotency, per-chat ordering, retry/backoff and profile context."""

from __future__ import annotations

import json
import time

import pytest

from tui_gateway import turn_mirror_outbox as outbox
from tui_gateway.turn_mirror import MirrorPlan

_REAL_ENSURE_WORKER = outbox._ensure_worker


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(outbox, "_db_path", lambda: str(tmp_path / "outbox.db"))
    monkeypatch.setattr(outbox, "_ensure_worker", lambda *a, **k: None)
    monkeypatch.setattr(outbox, "_WORKERS", set())
    monkeypatch.setattr(outbox, "_RESUMED", False)
    yield


def _plan(message="m", chat_id="1", media=()):
    return MirrorPlan(platform="telegram", chat_id=chat_id, message=message,
                      silent=True, chunk_indicators=True, media_files=tuple(media))


def _rows():
    with outbox._connect() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM outbox ORDER BY created_at, id")]


class TestEnqueue:
    def test_dedupes_by_key(self):
        outbox.enqueue(_plan("one"), "sid:1")
        outbox.enqueue(_plan("two"), "sid:1")
        rows = _rows()
        assert len(rows) == 1
        assert rows[0]["message"] == "one"

    def test_stores_media_and_options(self):
        outbox.enqueue(_plan("m", media=(("/tmp/a.png", False),)), "sid:2")
        row = _rows()[0]
        assert json.loads(row["media_json"]) == [["/tmp/a.png", False]]
        assert row["silent"] == 1 and row["chunk_indicators"] == 1


class TestDrain:
    def test_enqueue_spawns_a_worker_and_delivers(self, monkeypatch):
        sent = []
        monkeypatch.setattr(outbox, "_ensure_worker", _REAL_ENSURE_WORKER)
        monkeypatch.setattr(outbox, "_send", lambda row: (sent.append(row["message"]), (True, "", None))[1])
        outbox.enqueue(_plan("live"), "s:live")
        for _ in range(100):
            if sent:
                break
            time.sleep(0.01)
        assert sent == ["live"]
        assert _rows() == []

    def test_strict_per_chat_order(self, monkeypatch):
        sent = []
        monkeypatch.setattr(outbox, "_send", lambda row: (sent.append(row["message"]), (True, "", None))[1])
        for i, text in enumerate(("a", "b", "c")):
            outbox.enqueue(_plan(text), f"sid:{i}")
        outbox._drain("telegram", "1")
        assert sent == ["a", "b", "c"]
        assert _rows() == []

    def test_other_chats_are_independent(self, monkeypatch):
        sent = []
        monkeypatch.setattr(outbox, "_send", lambda row: (sent.append((row["chat_id"], row["message"])), (True, "", None))[1])
        outbox.enqueue(_plan("a", chat_id="1"), "s:1")
        outbox.enqueue(_plan("b", chat_id="2"), "s:2")
        outbox._drain("telegram", "2")
        assert sent == [("2", "b")]
        assert len(_rows()) == 1

    def test_transient_failure_retries_then_succeeds(self, monkeypatch):
        calls = []
        monkeypatch.setattr(outbox, "_BACKOFF_SECONDS", (0.01,))

        def send(row):
            calls.append(row["message"])
            return (False, "boom", None) if len(calls) == 1 else (True, "", None)

        monkeypatch.setattr(outbox, "_send", send)
        outbox.enqueue(_plan("a"), "s:1")
        outbox._drain("telegram", "1")
        assert calls == ["a", "a"]
        assert _rows() == []

    def test_gives_up_after_max_attempts(self, monkeypatch):
        monkeypatch.setattr(outbox, "MAX_ATTEMPTS", 2)
        monkeypatch.setattr(outbox, "_BACKOFF_SECONDS", (0.01,))
        monkeypatch.setattr(outbox, "_send", lambda row: (False, "nope", None))
        outbox.enqueue(_plan("a"), "s:1")
        outbox._drain("telegram", "1")
        rows = _rows()
        assert len(rows) == 1
        assert rows[0]["state"] == "failed"
        assert rows[0]["attempts"] == 2

    def test_flood_wait_is_honoured(self):
        outbox.enqueue(_plan("a"), "s:1")
        row = outbox._claim("telegram", "1")
        assert row is not None
        before = time.time()
        outbox._finish(row, False, "flood_control:42", outbox._flood_wait("flood_control:42"))
        stored = _rows()[0]
        assert stored["state"] == "pending"
        assert stored["next_at"] - before >= 40


class TestRecovery:
    def test_stale_sending_rows_become_pending(self, monkeypatch):
        ensured = []
        monkeypatch.setattr(outbox, "_ensure_worker", lambda *a: ensured.append(a))
        outbox.enqueue(_plan("a"), "s:1")
        ensured.clear()
        with outbox._connect() as conn:
            conn.execute("UPDATE outbox SET state='sending', updated_at=?", (time.time() - 9999,))
            conn.commit()
        outbox.resume_pending()
        assert _rows()[0]["state"] == "pending"
        assert ensured == [("telegram", "1")]

    def test_worker_uses_profile_bound_spawn(self, monkeypatch):
        spawned = []

        class FakeThread:
            def start(self):
                pass

        monkeypatch.setattr(outbox, "_ensure_worker", _REAL_ENSURE_WORKER)
        monkeypatch.setattr("agent.memory_provider.spawn_context_thread",
                            lambda **kw: (spawned.append(kw), FakeThread())[1])
        outbox._ensure_worker("telegram", "9")
        assert spawned and spawned[0]["name"] == "turn-mirror-telegram"


class TestSend:
    def test_forwards_media_and_options(self, monkeypatch):
        calls = []

        async def fake_send(platform, pconfig, chat_id, message, **kwargs):
            calls.append((platform, chat_id, message, kwargs))
            return {"success": True}

        monkeypatch.setattr("gateway.outbound.senders._registry_standalone_send", fake_send)
        outbox.enqueue(_plan("m", media=(("/tmp/a.png", False),)), "s:1")
        row = _rows()[0]
        ok, error, wait = outbox._send(row)
        assert ok and error == "" and wait is None
        assert calls[0][3]["media_files"] == [("/tmp/a.png", False)]
        assert calls[0][3]["silent"] is True
