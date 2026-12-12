"""A slow transcript read never holds the executor every other endpoint's ``asyncio.to_thread`` runs on
(#164919, upstream 32ca0c45, card 8916).

Opening a chat with ``GET /api/sessions/{id}/messages`` reads the compression lineage; on a long chat
that read could take seconds, and a burst of opens (plus the client's retries after its 30 s timeout)
parked every worker of the loop's default executor, so ``/api/config``, ``/api/profiles`` and the rest
queued behind it. Transcript reads now run on their own 4-thread pool (``_TRANSCRIPT_POOL``).
"""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tests.waiting import async_wait_until

DEFAULT_WORKERS = 2


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli.web_routers import sessions

    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, "slow-sess", "desktop")
        db.messages.append_batch("slow-sess", [NewMessage(role="user", content="hello", timestamp=1_780_000_000.0)])

    release = threading.Event()
    stuck: list[int] = []
    real_with_db = sessions._with_db

    def slow_with_db(*args, **kwargs):
        stuck.append(threading.get_ident())
        release.wait(10)
        return real_with_db(*args, **kwargs)

    monkeypatch.setattr(sessions, "_with_db", slow_with_db)
    application = FastAPI()
    application.include_router(sessions.manage_router)

    @application.get("/probe")
    async def probe():
        return {"ok": await asyncio.to_thread(lambda: True)}

    yield application, release, stuck
    release.set()


def test_other_endpoints_answer_while_transcript_reads_are_stuck(app):
    application, release, stuck = app

    async def scenario():
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(DEFAULT_WORKERS))
        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            opens = [asyncio.create_task(client.get(
                "/api/sessions/slow-sess/messages?include_compacted=true&limit=120&order=latest"))
                for _ in range(DEFAULT_WORKERS * 2)]
            await async_wait_until(lambda: len(stuck) >= DEFAULT_WORKERS, timeout=5)
            try:
                probe = await asyncio.wait_for(client.get("/probe"), timeout=3)
            finally:
                release.set()
            answers = await asyncio.gather(*opens)
        return probe, answers

    probe, answers = asyncio.run(scenario())
    assert probe.json() == {"ok": True}
    assert [answer.status_code for answer in answers] == [200] * len(answers)
    assert all(answer.json()["messages"][0]["content"] == "hello" for answer in answers)
