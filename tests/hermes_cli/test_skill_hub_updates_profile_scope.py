from __future__ import annotations

import asyncio
import threading

import pytest

pytest.importorskip("fastapi")


@pytest.fixture
def client(monkeypatch, _isolate_hermes_home):
    from starlette.testclient import TestClient

    import hermes_state
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    from hermes_constants import get_hermes_home

    monkeypatch.setitem(hermes_state.__dict__, "DEFAULT_DB_PATH", get_hermes_home() / "state.db")
    with TestClient(app, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN}) as client:
        yield client


def test_a_slow_update_check_does_not_block_a_skills_request(client, monkeypatch):
    in_fetch, release = threading.Event(), threading.Event()

    def slow_check():
        in_fetch.set()
        release.wait(timeout=30)
        return []

    monkeypatch.setattr("tools.skills_hub_install.check_for_skill_updates", slow_check)
    results: dict[str, int] = {}

    def get(name: str, path: str) -> None:
        results[name] = client.get(path).status_code

    updates = threading.Thread(target=get, args=("updates", "/api/skills/hub/updates"), daemon=True)
    updates.start()
    skills = None
    try:
        assert in_fetch.wait(timeout=10), "the update route never reached the hub fetch"
        skills = threading.Thread(target=get, args=("skills", "/api/skills"), daemon=True)
        skills.start()
        skills.join(timeout=10)
        assert not skills.is_alive(), "a skills request waited for the hub update fetch"
        assert results["skills"] == 200
    finally:
        release.set()
        updates.join(timeout=10)
        if skills is not None:
            skills.join(timeout=10)
    assert not updates.is_alive()
    assert results["updates"] == 200


def test_update_requests_share_fetch_after_first_caller_cancels(client, monkeypatch):
    import httpx
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    from tests.waiting import async_wait_until

    in_fetch, release = threading.Event(), threading.Event()
    calls = []
    row = {"name": "example", "identifier": "example", "source": "official", "status": "update_available"}

    def check():
        calls.append(1)
        in_fetch.set()
        release.wait(timeout=30)
        return [row]

    monkeypatch.setattr("tools.skills_hub_install.check_for_skill_updates", check)

    async def drive():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver",
            headers={_SESSION_HEADER_NAME: _SESSION_TOKEN},
        ) as http:
            first = asyncio.create_task(http.get("/api/skills/hub/updates", params={"profile": "current"}))
            second = None
            try:
                assert await asyncio.to_thread(in_fetch.wait, 10), "the first request never reached the fetch"
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first
                second = asyncio.create_task(http.get("/api/skills/hub/updates", params={"profile": "current"}))

                def second_in_route():
                    for task in asyncio.all_tasks():
                        coroutine = task.get_coro()
                        while coroutine is not None:
                            code = getattr(coroutine, "cr_code", None)
                            if code is not None and code.co_name == "list_skill_hub_updates":
                                return getattr(coroutine, "cr_await", None) is not None
                            coroutine = getattr(coroutine, "cr_await", None)
                    return False

                await async_wait_until(second_in_route, timeout=10)
                assert not second.done()
                release.set()
                response = await asyncio.wait_for(second, timeout=10)
                assert response.status_code == 200
                assert response.json() == {"updates": [{k: row[k] for k in ("name", "identifier", "source")}]}
                assert len(calls) == 1
            finally:
                release.set()
                if second is not None and not second.done():
                    second.cancel()
                    await asyncio.gather(second, return_exceptions=True)
                if not first.done():
                    first.cancel()
                    await asyncio.gather(first, return_exceptions=True)

    client.portal.call(drive)
