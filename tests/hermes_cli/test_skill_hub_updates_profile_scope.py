from __future__ import annotations

import asyncio
import json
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


def test_update_requests_share_fetch_after_first_caller_cancels(client, monkeypatch, tmp_path):
    import httpx
    from hermes_cli import profiles
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tests.waiting import async_wait_until
    from tools.skills_hub_models import SkillBundle

    homes = {"alpha": tmp_path / "alpha", "beta": profiles.get_profile_dir("beta")}
    for name, home in homes.items():
        (home / "skills" / name).mkdir(parents=True)
        (home / "skills" / ".hub").mkdir()
        (home / "config.yaml").write_text("{}\n")
        (home / "skills" / ".hub" / "lock.json").write_text(json.dumps({
            "version": 1, "installed": {name: {
                "source": "probe", "identifier": name, "install_path": name, "content_hash": "old",
            }},
        }))

    in_fetch, release = threading.Event(), threading.Event()
    calls = []

    class Source:
        def source_id(self):
            return "probe"

        def fetch(self, identifier):
            calls.append(identifier)
            in_fetch.set()
            release.wait(timeout=30)
            return SkillBundle(name=identifier, files={"SKILL.md": identifier}, source="probe",
                               identifier=identifier, trust_level="community")

    monkeypatch.setattr("tools.skills_hub_search.create_source_router", lambda **kwargs: [Source()])

    async def drive():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver",
            headers={_SESSION_HEADER_NAME: _SESSION_TOKEN},
        ) as http:
            token = set_hermes_home_override(homes["alpha"])
            first = asyncio.create_task(http.get("/api/skills/hub/updates", params={"profile": "current"}))
            second = None
            other = None
            try:
                assert await asyncio.to_thread(in_fetch.wait, 10), "the first request never reached the fetch"
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first
                second = asyncio.create_task(http.get("/api/skills/hub/updates", params={"profile": "current"}))

                def tasks_in_route():
                    waiting = 0
                    for task in asyncio.all_tasks():
                        coroutine = task.get_coro()
                        while coroutine is not None:
                            code = getattr(coroutine, "cr_code", None)
                            if code is not None and code.co_name == "list_skill_hub_updates":
                                waiting += getattr(coroutine, "cr_await", None) is not None
                                break
                            coroutine = getattr(coroutine, "cr_await", None)
                    return waiting

                await async_wait_until(lambda: tasks_in_route() == 1, timeout=10)
                assert not second.done()
                reset_hermes_home_override(token)
                token = None
                other = asyncio.create_task(http.get("/api/skills/hub/updates", params={"profile": "beta"}))
                await async_wait_until(lambda: tasks_in_route() == 2, timeout=10)
                assert not release.is_set() and calls.count("alpha") == 1
                release.set()
                response, beta = await asyncio.wait_for(asyncio.gather(second, other), timeout=10)
                assert response.status_code == beta.status_code == 200
                assert response.json() == {"updates": [{"name": "alpha", "identifier": "alpha", "source": "probe"}]}
                assert beta.json() == {"updates": [{"name": "beta", "identifier": "beta", "source": "probe"}]}
                assert calls.count("alpha") == calls.count("beta") == 1
            finally:
                if token is not None:
                    reset_hermes_home_override(token)
                release.set()
                if other is not None and not other.done():
                    other.cancel()
                    await asyncio.gather(other, return_exceptions=True)
                if second is not None and not second.done():
                    second.cancel()
                    await asyncio.gather(second, return_exceptions=True)
                if not first.done():
                    first.cancel()
                    await asyncio.gather(first, return_exceptions=True)

    client.portal.call(drive)
