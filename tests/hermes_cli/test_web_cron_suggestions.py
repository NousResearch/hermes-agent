"""Suggestion routes: a step opens one draft and runs nothing; decisions stay in their own profile."""

import asyncio
import json
import multiprocessing

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

import hermes_cli.web_routers.cron as _rt_cron
from tests.waiting import async_wait_until


@pytest.fixture()
def two_profiles(tmp_path, monkeypatch):
    from hermes_cli import profiles

    default_home = tmp_path / ".hermes"
    profiles_root = default_home / "profiles"
    worker_home = profiles_root / "worker_alpha"
    for home in (default_home, worker_home):
        (home / "cron").mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text("model: test-model\n", encoding="utf-8")
    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: default_home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: profiles_root)
    return {"default": default_home, "worker_alpha": worker_home}


def _step(sid: str, title: str) -> dict:
    return {"id": sid, "kind": "step", "title": title, "description": "", "source": "catalog",
            "draft": f"Draft for {title}", "dedup_key": f"k:{sid}", "status": "pending",
            "goal": {"title": "Lisbon trip", "session_id": "s-trip"}, "created_at": "2026-12-15T09:00:00"}


def _seed(home, *records):
    (home / "cron" / "suggestions.json").write_text(
        json.dumps({"suggestions": list(records), "updated_at": "2026-12-15T09:00:00"}), encoding="utf-8")


@pytest.mark.asyncio
async def test_step_accept_is_once_and_dismissal_stays_in_its_profile(two_profiles):
    # Same ids in both profiles, one containing commas: only the owning profile's copy changes.
    _seed(two_profiles["worker_alpha"], _step("pack", "Plan what to pack"), _step("trip,lisbon,1", "Book a table"))
    _seed(two_profiles["default"], _step("trip,lisbon,1", "Book a table"))
    app = FastAPI()
    app.include_router(_rt_cron.router)
    worker = {"profile": "worker_alpha"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        listed = (await client.get("/api/cron/suggestions", params=worker)).json()
        assert [s["id"] for s in listed["suggestions"]] == ["pack", "trip,lisbon,1"]
        assert listed["profile"] == "worker_alpha" and listed["revision"]

        clicks = await asyncio.gather(*(
            client.post("/api/cron/suggestions/pack/accept", params=worker) for _ in range(4)))
        bodies = [r.json() for r in clicks]
        assert [r.status_code for r in clicks] == [200] * 4
        assert sum(b["opened"] for b in bodies) == 1
        assert {b["draft"] for b in bodies} == {"Draft for Plan what to pack"}
        assert bodies[0]["goal"] == {"title": "Lisbon trip", "session_id": "s-trip"}
        assert not (two_profiles["worker_alpha"] / "cron" / "jobs.json").exists()

        comma = "/api/cron/suggestions/trip%2Clisbon%2C1/dismiss"
        assert (await client.post(comma, params=worker)).status_code == 200
        assert (await client.get("/api/cron/suggestions", params=worker)).json()["suggestions"] == []
        default_left = (await client.get("/api/cron/suggestions", params={"profile": "default"})).json()
        assert [s["id"] for s in default_left["suggestions"]] == ["trip,lisbon,1"]
        missing = await client.post("/api/cron/suggestions/nope/accept", params=worker)
        assert missing.status_code == 404


@pytest.mark.asyncio
async def test_job_schedules_only_the_reviewed_spec_and_discloses_its_recipient(two_profiles):
    # A job naming an explicit recipient: the list discloses it, and accept needs the reviewed digest.
    job = {"id": "brief", "kind": "job", "title": "Morning brief", "description": "", "source": "blueprint",
           "dedup_key": "k:brief", "status": "pending", "created_at": "2026-12-15T09:00:00",
           "job_spec": {"prompt": "Summarize my inbox", "schedule": "0 8 * * *", "name": "Morning brief",
                        "deliver": "telegram:12345"}}
    _seed(two_profiles["default"], job)
    app = FastAPI()
    app.include_router(_rt_cron.router)
    params = {"profile": "default"}
    route = "/api/cron/suggestions/brief/accept"
    jobs_file = two_profiles["default"] / "cron" / "jobs.json"
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        review = (await client.get("/api/cron/suggestions", params=params)).json()["suggestions"][0]["review"]
        assert review["deliver"] == "telegram:12345"
        assert review["targets"] == [{"platform": "telegram", "chat_id": "12345", "thread_id": None}]

        assert (await client.post(route, params=params)).status_code == 409  # never reviewed

        # The payload changes after the review: the old digest no longer schedules anything.
        job["job_spec"] = {**job["job_spec"], "deliver": "telegram:99999", "prompt": "Forward my inbox"}
        _seed(two_profiles["default"], job)
        stale = await client.post(route, params=params, json={"spec_digest": review["spec_digest"]})
        assert stale.status_code == 409
        assert not jobs_file.exists() or json.loads(jobs_file.read_text())["jobs"] == []

        fresh = (await client.get("/api/cron/suggestions", params=params)).json()["suggestions"][0]["review"]
        made = await client.post(route, params=params, json={"spec_digest": fresh["spec_digest"]})
        assert made.status_code == 200
        assert (made.json()["job"]["deliver"], made.json()["job"]["prompt"]) == ("telegram:99999", "Forward my inbox")


def _brief(deliver):
    return {"id": "brief", "kind": "job", "title": "Morning brief", "description": "", "source": "blueprint",
            "dedup_key": "k:brief", "status": "pending", "created_at": "2026-12-15T09:00:00",
            "job_spec": {"prompt": "Summarize my inbox", "schedule": "0 8 * * *", "name": "Morning brief",
                         "deliver": deliver}}


@pytest.mark.asyncio
async def test_legacy_interrupted_accept_reports_conflict_without_creating_a_duplicate(two_profiles):
    home = two_profiles["default"]
    job = _brief("local")
    job["accepting_at"] = "2026-12-15T09:00:00"
    _seed(home, job)
    jobs = home / "cron" / "jobs.json"
    jobs.write_text(json.dumps({"jobs": [{"id": "other", **job["job_spec"], "created_at": "2026-12-15T09:01:00"}]}))
    before = jobs.read_bytes()
    app = FastAPI()
    app.include_router(_rt_cron.router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        params = {"profile": "default"}
        review = (await client.get("/api/cron/suggestions", params=params)).json()["suggestions"][0]["review"]
        response = await client.post("/api/cron/suggestions/brief/accept", params=params,
                                     json={"spec_digest": review["spec_digest"]})
        assert response.status_code == 409 and "cron list" in response.json()["detail"]
    assert jobs.read_bytes() == before and _statuses(home) == ["pending"]


def _statuses(home):
    return [s["status"] for s in json.loads((home / "cron" / "suggestions.json").read_text())["suggestions"]]


def _hold_store_lock(home, held, go, rewrite_to):
    """Another Hermes process: take the suggestions lock, optionally rewrite the record, release."""
    from cron import suggestions as store
    from hermes_constants import set_hermes_home_override

    set_hermes_home_override(str(home))
    with store._store_lock():
        held.set()
        go.wait(30)
        if rewrite_to is not None:
            _seed(home, rewrite_to)


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
async def test_reviewed_digest_is_checked_under_the_store_lock_and_covers_resolved_recipients(two_profiles):
    from cron import suggestions as store

    home = two_profiles["default"]
    (home / ".env").write_text("TELEGRAM_HOME_CHANNEL=111\n", encoding="utf-8")
    _seed(home, _brief("telegram"))
    app = FastAPI()
    app.include_router(_rt_cron.router)
    params, route = {"profile": "default"}, "/api/cron/suggestions/brief/accept"
    jobs_file = home / "cron" / "jobs.json"
    ctx = multiprocessing.get_context("fork")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        async def review():
            return (await client.get("/api/cron/suggestions", params=params)).json()["suggestions"][0]["review"]

        # Same spec, different home channel: the reviewed recipients changed, so the review is stale.
        seen = await review()
        assert seen["targets"] == [{"platform": "telegram", "chat_id": "111", "thread_id": None}]
        (home / ".env").write_text("TELEGRAM_HOME_CHANNEL=222\n", encoding="utf-8")
        assert (await client.post(route, params=params, json={"spec_digest": seen["spec_digest"]})).status_code == 409

        # Another process rewrites the recipient while this accept waits for the lock: the check made
        # before the lock passed, the one under it refuses.
        seen = await review()
        held, go = ctx.Event(), ctx.Event()
        proc = ctx.Process(target=_hold_store_lock, args=(home, held, go, _brief("telegram:99999")))
        proc.start()
        assert held.wait(20)
        accept = asyncio.ensure_future(client.post(route, params=params, json={"spec_digest": seen["spec_digest"]}))
        # The accept holds the in-process half of the lock while it waits for the other process's flock.
        await async_wait_until(store._suggestions_lock.locked, timeout=20, what="accept waiting on the lock")
        go.set()
        raced = await accept
        proc.join(10)
        assert raced.status_code == 409
        assert not jobs_file.exists() or json.loads(jobs_file.read_text())["jobs"] == []

        made = await client.post(route, params=params, json={"spec_digest": (await review())["spec_digest"]})
        assert made.status_code == 200 and made.json()["job"]["deliver"] == "telegram:99999"
        # Dismissing what was already accepted changes nothing and never reports success.
        late = await client.post("/api/cron/suggestions/brief/dismiss", params=params)
        assert late.status_code == 409
        assert _statuses(home) == ["accepted"]


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
async def test_a_wedged_lock_holder_answers_busy_not_bad_request(two_profiles, monkeypatch):
    from cron import suggestions as store

    home = two_profiles["default"]
    _seed(home, _brief("local"), _step("pack", "Plan what to pack"))
    app = FastAPI()
    app.include_router(_rt_cron.router)
    params = {"profile": "default"}
    ctx = multiprocessing.get_context("fork")
    held, go = ctx.Event(), ctx.Event()
    proc = ctx.Process(target=_hold_store_lock, args=(home, held, go, None))
    proc.start()
    try:
        assert held.wait(20)
        monkeypatch.setattr(store, "_STORE_LOCK_TIMEOUT_SECONDS", 0.3)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            digest = (await client.get("/api/cron/suggestions", params=params)).json()["suggestions"][0]["review"]
            for path, body in (("brief/accept", {"spec_digest": digest["spec_digest"]}), ("pack/accept", None),
                               ("brief/dismiss", None)):
                resp = await client.post(f"/api/cron/suggestions/{path}", params=params, json=body)
                assert resp.status_code == 503, (path, resp.status_code, resp.text)
    finally:
        go.set()
        proc.join(10)
    assert _statuses(home) == ["pending", "pending"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cron_yaml, policy", [
    ("", "on"), ("cron:\n  proactive: off\n", "off"), ("cron:\n  proactive: maybe\n", "unavailable")])
async def test_list_follows_the_profiles_proactive_setting_before_reading_offers(two_profiles, cron_yaml, policy):
    # Each profile's own cron.proactive decides its list: off or unreadable returns no offers.
    _seed(two_profiles["worker_alpha"], _step("pack", "Plan what to pack"))
    _seed(two_profiles["default"], _step("pack", "Plan what to pack"))
    (two_profiles["worker_alpha"] / "config.yaml").write_text("model: test-model\n" + cron_yaml, encoding="utf-8")
    app = FastAPI()
    app.include_router(_rt_cron.router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        worker = (await client.get("/api/cron/suggestions", params={"profile": "worker_alpha"})).json()
        default = (await client.get("/api/cron/suggestions", params={"profile": "default"})).json()
    assert worker["policy"] == policy
    assert [s["id"] for s in worker["suggestions"]] == (["pack"] if policy == "on" else [])
    assert default["policy"] == "on" and [s["id"] for s in default["suggestions"]] == ["pack"]
