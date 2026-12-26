"""Overlapping aggregate polls share a read; validators and encodings stay request-local."""

import asyncio
from collections import Counter
from pathlib import Path
from threading import Event, Thread

import httpx
import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from tests.waiting import async_wait_until


def _seed_sessions(home: Path, names: tuple[str, ...], *, large: bool = False) -> None:
    from hermes_state import SessionDB

    home.mkdir(parents=True, exist_ok=True)
    db = SessionDB(db_path=home / "state.db")
    try:
        for index, name in enumerate(names):
            db.create_session(name, source="cli")
            if large:
                db.set_session_title(name, f"{name}: " + "title-padding " * 6)
                db.append_message(session_id=name, role="user", content="preview " + "message-padding " * 20)
            else:
                db.set_session_title(name, name)
    finally:
        db.close()


def test_overlapping_profile_session_requests_share_only_the_active_read(tmp_path, monkeypatch):
    from hermes_cli.web_routers import profiles

    targets = [(name, tmp_path / name) for name in ("default", "one", "two", "three", "four")]
    for name, home in targets:
        _seed_sessions(home, (f"chat-{name}",))

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(profiles, "_profile_targets", lambda _label: targets)
    read = profiles._read_profile_db
    release = Event()
    calls = Counter()

    async def exercise():
        loop = asyncio.get_running_loop()
        reading = asyncio.Event()
        second_entered = asyncio.Event()

        def read_profile(name, *args):
            calls[name] += 1
            if name == "default":
                loop.call_soon_threadsafe(reading.set)
                assert release.wait(5)
            return read(name, *args)

        monkeypatch.setattr(profiles, "_read_profile_db", read_profile)
        app = FastAPI()
        app.include_router(profiles.sessions_router)

        async def observed_app(scope, receive, send):
            if (b"if-none-match", b"*") in scope["headers"]:
                second_entered.set()
            await app(scope, receive, send)

        url = "/api/profiles/sessions?profile=all"
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=observed_app), base_url="http://test"
        ) as client:
            first = asyncio.create_task(client.get(url))
            try:
                await asyncio.wait_for(reading.wait(), 5)
                second = asyncio.create_task(client.get(url, headers={"If-None-Match": "*"}))
                await asyncio.wait_for(second_entered.wait(), 5)
            finally:
                release.set()

            regular, conditional = await asyncio.gather(first, second)
            assert regular.status_code == 200
            assert regular.json()["profile_totals"] == dict.fromkeys(calls, 1)
            assert conditional.status_code == 304
            assert conditional.headers["etag"] == regular.headers["etag"]
            assert conditional.content == b""
            assert calls == dict.fromkeys((name for name, _ in targets), 1)

            later = await client.get(url)
            assert later.status_code == 200
            assert calls == dict.fromkeys((name for name, _ in targets), 2)

    asyncio.run(exercise())


def test_overlapping_gzip_and_identity_requests_keep_variants_request_local(tmp_path, monkeypatch):
    from hermes_cli.web_routers import profiles
    from hermes_cli.web_server import _NegotiatedGZipMiddleware

    home = tmp_path / "default"
    _seed_sessions(home, tuple(f"mixed-{i}" for i in range(8)), large=True)
    targets = [("default", home)]
    monkeypatch.setattr(profiles, "_profile_targets", lambda _label: targets)
    original = profiles._read_profile_db
    release = Event()
    calls = Counter()

    async def exercise():
        loop = asyncio.get_running_loop()
        reading = asyncio.Event()
        second_entered = asyncio.Event()

        def read_profile(name, *args):
            calls[name] += 1
            if name == "default" and calls[name] == 1:
                loop.call_soon_threadsafe(reading.set)
                assert release.wait(5)
            return original(name, *args)

        monkeypatch.setattr(profiles, "_read_profile_db", read_profile)
        app = FastAPI()
        app.add_middleware(_NegotiatedGZipMiddleware, minimum_size=1024, compresslevel=5)
        app.include_router(profiles.sessions_router)

        async def observed_app(scope, receive, send):
            if (b"if-none-match", b"*") in scope["headers"]:
                second_entered.set()
            await app(scope, receive, send)

        url = "/api/profiles/sessions?profile=all&limit=50"
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=observed_app), base_url="http://test"
        ) as client:
            identity_task = asyncio.create_task(
                client.get(url, headers={"Accept-Encoding": "identity"})
            )
            try:
                await asyncio.wait_for(reading.wait(), 5)
                gzip_conditional = asyncio.create_task(
                    client.get(
                        url, headers={"Accept-Encoding": "gzip", "If-None-Match": "*"}
                    )
                )
                await asyncio.wait_for(second_entered.wait(), 5)
            finally:
                release.set()
            identity, conditional = await asyncio.gather(identity_task, gzip_conditional)

            assert identity.status_code == 200
            assert identity.headers.get("content-encoding") is None
            identity_etag = identity.headers["etag"]
            assert conditional.status_code == 304
            assert conditional.content == b""
            assert conditional.headers["etag"] != identity_etag
            assert conditional.headers["etag"].startswith('"')
            assert "accept-encoding" in conditional.headers.get("vary", "").lower()
            assert calls == {"default": 1}

    asyncio.run(exercise())


def test_different_filters_run_concurrently_and_keep_their_own_payloads(tmp_path, monkeypatch):
    from hermes_cli.web_routers import profiles

    home = tmp_path / "default"
    _seed_sessions(home, ("alpha-chat", "beta-chat"))
    # Give each chat a matching title so the filter echo and rows prove which read answered.
    from hermes_state import SessionDB

    db = SessionDB(db_path=home / "state.db")
    try:
        db.set_session_title("alpha-chat", "Alpha report")
        db.set_session_title("beta-chat", "Beta report")
    finally:
        db.close()

    targets = [("default", home)]
    monkeypatch.setattr(profiles, "_profile_targets", lambda _label: targets)
    original = profiles._read_profile_db
    release = Event()
    calls = []

    async def exercise():
        loop = asyncio.get_running_loop()
        first_entered = asyncio.Event()

        def read_profile(name, *args):
            calls.append(name)
            if len(calls) == 1:
                loop.call_soon_threadsafe(first_entered.set)
                assert release.wait(5)
            return original(name, *args)

        monkeypatch.setattr(profiles, "_read_profile_db", read_profile)
        app = FastAPI()
        app.include_router(profiles.sessions_router)
        url = "/api/profiles/sessions?profile=all&limit=50"
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            alpha = asyncio.create_task(client.get(url + "&search=alpha"))
            try:
                await asyncio.wait_for(first_entered.wait(), 5)
                beta = asyncio.create_task(client.get(url + "&search=beta"))
                # A different filter must not queue behind the blocked alpha read.
                await async_wait_until(
                    lambda: len(calls) >= 2, timeout=5, what="second filter's read to start"
                )
            finally:
                release.set()
            first_response, second_response = await asyncio.gather(alpha, beta)

            assert first_response.status_code == 200
            assert second_response.status_code == 200
            assert first_response.json()["search"] == "alpha"
            assert second_response.json()["search"] == "beta"
            assert {row["id"] for row in first_response.json()["sessions"]} == {"alpha-chat"}
            assert {row["id"] for row in second_response.json()["sessions"]} == {"beta-chat"}
            assert calls == ["default", "default"]

    asyncio.run(exercise())


def test_cancelled_queued_read_never_runs_and_leaves_no_cache(monkeypatch):
    from hermes_cli import web_read_coalescing as coalescing

    monkeypatch.setattr(coalescing, "_MAX_CONCURRENT_READS", 1)
    calls = []
    first_started = Event()
    queued_started = Event()
    release_first = Event()

    def read(key):
        calls.append(key)
        if key == "first":
            first_started.set()
            assert release_first.wait(5)
        elif key == "queued":
            queued_started.set()
        return key

    wrapped = coalescing.coalesced_read(read)

    async def exercise():
        first = asyncio.create_task(wrapped("first"))
        try:
            await async_wait_until(first_started.is_set, timeout=5, what="first read to start")
            queued = asyncio.create_task(wrapped("queued"))
            # Let the queued wrapper create its flight and wait on admission.
            await asyncio.sleep(0)
            queued.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued
            # Only the first wrapped task and its worker task remain; the queued
            # flight must be cancelled, not left waiting for admission.
            await async_wait_until(
                lambda: len(asyncio.all_tasks()) == 3,
                timeout=5,
                what="queued read to be cancelled",
            )
            assert not queued_started.is_set()
            assert calls == ["first"]
        finally:
            release_first.set()

        assert await first == "first"
        assert not queued_started.is_set()
        assert calls == ["first"]
        # Nothing was cached: the same key reads again now.
        assert await wrapped("queued") == "queued"
        assert calls == ["first", "queued"]

    asyncio.run(exercise())


def test_last_waiter_cancelled_during_threadpool_admission():
    import anyio.to_thread
    from hermes_cli.web_read_coalescing import coalesced_read

    async def scenario():
        limiter = anyio.to_thread.current_default_thread_limiter()
        previous = limiter.total_tokens
        seen = []

        @coalesced_read
        def read(key):
            seen.append(key)

        try:
            limiter.total_tokens = 1
            async with limiter:
                task = asyncio.create_task(read('cancelled'))
                await async_wait_until(lambda: limiter.statistics().tasks_waiting == 1)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            await read('current')
            assert seen == ['current']
        finally:
            limiter.total_tokens = previous

    asyncio.run(scenario())


def test_failed_read_is_shared_then_retried_not_cached():
    from hermes_cli.web_read_coalescing import coalesced_read

    calls = []
    started = Event()
    release = Event()

    def read(key):
        calls.append(key)
        started.set()
        assert release.wait(5)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return {"key": key}

    wrapped = coalesced_read(read)

    async def exercise():
        first = asyncio.create_task(wrapped("same"))
        await async_wait_until(started.is_set, timeout=5, what="failing read to start")
        second = asyncio.create_task(wrapped("same"))
        # Let the second caller join the in-flight entry before it fails.
        await asyncio.sleep(0)
        release.set()
        results = await asyncio.gather(first, second, return_exceptions=True)
        assert all(isinstance(result, RuntimeError) for result in results)
        assert calls == ["same"]
        assert await wrapped("same") == {"key": "same"}
        assert calls == ["same", "same"]

    asyncio.run(exercise())


def test_same_arguments_in_different_profile_homes_are_not_shared(monkeypatch):
    from hermes_cli import web_read_coalescing as coalescing

    current = {"home": "profile-a"}
    monkeypatch.setattr(coalescing, "get_hermes_home", lambda: current["home"])
    started_a = Event()
    release_a = Event()
    calls = []

    def read(label):
        home = current["home"]
        calls.append((home, label))
        if home == "profile-a":
            started_a.set()
            assert release_a.wait(5)
        return home

    wrapped = coalescing.coalesced_read(read)

    async def exercise():
        first = asyncio.create_task(wrapped("same"))
        try:
            await async_wait_until(started_a.is_set, timeout=5, what="profile-a read to start")
            current["home"] = "profile-b"
            # Same bound args but another profile home: must be a distinct, concurrent read.
            second = await asyncio.wait_for(wrapped("same"), 5)
            assert second == "profile-b"
        finally:
            release_a.set()
        assert await first == "profile-a"
        assert calls == [("profile-a", "same"), ("profile-b", "same")]

    asyncio.run(exercise())


def test_profiles_sessions_gzip_and_identity_validators_with_real_middleware(tmp_path, monkeypatch):
    from hermes_cli.web_routers import profiles
    from hermes_cli.web_server import _NegotiatedGZipMiddleware

    home = tmp_path / "default"
    _seed_sessions(home, tuple(f"large-{i}" for i in range(8)), large=True)
    monkeypatch.setattr(profiles, "_profile_targets", lambda _label: [("default", home)])

    app = FastAPI()
    app.add_middleware(_NegotiatedGZipMiddleware, minimum_size=1024, compresslevel=5)
    app.include_router(profiles.sessions_router)
    client = TestClient(app)
    url = "/api/profiles/sessions?profile=all&limit=50"

    identity = client.get(url, headers={"Accept-Encoding": "identity"})
    assert identity.status_code == 200
    assert len(identity.content) > 2048
    assert identity.headers.get("content-encoding") is None
    identity_etag = identity.headers["etag"]
    assert identity_etag.startswith('"') and identity_etag.endswith('"')

    compressed = client.get(url, headers={"Accept-Encoding": "gzip"})
    assert compressed.status_code == 200
    assert compressed.headers.get("content-encoding") == "gzip"
    compressed_etag = compressed.headers["etag"]
    assert compressed_etag.startswith('"') and compressed_etag.endswith('"')
    assert compressed_etag != identity_etag

    # A validator from the other content-coding must never match.
    cross = client.get(
        url, headers={"Accept-Encoding": "identity", "If-None-Match": compressed_etag}
    )
    assert cross.status_code == 200
    assert cross.headers.get("content-encoding") is None
    assert cross.content == identity.content
    assert cross.headers["etag"] == identity_etag

    reverse_cross = client.get(
        url, headers={"Accept-Encoding": "gzip", "If-None-Match": identity_etag}
    )
    assert reverse_cross.status_code == 200
    assert reverse_cross.headers.get("content-encoding") == "gzip"
    assert reverse_cross.headers["etag"] == compressed_etag

    # Each encoding's own validator answers 304 with zero bytes and Vary retained.
    own_identity = client.get(
        url, headers={"Accept-Encoding": "identity", "If-None-Match": identity_etag}
    )
    assert own_identity.status_code == 304
    assert own_identity.content == b""
    assert own_identity.headers["etag"] == identity_etag
    assert "accept-encoding" in own_identity.headers.get("vary", "").lower()

    own_gzip = client.get(
        url, headers={"Accept-Encoding": "gzip", "If-None-Match": compressed_etag}
    )
    assert own_gzip.status_code == 304
    assert own_gzip.content == b""
    assert own_gzip.headers["etag"] == compressed_etag
    assert "accept-encoding" in own_gzip.headers.get("vary", "").lower()


def test_archived_session_is_visible_before_the_earlier_read_finishes(tmp_path, monkeypatch):
    from hermes_cli.web_routers import profiles
    from persistence_assembly import open_persistence, profile_scope

    default_home = tmp_path / "default"
    second_home = tmp_path / "second"
    _seed_sessions(default_home, ("to-archive",))
    _seed_sessions(second_home, ("second-chat",))
    targets = [("default", default_home), ("second", second_home)]
    monkeypatch.setattr(profiles, "_profile_targets", lambda _label: targets)
    original = profiles._read_profile_db
    calls = Counter()

    async def exercise():
        loop = asyncio.get_running_loop()
        at_second = asyncio.Event()
        release = Event()

        def read_profile(name, *args):
            calls[name] += 1
            if name == "second" and calls[name] == 1:
                loop.call_soon_threadsafe(at_second.set)
                assert release.wait(5)
            return original(name, *args)

        monkeypatch.setattr(profiles, "_read_profile_db", read_profile)
        app = FastAPI()
        app.include_router(profiles.sessions_router)
        url = "/api/profiles/sessions?profile=all&archived=only"
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            first = asyncio.create_task(client.get(url))
            try:
                await asyncio.wait_for(at_second.wait(), 5)
                # The first request has read default and is still waiting on second.
                assert not first.done()
                with open_persistence(profile_scope(home=default_home)) as store:
                    store.sessions.set_archived("to-archive", True)
                second = await asyncio.wait_for(client.get(url), 5)
                assert not first.done()
            finally:
                release.set()
            first_response = await asyncio.wait_for(first, 5)
        return first_response, second

    first_response, second_response = asyncio.run(exercise())
    assert second_response.status_code == 200
    assert [row["id"] for row in second_response.json()["sessions"]] == ["to-archive"]
    assert calls == {"default": 2, "second": 2}
    assert first_response.status_code == 200
    assert first_response.json()["sessions"] == []


def test_new_chat_is_visible_before_the_earlier_read_finishes(tmp_path, monkeypatch):
    from hermes_cli.web_routers import profiles
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    default_home = tmp_path / "default"
    second_home = tmp_path / "second"
    _seed_sessions(default_home, ("older-chat",))
    _seed_sessions(second_home, ("second-chat",))
    targets = [("default", default_home), ("second", second_home)]
    monkeypatch.setattr(profiles, "_profile_targets", lambda _label: targets)
    original = profiles._read_profile_db
    calls = Counter()

    async def exercise():
        loop = asyncio.get_running_loop()
        at_second = asyncio.Event()
        release = Event()

        def read_profile(name, *args):
            calls[name] += 1
            if name == "second" and calls[name] == 1:
                loop.call_soon_threadsafe(at_second.set)
                assert release.wait(5)
            return original(name, *args)

        monkeypatch.setattr(profiles, "_read_profile_db", read_profile)
        app = FastAPI()
        app.include_router(profiles.sessions_router)
        url = "/api/profiles/sessions?profile=all&limit=50"
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            first = asyncio.create_task(client.get(url))
            try:
                await asyncio.wait_for(at_second.wait(), 5)
                assert not first.done()
                with open_persistence(profile_scope(home=default_home)) as store:
                    seed_session(store, "fresh-chat", "cli")
                second = await asyncio.wait_for(client.get(url), 5)
                assert not first.done()
            finally:
                release.set()
            first_response = await asyncio.wait_for(first, 5)
        return first_response, second

    first_response, second_response = asyncio.run(exercise())
    assert second_response.status_code == 200
    assert {row["id"] for row in second_response.json()["sessions"]} == {
        "older-chat", "fresh-chat", "second-chat",
    }
    assert calls == {"default": 2, "second": 2}
    assert first_response.status_code == 200
    assert {row["id"] for row in first_response.json()["sessions"]} == {
        "older-chat", "second-chat",
    }


def test_twelve_concurrent_requests_read_five_profiles_once_and_keep_etag(tmp_path, monkeypatch):
    from hermes_cli.web_routers import profiles

    names = ("default", "one", "two", "three", "four")
    targets = [(name, tmp_path / name) for name in names]
    for name, home in targets:
        _seed_sessions(home, (f"chat-{name}",))
    monkeypatch.setattr(profiles, "_profile_targets", lambda _label: targets)
    original = profiles._read_profile_db
    calls = Counter()

    async def exercise():
        loop = asyncio.get_running_loop()
        reading = asyncio.Event()
        release = Event()

        def read_profile(name, *args):
            calls[name] += 1
            if name == "default" and calls[name] == 1:
                loop.call_soon_threadsafe(reading.set)
                assert release.wait(5)
            return original(name, *args)

        monkeypatch.setattr(profiles, "_read_profile_db", read_profile)

        shared = profiles._profiles_sessions_payload_shared
        arrived = 0
        all_inside = asyncio.Event()
        gate = asyncio.Event()

        async def gated(*args, **kwargs):
            nonlocal arrived
            arrived += 1
            if arrived == 12:
                all_inside.set()
            await gate.wait()
            return await shared(*args, **kwargs)

        monkeypatch.setattr(profiles, "_profiles_sessions_payload_shared", gated)
        app = FastAPI()
        app.include_router(profiles.sessions_router)
        url = "/api/profiles/sessions?profile=all&limit=50"
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            requests = [asyncio.create_task(client.get(url)) for _ in range(12)]
            try:
                await asyncio.wait_for(all_inside.wait(), 5)
                gate.set()
                await asyncio.wait_for(reading.wait(), 5)
            finally:
                release.set()
            responses = await asyncio.gather(*requests)
            reads_after_burst = dict(calls)
            etag = responses[0].headers["etag"]
            conditional = await client.get(url, headers={"If-None-Match": etag})
        return responses, conditional, reads_after_burst

    responses, conditional, reads_after_burst = asyncio.run(exercise())
    assert all(response.status_code == 200 for response in responses)
    assert {response.headers["etag"] for response in responses} == {responses[0].headers["etag"]}
    assert all(response.json() == responses[0].json() for response in responses)
    assert reads_after_burst == dict.fromkeys(names, 1)
    assert conditional.status_code == 304
    assert conditional.headers["etag"] == responses[0].headers["etag"]
    assert conditional.content == b""


@pytest.mark.parametrize("failure", ["error", "missing_stat", "no_file"])
def test_untrusted_store_fingerprint_reads_unshared(tmp_path, monkeypatch, failure):
    from hermes_cli.web_routers import profiles

    home = tmp_path / "default"
    _seed_sessions(home, ("chat",))
    monkeypatch.setattr(profiles, "_profile_targets", lambda _label: [("default", home)])

    def broken_fingerprint(*_args, **_kwargs):
        raise RuntimeError("stat failed")

    if failure == "missing_stat":
        monkeypatch.setattr(profiles, "_stat_fingerprint", lambda path: None)
    elif failure == "no_file":
        # Only the change token is unavailable. The reader still has a real store.
        fingerprint = profiles._sidebar_targets_fingerprint

        def without_db_token(*args, **kwargs):
            managed, entries = fingerprint(*args, **kwargs)
            return managed, tuple((name, path, None, *rest) for name, path, _, *rest in entries)

        monkeypatch.setattr(profiles, "_sidebar_targets_fingerprint", without_db_token)
    else:
        monkeypatch.setattr(profiles, "_sidebar_targets_fingerprint", broken_fingerprint)
    original = profiles._read_profile_db
    calls = Counter()

    async def exercise():
        loop = asyncio.get_running_loop()
        reading = asyncio.Event()
        release = Event()

        def read_profile(name, *args):
            calls[name] += 1
            if calls[name] == 1:
                loop.call_soon_threadsafe(reading.set)
                assert release.wait(5)
            return original(name, *args)

        monkeypatch.setattr(profiles, "_read_profile_db", read_profile)
        app = FastAPI()
        app.include_router(profiles.sessions_router)
        url = "/api/profiles/sessions?profile=all"
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            first = asyncio.create_task(client.get(url))
            try:
                await asyncio.wait_for(reading.wait(), 5)
                second = await asyncio.wait_for(client.get(url), 5)
                assert not first.done()
            finally:
                release.set()
            first_response = await asyncio.wait_for(first, 5)
        return first_response, second

    first_response, second_response = asyncio.run(exercise())
    assert first_response.status_code == 200
    assert second_response.status_code == 200
    assert {row["id"] for row in first_response.json()["sessions"]} == {"chat"}
    assert {row["id"] for row in second_response.json()["sessions"]} == {"chat"}
    assert calls == {"default": 2}


def test_admission_limit_is_per_function_and_event_loop(monkeypatch):
    from hermes_cli import web_read_coalescing as coalescing

    monkeypatch.setattr(coalescing, "_MAX_CONCURRENT_READS", 1)
    first_started = Event()
    release_first = Event()
    other_func_ran = Event()

    def slow_read(key):
        if key == "first":
            first_started.set()
            assert release_first.wait(5)
        return key

    def other_read(key):
        other_func_ran.set()
        return key

    slow = coalescing.coalesced_read(slow_read)
    other = coalescing.coalesced_read(other_read)

    async def exercise():
        first = asyncio.create_task(slow("first"))
        try:
            await async_wait_until(first_started.is_set, timeout=5, what="slow read to start")
            # A different decorated function on the same loop has its own admission slots.
            assert await asyncio.wait_for(other("other"), 5) == "other"
            assert other_func_ran.is_set()
            # The same decorated function on another event loop has its own admission slots.
            results = []

            def second_loop():
                results.append(asyncio.run(asyncio.wait_for(slow("loop-two"), 5)))

            thread = Thread(target=second_loop, daemon=True)
            thread.start()
            thread.join(5)
            assert results == ["loop-two"]
        finally:
            release_first.set()
        assert await asyncio.wait_for(first, 5) == "first"

    asyncio.run(exercise())
