"""ETag / If-None-Match on the profiles session-aggregate routes (#165247).

The desktop SIDEBAR's hot reads are the batched profiles routes —
``GET /api/profiles/sessions`` (the aggregate the registry splice fans into) and
``GET /api/profiles/sessions/sidebar``. They carried no ETag, so those reads
could never 304 and the desktop re-transferred the whole aggregate on every
refresh. This stamps the EXACT same treatment ``GET /api/sessions`` gets: a strong content ETag over the exact response bytes,
``Cache-Control: no-cache``, and a matching ``If-None-Match`` (single, list or
``*``, weakness-insensitive) answered with 304 and a zero-byte body.

The sidebar's singleflight cache is the interesting half: its key is the query
parameters only, so a cached read must still honor the validator — the
conditional response is stamped on the (possibly cached) payload, per request.
"""

import pytest


class _ProfilesEtagBase:
    @property
    def _route(self):
        raise NotImplementedError

    @property
    def _query(self):
        # The desktop's own read shape: the all-profiles aggregate / default sidebar.
        return "" if self._route.endswith("/sidebar") else "?profile=all"

    @pytest.fixture(autouse=True)
    def _setup_test_client(self, monkeypatch, _isolate_hermes_home):
        try:
            from starlette.testclient import TestClient
        except ImportError:
            pytest.skip("fastapi/starlette not installed")

        import hermes_state
        from hermes_constants import get_hermes_home
        from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

        self.home = get_hermes_home()
        monkeypatch.setattr(hermes_state, "DEFAULT_DB_PATH", self.home / "state.db")

        self.client = TestClient(app)
        self.client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN

    def _url(self, extra: str = ""):
        base = f"{self._route}{self._query}"
        join = "&" if "?" in base else "?"
        return f"{base}{join}{extra}" if extra else base

    def _seed(self, *ids):
        from hermes_state import SessionDB

        db = SessionDB(db_path=self.home / "state.db")
        try:
            for sid in ids:
                db.create_session(sid, source="cli")
                # min_messages=1 is the sidebar's slice floor: a bare session is invisible to it.
                db.append_message(session_id=sid, role="user", content="hi")
        finally:
            db.close()

    def _get(self, headers=None, extra: str = ""):
        return self.client.get(self._url(extra), headers=headers or {})

    def test_list_carries_a_content_etag_and_no_cache(self):
        self._seed("p-etag-1")

        response = self._get()

        assert response.status_code == 200
        etag = response.headers.get("etag")
        assert etag and etag.startswith('"') and etag.endswith('"')
        assert response.headers.get("cache-control") == "no-cache"
        # Stable across identical reads (the hash covers the body, not time):
        assert self._get().headers["etag"] == etag

    def test_matching_if_none_match_answers_304_with_no_body(self):
        self._seed("p-etag-2")

        first = self._get()
        etag = first.headers["etag"]

        again = self._get(headers={"If-None-Match": etag})

        assert again.status_code == 304
        assert again.content == b""
        # RFC 9110: a 304 must carry the current validators of the representation.
        assert again.headers["etag"] == etag
        assert again.headers["cache-control"] == "no-cache"

    def test_stale_etag_after_a_new_session_answers_200_with_the_new_body(self):
        self._seed("p-etag-3a")
        old = self._get().headers["etag"]

        self._seed("p-etag-3b")
        changed = self._get()

        assert changed.status_code == 200
        assert changed.headers["etag"] != old
        assert {s["id"] for s in changed.json()["sessions"]} >= {"p-etag-3a", "p-etag-3b"}

        # A conditional GET with the OLD validator never gets the old body back.
        fresh = self._get(headers={"If-None-Match": old})
        assert fresh.status_code == 200

    def test_wildcard_and_list_headers_hit_and_miss_correctly(self):
        self._seed("p-etag-5")
        etag = self._get().headers["etag"]

        star = self._get(headers={"If-None-Match": "*"})
        assert star.status_code == 304

        listed = self._get(headers={"If-None-Match": f'"other", {etag}'})
        assert listed.status_code == 304

        miss = self._get(headers={"If-None-Match": '"other"'})
        assert miss.status_code == 200


class TestProfilesSessionsEtag(_ProfilesEtagBase):
    @property
    def _route(self):
        return "/api/profiles/sessions"

    def _set_started_at(self, session_id: str, started_at: float):
        from persistence_assembly import open_persistence, profile_scope
        from tests.fixtures.storage_holder import raw_holder

        with open_persistence(profile_scope(home=self.home)) as store:
            raw_holder(store)._execute_write(lambda conn: conn.execute(
                "UPDATE sessions SET started_at = ? WHERE id = ?",
                (started_at, session_id)))

    def test_etag_covers_totals_not_just_the_page_window(self):
        # Seed an older session outside the 1-row `order=created` page so the
        # returned page stays identical and only the total counts change. If
        # the ETag omitted totals, the second read would answer 304 and the
        # client would keep a stale total forever.
        self._seed("p-window-a")
        first = self._get(extra="limit=1&offset=0&order=created")
        etag = first.headers["etag"]
        first_body = first.json()
        assert first_body["total"] == 1
        assert [s["id"] for s in first_body["sessions"]] == ["p-window-a"]

        self._seed("p-window-older")
        self._set_started_at("p-window-older", first_body["sessions"][0]["started_at"] - 60)
        changed = self._get(headers={"If-None-Match": etag}, extra="limit=1&offset=0&order=created")

        assert changed.status_code == 200
        changed_body = changed.json()
        assert changed_body["sessions"] == first_body["sessions"]
        assert changed_body["total"] == 2
        assert changed_body["profile_totals"]["default"] == 2

    def test_error_paths_stay_error_paths_under_a_conditional_get(self):
        # A 400 (bad param) must not be turned into a 304 by a validator, and
        # must not carry cacheable validators of its own.
        response = self.client.get(
            self._route + "?profile=all&order=nonsense", headers={"If-None-Match": "*"})

        assert response.status_code == 400
        assert "etag" not in response.headers


class TestProfilesSessionsSidebarEtag(_ProfilesEtagBase):
    @property
    def _route(self):
        return "/api/profiles/sessions/sidebar"

    @pytest.fixture(autouse=True)
    def _isolate_sidebar_caches(self, monkeypatch):
        # Pin the cache TTL and drop the per-profile scan cache so no earlier test (in this
        # file or a neighbor sharing the process) can decide what this test's scans see.
        from hermes_cli.web_routers import profiles

        monkeypatch.setattr(profiles, "_SIDEBAR_CACHE_TTL_SECONDS", 5.0)
        profiles._sidebar_profile_cache_clear()
        yield
        profiles._sidebar_profile_cache_clear()

    def _no_cache(self, monkeypatch):
        # The 5s singleflight TTL would serve the pre-change payload; zero it so
        # the payload-change contract is measured against fresh scans.
        from hermes_cli.web_routers import profiles

        monkeypatch.setattr(profiles, "_SIDEBAR_CACHE_TTL_SECONDS", 0)

    def test_stale_etag_after_a_new_session_answers_200_with_the_new_body(self, monkeypatch):
        self._no_cache(monkeypatch)
        self._seed("p-etag-3a")
        old = self._get().headers["etag"]

        self._seed("p-etag-3b")
        changed = self._get()

        assert changed.status_code == 200
        assert changed.headers["etag"] != old
        assert {s["id"] for s in changed.json()["recents"]["sessions"]} >= {"p-etag-3a", "p-etag-3b"}

        # A conditional GET with the OLD validator never gets the old body back.
        fresh = self._get(headers={"If-None-Match": old})
        assert fresh.status_code == 200

    def test_etag_covers_usage_not_just_the_page_window(self, monkeypatch):
        # Same 1-row recents page under both stores; only ``profiles_usage``
        # differs — it is aggregated in SQL across the WHOLE store, so a window
        # alone never shows it. If the ETag hashed the rows alone, the second
        # read would answer 304 and the client would keep a stale usage total.
        self._no_cache(monkeypatch)
        self._seed("p-uwin-a")
        first = self._get(extra="recents_limit=1")
        etag = first.headers["etag"]
        assert first.json()["recents"]["profiles_usage"]["default"]["tokens"] == 0

        from persistence_assembly import open_persistence, profile_scope
        from tests.fixtures.storage_holder import raw_holder

        with open_persistence(profile_scope(home=self.home)) as store:
            raw_holder(store)._execute_write(lambda conn: conn.execute(
                "UPDATE sessions SET input_tokens = 42 WHERE id = ?", ("p-uwin-a",)))

        changed = self._get(headers={"If-None-Match": etag}, extra="recents_limit=1")

        assert changed.status_code == 200
        assert changed.json()["recents"]["profiles_usage"]["default"]["tokens"] == 42

    def test_changed_payload_rotates_the_etag(self, monkeypatch):
        # TTL to zero: the singleflight wrapper goes pass-through, so this is the
        # plain payload-change contract (same as the aggregate route).
        self._no_cache(monkeypatch)

        self._seed("p-side-1")
        old = self._get().headers["etag"]

        self._seed("p-side-2")
        changed = self._get()

        assert changed.status_code == 200
        assert changed.headers["etag"] != old
        assert {s["id"] for s in changed.json()["recents"]["sessions"]} >= {"p-side-1", "p-side-2"}

    def test_conditional_hit_is_served_from_the_singleflight_cache(self, monkeypatch):
        # Within the 5s TTL the sidebar body is served from the cache: the scan
        # must run ONCE, yet every read — validator or not — must still get the
        # conditional treatment. A 304 off the cached payload is the whole point
        # (no re-scan, zero bytes); a cache that ignores the validator serves a
        # full 200 body where the contract says 304.
        from hermes_cli.web_routers import profiles

        self._seed("p-cache-1")
        calls = []
        original = profiles._read_profile_db

        def counting(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(profiles, "_read_profile_db", counting)
        first = self._get()
        assert first.status_code == 200
        etag = first.headers["etag"]

        cached = self._get()
        assert cached.status_code == 200
        assert cached.headers["etag"] == etag

        again = self._get(headers={"If-None-Match": etag})
        assert again.status_code == 304
        assert again.content == b""

        assert len(calls) == 1, "the TTL window must be served from the singleflight cache"


class TestProfilesProjectsTreeEtag(_ProfilesEtagBase):
    @property
    def _route(self):
        return "/api/profiles/projects/tree"

    @property
    def _query(self):
        return ""

    @pytest.fixture(autouse=True)
    def _isolate_sidebar_caches(self, monkeypatch):
        from hermes_cli.web_routers import profiles

        monkeypatch.setattr(profiles, "_SIDEBAR_CACHE_TTL_SECONDS", 5.0)
        profiles._sidebar_profile_cache_clear()
        yield
        profiles._sidebar_profile_cache_clear()

    def test_stale_etag_after_a_new_session_answers_200_with_the_new_body(self, monkeypatch):
        from hermes_cli.web_routers import profiles

        monkeypatch.setattr(profiles, "_SIDEBAR_CACHE_TTL_SECONDS", 0)
        self._seed("p-tree-1")
        old = self._get().headers["etag"]

        self._seed("p-tree-2")
        changed = self._get(headers={"If-None-Match": old})

        assert changed.status_code == 200
        assert changed.headers["etag"] != old

    def test_in_process_call_still_returns_plain_dict(self):
        from hermes_cli.web_routers.profiles import get_profiles_projects_tree

        result = get_profiles_projects_tree()
        assert isinstance(result, dict)
        assert "projects" in result


class TestSessionDetailAndMessagesEtag:
    @pytest.fixture(autouse=True)
    def _setup_test_client(self, monkeypatch, _isolate_hermes_home):
        try:
            from starlette.testclient import TestClient
        except ImportError:
            pytest.skip("fastapi/starlette not installed")

        import hermes_state
        from hermes_constants import get_hermes_home
        from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

        self.home = get_hermes_home()
        monkeypatch.setattr(hermes_state, "DEFAULT_DB_PATH", self.home / "state.db")
        self.client = TestClient(app)
        self.client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN

    def _seed_session(self, sid: str, *contents: str):
        from hermes_state import SessionDB

        db = SessionDB(db_path=self.home / "state.db")
        try:
            if not db.get_session(sid):
                db.create_session(sid, source="cli")
            for content in contents:
                db.append_message(session_id=sid, role="user", content=content)
        finally:
            db.close()

    def test_session_detail_etag_and_304_rotates_on_change(self):
        self._seed_session("s-detail-1", "hello")

        first = self.client.get("/api/sessions/s-detail-1")
        assert first.status_code == 200
        etag = first.headers["etag"]
        assert first.headers["cache-control"] == "no-cache"

        again = self.client.get("/api/sessions/s-detail-1", headers={"If-None-Match": etag})
        assert again.status_code == 304
        assert again.content == b""
        assert again.headers["etag"] == etag

        self._seed_session("s-detail-1", "second message")
        updated = self.client.get("/api/sessions/s-detail-1", headers={"If-None-Match": etag})
        assert updated.status_code == 200
        assert updated.headers["etag"] != etag
        assert updated.json()["message_count"] == 2

    def test_session_messages_etag_and_304_rotates_on_new_message(self):
        self._seed_session("s-msg-1", "first")

        first = self.client.get("/api/sessions/s-msg-1/messages")
        assert first.status_code == 200
        etag = first.headers["etag"]
        assert first.headers["cache-control"] == "no-cache"
        assert len(first.json()["messages"]) == 1

        again = self.client.get("/api/sessions/s-msg-1/messages", headers={"If-None-Match": etag})
        assert again.status_code == 304
        assert again.content == b""
        assert again.headers["etag"] == etag

        self._seed_session("s-msg-1", "second")
        updated = self.client.get("/api/sessions/s-msg-1/messages", headers={"If-None-Match": etag})
        assert updated.status_code == 200
        assert updated.headers["etag"] != etag
        assert len(updated.json()["messages"]) == 2


class TestHttpGzipCompression:
    @pytest.fixture(autouse=True)
    def _setup_test_client(self, monkeypatch, _isolate_hermes_home):
        try:
            from starlette.testclient import TestClient
        except ImportError:
            pytest.skip("fastapi/starlette not installed")

        import hermes_state
        from hermes_constants import get_hermes_home
        from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

        self.home = get_hermes_home()
        monkeypatch.setattr(hermes_state, "DEFAULT_DB_PATH", self.home / "state.db")
        self.client = TestClient(app)
        self.client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN

    def test_compresses_large_json_responses_and_honors_304_with_gzip(self):
        from hermes_state import SessionDB

        db = SessionDB(db_path=self.home / "state.db")
        try:
            db.create_session("s-gzip-1", source="cli")
            for i in range(20):
                db.append_message(
                    session_id="s-gzip-1",
                    role="assistant",
                    content=f"message {i}: " + ("repetitive transcript text " * 12),
                )
        finally:
            db.close()

        import gzip

        raw_resp = self.client.get("/api/sessions/s-gzip-1/messages", headers={"Accept-Encoding": "identity"})
        with self.client.stream(
            "GET", "/api/sessions/s-gzip-1/messages", headers={"Accept-Encoding": "gzip"}
        ) as gzip_stream:
            wire_bytes = b"".join(gzip_stream.iter_raw())
            gzip_headers = dict(gzip_stream.headers)
            gzip_status = gzip_stream.status_code

        assert raw_resp.status_code == 200
        assert raw_resp.headers.get("content-encoding") is None
        assert len(raw_resp.content) > 2048

        assert gzip_status == 200
        assert gzip_headers.get("content-encoding") == "gzip"
        assert "accept-encoding" in gzip_headers.get("vary", "").lower()
        assert gzip.decompress(wire_bytes) == raw_resp.content
        assert gzip_headers["etag"] != raw_resp.headers["etag"]
        assert len(wire_bytes) < len(raw_resp.content) // 2

        # Cross-encoding If-None-Match must not match a strong tag of the other encoding.
        cross = self.client.get(
            "/api/sessions/s-gzip-1/messages",
            headers={"Accept-Encoding": "identity", "If-None-Match": gzip_headers["etag"]},
        )
        assert cross.status_code == 200
        assert cross.headers.get("content-encoding") is None

        # Explicit gzip refusal (q=0) must return identity bytes, while uppercase GZIP compresses.
        refused = self.client.get(
            "/api/sessions/s-gzip-1/messages",
            headers={"Accept-Encoding": "identity, gzip;q=0"},
        )
        assert refused.status_code == 200
        assert refused.headers.get("content-encoding") is None
        assert refused.content == raw_resp.content
        assert "accept-encoding" in refused.headers.get("vary", "").lower()

        upper = self.client.get(
            "/api/sessions/s-gzip-1/messages",
            headers={"Accept-Encoding": "GZIP"},
        )
        assert upper.status_code == 200
        assert upper.headers.get("content-encoding") == "gzip"

        # Conditional GET with Accept-Encoding: gzip still returns 304 with empty body + Vary.
        not_mod = self.client.get(
            "/api/sessions/s-gzip-1/messages",
            headers={"Accept-Encoding": "gzip", "If-None-Match": gzip_headers["etag"]},
        )
        assert not_mod.status_code == 304
        assert "accept-encoding" in not_mod.headers.get("vary", "").lower()
        assert not_mod.content == b""

    def test_skips_gzip_for_small_responses_downloads_ranges_and_sse_streams(self):
        from fastapi import FastAPI, Response
        from fastapi.responses import StreamingResponse
        from starlette.testclient import TestClient
        from hermes_cli.web_server import _NegotiatedGZipMiddleware

        tiny = self.client.get("/api/profiles/sessions?profile=all", headers={"Accept-Encoding": "gzip"})
        assert tiny.status_code == 200
        assert len(tiny.content) < 1024
        assert tiny.headers.get("content-encoding") is None

        # SSE streams, attachment downloads, and Range-capable responses must never be gzipped.
        probe_app = FastAPI()
        probe_app.add_middleware(_NegotiatedGZipMiddleware, minimum_size=1024, compresslevel=5)

        @probe_app.get("/events")
        def events():
            return StreamingResponse(iter([f"data: {'x' * 2048}\n\n"]), media_type="text/event-stream")

        @probe_app.get("/download")
        def download():
            return Response(
                content=("a" * 4096).encode("utf-8"),
                media_type="text/plain",
                headers={"Content-Disposition": 'attachment; filename="chat.md"'},
            )

        @probe_app.get("/media")
        def media():
            return Response(
                content=("b" * 4096).encode("utf-8"),
                media_type="application/octet-stream",
                headers={"Accept-Ranges": "bytes"},
            )

        tc = TestClient(probe_app)
        sse_resp = tc.get("/events", headers={"Accept-Encoding": "gzip"})
        assert sse_resp.status_code == 200
        assert sse_resp.headers.get("content-encoding") is None
        assert "data: " in sse_resp.text

        dl_resp = tc.get("/download", headers={"Accept-Encoding": "gzip"})
        assert dl_resp.status_code == 200
        assert dl_resp.headers.get("content-encoding") is None
        assert dl_resp.headers.get("content-length") == "4096"

        media_resp = tc.get("/media", headers={"Accept-Encoding": "gzip"})
        assert media_resp.status_code == 200
        assert media_resp.headers.get("content-encoding") is None
        assert media_resp.headers.get("content-length") == "4096"
