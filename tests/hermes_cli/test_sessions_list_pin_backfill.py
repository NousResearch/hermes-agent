"""GET /api/sessions must not back-fill pinned rows onto offset pages.

The pinned back-fill appends pins that the LIMIT/OFFSET window missed, which is
what keeps pinned chats reachable on the first page. Repeated on every page it
makes pagination overlap: each later page carries the same pinned rows again.
The route therefore asks for the back-fill only on the first page (offset == 0);
later pages are the plain offset slice. The archived-only recovery window is
the one exception: the Desktop trim keeps the first ``limit`` rows plus pins,
so dropping the back-fill there would discard an archived row that the pins
pushed past the first page (see test_profiles_session_archived_pages.py).
"""

import pytest


class TestSessionsListPinBackfill:
    @pytest.fixture(autouse=True)
    def _setup_test_client(self, monkeypatch, _isolate_hermes_home):
        try:
            from starlette.testclient import TestClient
        except ImportError:
            pytest.skip("fastapi/starlette not installed")

        from hermes_constants import get_hermes_home
        from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

        self.home = get_hermes_home()
        self.client = TestClient(app)
        self.client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN

    def _seed(self, ids, pinned=()):
        from persistence_assembly import open_persistence, profile_scope
        from tests.fixtures.storage_holder import raw_holder
        from tests.fixtures.storage_seed import seed_messages, seed_session

        with open_persistence(profile_scope(home=self.home)) as store:
            base = 1_800_000_000.0
            for index, sid in enumerate(ids):
                seed_session(store, sid, "cli", pinned=sid in pinned)
                seed_messages(store, sid, {"role": "user", "content": "hi"})
                raw_holder(store)._execute_write(lambda conn, s=sid, i=index: conn.execute(
                    "UPDATE sessions SET started_at = ? WHERE id = ?", (base - i, s)))

    def _ids(self, response):
        assert response.status_code == 200
        return [s["id"] for s in response.json()["sessions"]]

    def test_offset_pages_do_not_repeat_backfilled_pins(self):
        # s0 is newest; s5 is the oldest and is pinned.
        self._seed([f"s{i}" for i in range(6)], pinned={"s5"})

        first = self.client.get("/api/sessions?limit=2&offset=0&order=created")
        assert self._ids(first) == ["s0", "s1", "s5"]

        second = self.client.get("/api/sessions?limit=2&offset=2&order=created")
        assert self._ids(second) == ["s2", "s3"]

        # The pin still appears in its own window, once.
        third = self.client.get("/api/sessions?limit=2&offset=4&order=created")
        assert self._ids(third) == ["s4", "s5"]
