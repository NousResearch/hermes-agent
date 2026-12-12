import asyncio
from dataclasses import fields as _fields
from types import SimpleNamespace

from hermes_cli import web_server
import hermes_cli.web_routers.sessions as _rt_sessions
from persistence.conversation.search import SearchHit
from persistence.conversation.sessions import SessionListEntry, SessionRecord


def _record(**fields):
    """A real ``SessionRecord`` with ``fields`` set and every other field unset."""
    return SessionRecord(**{**{f.name: None for f in _fields(SessionRecord)}, **fields})


def _entry(row):
    """A real ``SessionListEntry`` carrying one fixture row."""
    return SessionListEntry(
        session=_record(session_id=row["id"], source=row.get("source"), model=row.get("model"),
                        started_at=row.get("started_at"), title=row.get("title"), ended_at=row.get("ended_at"),
                        message_count=row.get("message_count"), tool_call_count=row.get("tool_call_count"),
                        input_tokens=row.get("input_tokens"), output_tokens=row.get("output_tokens"),
                        parent_session_id=row.get("parent_session_id"), archived=bool(row.get("archived")),
                        end_reason=row.get("end_reason")),
        preview=row.get("preview") or "", unread=False, last_active=row.get("last_active") or row.get("started_at"))


def _store_of(db):
    """The storage interface over one fake: the endpoint's verbs, each answered from the fake's rows."""
    sessions = SimpleNamespace(
        search_by_id=lambda text, **kw: tuple(_entry(r) for r in db.search_sessions_by_id(text, **kw)),
        get=lambda sid: _record(**{("session_id" if k == "id" else k): v for k, v in db.get_session(sid).items()}))
    if hasattr(db, "get_session_rich_row"):
        sessions.summary = lambda sid: _entry(db.get_session_rich_row(sid))
    return SimpleNamespace(
        sessions=sessions,
        lineage=SimpleNamespace(tip=db.get_compression_tip),
        search=SimpleNamespace(search_messages=lambda query, **kw: tuple(
            SearchHit(**row) for row in db.search_messages(query, **kw))),
        close=db.close)


class _FakeStore:
    """Fake backing the /api/sessions/search endpoint.

    The endpoint surfaces direct session-id matches first, then FTS message
    matches, deduping both by compression lineage root. This fake has no
    compression chains (get_session returns no parent), so each session is its
    own lineage root.
    """

    closed = False
    opened_read_only = None
    requested_fields = None

    def __init__(self, *args, **kwargs):
        type(self).opened_read_only = kwargs.get("read_only")

    @staticmethod
    def _source_allowed(row, source=None, sources=None, exclude_sources=None):
        row_source = row.get("source")
        if source and row_source != source:
            return False
        if sources and row_source not in sources:
            return False
        if exclude_sources and row_source in exclude_sources:
            return False
        return True

    def search_sessions_by_id(
        self,
        query,
        limit=20,
        include_archived=True,
        sources=None,
        exclude_sources=None,
    ):
        assert query == "20260603"
        assert include_archived is True
        rows = [
            {
                "id": "20260603_090200_exact",
                "preview": "ID match preview",
                "source": "cli",
                "model": "claude",
                "started_at": 100,
                "last_active": 150,
            }
        ]
        return [
            row
            for row in rows
            if self._source_allowed(
                row, sources=sources, exclude_sources=exclude_sources
            )
        ][:limit]

    def search_messages(
        self,
        query,
        source_filter=None,
        exclude_sources=None,
        limit=20,
        fields=None,
    ):
        assert query == "20260603*"
        type(self).requested_fields = fields
        rows = [
            {
                "session_id": "20260603_090200_exact",
                "snippet": "duplicate content hit should not replace ID hit",
                "role": "user",
                "source": "cli",
                "model": "claude",
                "session_started": 100,
            },
            {
                "session_id": "content_session",
                "snippet": "content hit",
                "role": "assistant",
                "source": "desktop",
                "model": "gpt",
                "session_started": 200,
            },
        ]
        return [
            row
            for row in rows
            if self._source_allowed(
                row, sources=source_filter, exclude_sources=exclude_sources
            )
        ][:limit]

    def get_session(self, session_id):
        # No compression chains in this fixture — every session is its own root.
        return {"id": session_id, "parent_session_id": None}

    def get_compression_tip(self, session_id):
        return session_id

    def close(self):
        self.closed = True


def test_desktop_session_search_merges_id_matches_before_content_matches(monkeypatch):
    from persistence_assembly import open_persistence, profile_scope

    # Search projection is mocked, but an owner must initialize the store.
    with open_persistence(profile_scope()) as store:
        store.ready()
    _FakeStore.opened_read_only = None
    _FakeStore.requested_fields = None
    monkeypatch.setattr(_rt_sessions, "_open_session_db_for_profile",
                        lambda profile, *, read_only: _store_of(_FakeStore(read_only=read_only)))

    response = asyncio.run(_rt_sessions.search_sessions(q="20260603", limit=2))

    assert _FakeStore.requested_fields is not None
    assert "context" not in _FakeStore.requested_fields
    # ID match surfaces first; the content hit on the SAME session is deduped
    # by lineage root (not double-listed); the unrelated content hit follows.
    assert response == {
        "results": [
            {
                "id": "20260603_090200_exact",
                "profile": "default",
                "is_default_profile": True,
                "session_id": "20260603_090200_exact",
                "lineage_root": "20260603_090200_exact",
                "snippet": "ID match preview",
                "role": None,
                "source": "cli",
                "model": "claude",
                "session_started": 100,
                # Row recency rides on id-match rows (sessions table)...
                "last_active": 150,
            },
            {
                "id": "content_session",
                "profile": "default",
                "is_default_profile": True,
                "session_id": "content_session",
                "lineage_root": "content_session",
                "snippet": "content hit",
                "role": "assistant",
                "source": "desktop",
                "model": "gpt",
                "session_started": 200,
                # ...while FTS hits have none and leave it null.
                "last_active": None,
            },
        ],
        # The stated cap (t_eb749f12): the search names its wall-clock budget and
        # whether it spent it.
        "budget_ms": 4000,
        "truncated": False,
    }
    assert _FakeStore.opened_read_only is True


def test_desktop_session_search_stamps_the_requested_profile(monkeypatch):
    monkeypatch.setattr(
        _rt_sessions, "_cron_profile_home", lambda profile: (profile, None)
    )
    monkeypatch.setattr(
        _rt_sessions,
        "_open_session_db_for_profile",
        lambda profile, *, read_only: _store_of(_FakeStore(read_only=read_only)),
    )
    monkeypatch.setattr(_rt_sessions, "_session_db_path_for_profile", lambda profile: None)

    response = asyncio.run(
        _rt_sessions.search_sessions(q="20260603", limit=2, profile="worker")
    )

    assert {
        (row["profile"], row["is_default_profile"])
        for row in response["results"]
    } == {("worker", False)}


def test_desktop_session_search_attaches_profile_to_rich_results(monkeypatch):
    class _RichFakeStore(_FakeStore):
        def get_session_rich_row(self, session_id):
            return {
                "id": session_id,
                "source": "cli",
                "model": "claude",
                "title": "Custom Title",
                "started_at": 100,
                "ended_at": None,
                "last_active": 100,
                "message_count": 2,
                "tool_call_count": 0,
                "input_tokens": 10,
                "output_tokens": 20,
                "preview": "Test preview",
                "parent_session_id": None,
                "archived": False,
            }

    # Browsing never initializes a store: serve the fake as the profile's existing store,
    # as the requested-profile test above does.
    monkeypatch.setattr(_rt_sessions, "_cron_profile_home", lambda profile: (profile, None))
    monkeypatch.setattr(
        _rt_sessions,
        "_open_session_db_for_profile",
        lambda profile, *, read_only: _store_of(_RichFakeStore(read_only=read_only)),
    )
    monkeypatch.setattr(_rt_sessions, "_session_db_path_for_profile", lambda profile: None)
    response = asyncio.run(_rt_sessions.search_sessions(q="20260603", limit=1, profile="personal"))
    assert response["results"][0]["profile"] == "personal"
    assert response["results"][0]["title"] == "Custom Title"


class _DeepLineageStore(_FakeStore):
    """A compression lineage deeper than the chain walk's defensive bound.

    Sessions s000..s178 form one in-place-compression lineage (each session's
    parent ended with end_reason='compression'). The forward chain walk is
    bounded; the bug remapped the SEARCH hit via tip(root), which truncates to
    a stale mid id, while the CLI resumes from the matched id and reaches the
    live tip (#125041).
    """

    DEPTH = 1101
    TIP = "s1100"
    MID = "s100"

    def search_sessions_by_id(self, query, limit=20, include_archived=True,
                              sources=None, exclude_sources=None):
        return []  # pragma: no cover - content-hit path only in this test

    def search_messages(self, query, source_filter=None, exclude_sources=None,
                        limit=20, fields=None):
        return [{
            "session_id": self.MID,
            "snippet": "content hit inside a deep lineage",
            "role": "assistant",
            "source": "desktop",
            "model": "gpt",
            "session_started": 200,
        }][:limit]

    def get_session(self, session_id):
        parent = None
        if session_id != "s000":
            parent = f"s{int(session_id[1:]) - 1:03d}"
        n = int(session_id[1:])
        return {"id": session_id, "parent_session_id": parent,
                "end_reason": "compression",
                "ended_at": n + 1, "started_at": n}

    def get_compression_tip(self, session_id):
        # Faithful simulation of the REAL bounded forward walk behind
        # ``lineage.tip``: at most _CHAIN_CAP hops from the
        # START id, so a lineage deeper than the cap truncates when the walk
        # starts far from the tip. Resolving from the MATCHED id keeps the
        # remaining distance under the cap; the raised bound lets even a
        # root-started walk terminate at the live tip (#125041).
        from persistence.sqlite.conversation._store.compression import _CHAIN_CAP

        idx = int(session_id[1:])
        return f"s{min(idx + _CHAIN_CAP, self.DEPTH - 1):03d}"


def test_deep_lineage_search_resolves_tip_from_matched_id(monkeypatch):
    from persistence_assembly import open_persistence, profile_scope

    # Search projection is mocked, but an owner must initialize the store.
    with open_persistence(profile_scope()) as store:
        store.ready()
    monkeypatch.setattr(_rt_sessions, "_open_session_db_for_profile",
                        lambda profile, *, read_only: _store_of(_DeepLineageStore()))

    response = asyncio.run(_rt_sessions.search_sessions(q="content", limit=2))

    [row] = response["results"]
    # The resume id MUST be the live tip — not a stale mid the bounded
    # root-started walk truncated to.
    assert row["session_id"] == _DeepLineageStore.TIP
    # Dedupe/lineage bookkeeping stays keyed by the root.
    assert row["lineage_root"] == "s000"


class _BatchedLineageStore:
    """A /api/sessions/search fake over one compression lineage P -> C whose PER-ID verbs
    explode: proves the endpoint takes the batched verbs (t_eb749f12) — one row read per
    chain hop for ALL hits and one tips call, not one acquisition per hop per hit."""

    closed = False

    def __init__(self):
        self.get_many_calls: list = []
        self.tips_calls: list = []
        self.sessions = SimpleNamespace(
            search_by_id=self._search_by_id, get_many=self._get_many, get=self._get,
            summary=self._summary, list_sessions=self._list_sessions)
        self.lineage = SimpleNamespace(tips=self._tips, tip=self._tip)
        self.search = SimpleNamespace(search_messages=self._search_messages)

    @staticmethod
    def _row(sid):
        # P ends by compression at 200; C continues from 200: a real compression edge.
        return {
            "id": sid, "source": "cli", "model": "claude",
            "started_at": 100 if sid == "P" else 200,
            "title": f"title {sid}", "ended_at": 200 if sid == "P" else None,
            "message_count": 1, "tool_call_count": 0, "input_tokens": 1,
            "output_tokens": 1, "parent_session_id": None if sid == "P" else "P",
            "archived": False, "end_reason": "compression" if sid == "P" else None,
        }

    def _search_by_id(self, text, **kw):
        return ()

    def _search_messages(self, query, **kw):
        # Both segments of the lineage hit, child first; dedup must collapse them to one
        # row keyed by the root and re-stamped to the tip.
        return tuple(SearchHit(session_id=sid, snippet=f"hit in {sid}", role="user",
                               source="cli", model="claude", session_started=100)
                     for sid in ("C", "P"))

    def _get_many(self, session_ids):
        ids = [str(sid) for sid in session_ids]
        self.get_many_calls.append(ids)
        return {sid: _record(**{("session_id" if k == "id" else k): v
                                for k, v in self._row(sid).items()})
                for sid in ids}

    def _get(self, session_id):
        raise AssertionError("per-id get must not run when the batch verb exists")

    def _tips(self, session_ids):
        ids = [str(sid) for sid in session_ids]
        self.tips_calls.append(ids)
        return {sid: "C" for sid in ids}

    def _tip(self, session_id):
        raise AssertionError("per-id tip must not run when the batch verb exists")

    def _summary(self, session_id):
        return _entry(self._row(str(session_id)))

    def _list_sessions(self, query, window):
        return ()

    def close(self):
        self.closed = True


def test_search_batches_lineage_reads_when_the_store_offers_the_verbs(monkeypatch):
    fake = _BatchedLineageStore()
    monkeypatch.setattr(_rt_sessions, "_open_session_db_for_profile",
                        lambda profile, *, read_only: fake)

    response = asyncio.run(_rt_sessions.search_sessions(q="chain", limit=20))

    [row] = response["results"]
    assert row["session_id"] == "C"          # tip resolved from the matched id
    assert row["lineage_root"] == "P"        # dedup keyed by the compression root
    assert response["budget_ms"] == 4000 and response["truncated"] is False
    # One row wave fetched both hits' rows (C's parent P rode along); the tips call ran
    # once, for the accepted hit only.
    assert fake.get_many_calls == [["C", "P"]]
    assert fake.tips_calls == [["C"]]
    assert fake.closed is True


def test_search_states_its_budget_and_truncates_when_it_spends_it(monkeypatch):
    # A budget already spent at entry: the content lane never starts, collected
    # candidates never dedup (that work needs reads), and the response states its cap.
    monkeypatch.setattr(_rt_sessions, "_SEARCH_BUDGET_S", 0.0)

    class _NoLanesAfterBudget(_BatchedLineageStore):
        def _search_messages(self, query, **kw):
            raise AssertionError("the content lane must not start once the budget is spent")

    fake = _NoLanesAfterBudget()
    monkeypatch.setattr(_rt_sessions, "_open_session_db_for_profile",
                        lambda profile, *, read_only: fake)

    response = asyncio.run(_rt_sessions.search_sessions(q="chain", limit=20))

    assert response == {"results": [], "budget_ms": 0, "truncated": True}


def test_search_caps_results_at_limit_across_lanes(monkeypatch):
    # The batched accept pass must not let a later lane push the response past
    # ``limit`` (the pre-batch path capped at every add_lineage_result).
    base = _BatchedLineageStore._row
    rows = {
        "P": base("P"), "C": base("C"),
        "X": {"id": "X", "source": "cli", "model": "claude", "started_at": 300,
              "title": "standalone", "ended_at": None, "message_count": 1,
              "tool_call_count": 0, "input_tokens": 1, "output_tokens": 1,
              "parent_session_id": None, "archived": False, "end_reason": None},
    }

    def row_record(sid):
        return _record(**{("session_id" if k == "id" else k): v for k, v in rows[sid].items()})

    fake = _BatchedLineageStore()
    fake.sessions.search_by_id = lambda text, **kw: (_entry(rows["P"]),)  # id lane fills limit=1
    fake.search.search_messages = lambda query, **kw: tuple(
        SearchHit(session_id=sid, snippet=f"hit {sid}", role="user", source="cli",
                  model="claude", session_started=100) for sid in ("C", "X"))
    fake.sessions.get_many = lambda ids: {str(i): row_record(str(i)) for i in ids}
    fake.lineage.tips = lambda ids: {str(i): ("C" if str(i) in ("P", "C") else "X") for i in ids}
    fake.sessions.summary = lambda sid: _entry(rows[str(sid)]) if str(sid) in rows else None
    monkeypatch.setattr(_rt_sessions, "_open_session_db_for_profile",
                        lambda profile, *, read_only: fake)

    response = asyncio.run(_rt_sessions.search_sessions(q="p", limit=1))

    assert [r["session_id"] for r in response["results"]] == ["C"]
    assert response["truncated"] is False
