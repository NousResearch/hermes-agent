"""Contract cases for keyset pages of the session listing and the changes since a mark."""

from __future__ import annotations

import random
import time

import pytest

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import (
    NewSession, ReplaceSessionConfig, SessionChangeMark, SessionLineageKind, SessionListKey, SessionOrder, SessionQuery, SessionWindow,
)
from tests.contracts._scopes import MEDIA_ROOT
from tests.contracts.workers._support import SESSION, ident, worker
from tests.fixtures.storage_seed import seed_admission, seed_session

RECENT = SessionQuery(order=SessionOrder.LAST_ACTIVE, include_pinned=True)
T = time.time() + 1000


def _chat(store, sid, at, source="cli", **kw):
    seed_session(store, sid, source, **kw)
    store.messages.append(sid, NewMessage(role="user", content=f"hi {sid}", timestamp=T + at))
    return sid


def _say(store, sid, at):
    store.messages.append(sid, NewMessage(role="user", content="more", timestamp=T + at))


def _compress(store, parent, child, at):
    store.lineage.publish_compression_child(
        parent, NewSession(session_id=SessionId(child), source="cli", parent_session_id=parent),
        [NewMessage(role="user", content="summary", timestamp=T + at)], require_compression_lease=False)


def _ids(entries):
    return [str(e.session.session_id) for e in entries]


def _walk(store, query, limit):
    page = store.sessions.list_sessions_page(query, limit=limit, count=True)
    first, seen = page, _ids(page.entries)
    while page.has_more:
        page = store.sessions.list_sessions_page(query, limit=limit, after=page.keys[-1])
        assert page.pinned == () and page.total is None
        seen += _ids(page.entries)
    return first, seen


def _whole(store, query):
    return _ids(store.sessions.list_sessions(query, SessionWindow(limit=None)))


@pytest.mark.parametrize("query", [
    RECENT,
    SessionQuery(order=SessionOrder.STARTED_AT),
    SessionQuery(order=SessionOrder.LAST_ACTIVE, sources=("cli",)),
    SessionQuery(order=SessionOrder.LAST_ACTIVE, exclude_sources=("cron",), min_message_count=1),
    SessionQuery(order=SessionOrder.LAST_ACTIVE, archived_only=True, include_pinned=True),
    SessionQuery(order=SessionOrder.LAST_ACTIVE, include_archived=True, cwd_prefix="/w"),
    SessionQuery(order=SessionOrder.LAST_ACTIVE, include_subagents=True, exclude_oneshot_runs=True),
])
def test_pages_walk_the_listing_once(backend, scope_a, query):
    store = backend.open(scope_a)
    for n in range(14):
        _chat(store, f"c{n:02}", n // 3, "cron" if n % 4 == 0 else "cli", cwd="/w/a" if n % 2 else "/x",
              archived=n % 5 == 0 or None, pinned=n in (1, 2) or None)
    seed_session(store, "empty", "cli")
    _chat(store, "local-run", 3, "oneshot")
    seed_admission(store, "local-run", "r1", "terminal", "completed")
    _chat(store, "sub", 9, "subagent", parent_session_id="c03", lineage_kind=SessionLineageKind.DELEGATE)
    _compress(store, "c06", "c06b", 20)
    first, seen = _walk(store, query, 3)
    whole = _whole(store, query)
    # CONTRACT: pages concatenate to the whole listing; each chat once, pins only on the first page.
    assert len(seen) == len(set(seen))
    assert set(seen) | set(_ids(first.pinned)) == set(whole)
    if query.order is SessionOrder.LAST_ACTIVE:
        pinned = {str(e.session.session_id) for e in store.sessions.list_sessions(query, SessionWindow(limit=None))
                  if e.session.pinned} if query.include_pinned else set()
        head = _ids(first.entries)
        assert head == whole[:len(head)]
        assert seen[len(head):] == [s for s in whole[len(head):] if s not in pinned]


def test_equal_times_page_without_loss(backend, scope_a):
    store = backend.open(scope_a)
    store.maintenance.import_sessions([
        {"id": f"t{n}", "source": "cli", "started_at": 1_780_000_000.0,
         "messages": [{"role": "user", "content": "x", "timestamp": 1_780_000_100.0}]} for n in range(7)])
    for order in SessionOrder:
        _, seen = _walk(store, SessionQuery(order=order), 2)
        assert seen == [f"t{n}" for n in reversed(range(7))]
    page = store.sessions.list_sessions_page(RECENT, limit=7, count=True)
    assert (page.has_more, page.total) == (False, 7)
    assert store.sessions.list_sessions_page(RECENT, limit=6).has_more
    assert store.sessions.list_sessions_page(RECENT, limit=2, after=SessionListKey(0.0, 0.0, "")).entries == ()


def test_paged_query_refusals(backend, scope_a):
    sessions = backend.open(scope_a).sessions
    with pytest.raises(ValueError):
        sessions.list_sessions_page(RECENT, limit=0)
    with pytest.raises(ValueError):
        sessions.list_sessions_page(SessionQuery(include_children=True), limit=5)
    with pytest.raises(ValueError):
        sessions.session_list_changes(RECENT, sessions.session_change_mark(), limit=0)


def _apply(held, changes):
    for sid in changes.removed:
        held.pop(str(sid), None)
    for entry in changes.entries:
        for sid in entry.lineage_ids:
            held.pop(str(sid), None)
        held[str(entry.session.session_id)] = entry


def _catch_up(store, query, held, mark, limit=3):
    while True:
        changes = store.sessions.session_list_changes(query, mark, limit=limit)
        assert changes is not None
        _apply(held, changes)
        mark = changes.mark
        if not changes.has_more:
            return mark


def _truth(store, query):
    return {str(e.session.session_id): e for e in store.sessions.list_sessions(query, SessionWindow(limit=None))}


def _shape(held):
    return {sid: (e.session.title, e.session.archived, e.session.pinned, e.session.message_count, e.unread)
            for sid, e in held.items()}


@pytest.mark.parametrize("query", [RECENT, SessionQuery(order=SessionOrder.LAST_ACTIVE, archived_only=True,
                                                        include_pinned=True, min_message_count=1)])
def test_changes_report_every_kind(backend, scope_a, query):
    store = backend.open(scope_a)
    for n in range(8):
        _chat(store, f"c{n}", n, archived=(n >= 5) or None)
    _compress(store, "c4", "c4b", 10)
    held, mark = _truth(store, query), store.sessions.session_change_mark()
    idle = store.sessions.session_list_changes(query, mark, limit=5)
    assert (idle.entries, idle.removed, idle.mark, idle.has_more) == ((), (), mark, False)
    s = store.sessions
    for step in (
        lambda: _chat(store, "new", 20),
        lambda: s.set_title("c0", "renamed"),
        lambda: s.set_archived("c1", True),
        lambda: s.set_archived("c5", False),
        lambda: s.set_pinned("c6", True),
        lambda: s.set_pinned("c2", True),
        lambda: s.set_read("c3", False),
        lambda: s.set_hidden("c0", True),
        lambda: _compress(store, "c3", "c3b", 30),
        lambda: _say(store, "c4b", 40),
        lambda: s.set_title("c4b", "tip"),
        lambda: s.delete("c4b", media_root=MEDIA_ROOT),
        lambda: s.delete("c2", media_root=MEDIA_ROOT),
        lambda: s.delete("c3b", include_compression_chain=True, media_root=MEDIA_ROOT),
        lambda: s.set_archived("c7", False),
    ):
        step()
        mark = _catch_up(store, query, held, mark)
        assert _shape(held) == _shape(_truth(store, query))


def test_changes_see_a_continued_one_shot(backend, scope_a):
    store = backend.open(scope_a)
    query = SessionQuery(order=SessionOrder.LAST_ACTIVE, exclude_oneshot_runs=True)
    _chat(store, "local-run", 1, "oneshot")
    seed_admission(store, "local-run", "r1", "terminal", "completed")
    mark = store.sessions.session_change_mark()
    seed_admission(store, "local-run", "r2", "terminal", "completed")
    assert _ids(store.sessions.session_list_changes(query, mark, limit=5).entries) == ["local-run"]


def test_changes_see_a_listing_marker(backend, scope_a):
    store = backend.open(scope_a)
    query = SessionQuery(order=SessionOrder.LAST_ACTIVE, exclude_oneshot_runs=True)
    marker = {"_branched_from": "origin"}
    for sid, write in (("local-a", lambda s: store.sessions.patch_model_config(s, marker)),
                       ("local-b", lambda s: store.sessions.patch_model_config_at_tip(s, marker)),
                       ("local-c", lambda s: store.sessions.replace_session_config(
                           s, ReplaceSessionConfig(model_config=marker)))):
        _chat(store, sid, 1, "oneshot")
        seed_admission(store, sid, f"r-{sid}", "terminal", "completed")
        mark = store.sessions.session_change_mark()
        write(sid)
        assert _ids(store.sessions.session_list_changes(query, mark, limit=5).entries) == [sid]


IMAGE = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
OPENERS = {"empty": "", "spaces": "   ", "lines": "\n\t ", "image": IMAGE, "text": "plan"}


@pytest.mark.parametrize("opener", OPENERS.values(), ids=OPENERS)
@pytest.mark.parametrize("write", ["hide", "hide_by_content", "edit", "edit_with_metadata", "merge", "worker", "worker_with_metadata"])
def test_changes_see_each_write_to_the_opening_prompt(backend, scope_a, opener, write):
    """CONTRACT: the first prompt gives the preview even without text, and a hidden one leaves it to the next."""
    store, epoch = worker(backend, scope_a)
    row = store.messages.append(SESSION, NewMessage(role="user", content=opener, timestamp=T + 1))
    _say(store, SESSION, 2)
    held, mark = store.sessions.list_sessions_page(RECENT, limit=5).entries, store.sessions.session_change_mark()
    contents = ["edited", *OPENERS.values()]
    edit, metadata = store.messages.set_user_message_content, {"job_prompt": "a job"}
    sequence = iter(range(1, 99))

    def by_worker(content, **kw):
        store.worker_executions.set_user_message_content(
            **ident(epoch, sequence=next(sequence)), row_id=row, content=content, **kw)

    def hidden(after):
        return [after, lambda: store.messages.merge_message_display_metadata(SESSION, row, display_kind="hidden"),
                lambda: store.messages.merge_message_display_metadata(SESSION, row, display_kind="note")]
    steps = {
        "hide": [lambda: None],
        "hide_by_content": [lambda: store.messages.set_latest_matching_message_display_kind(
            SESSION, role="user", content=opener, display_kind="hidden")],
        "edit": [lambda c=c: edit(SESSION, row, c) for c in contents],
        "edit_with_metadata": [lambda c=c: edit(SESSION, row, c, metadata) for c in contents],
        "merge": [lambda m=m: store.messages.merge_message_display_metadata(SESSION, row, display_kind=None, display_metadata={"job_prompt": m})
                  for m in ("a job", " ", None)],
        "worker": [lambda c=c: by_worker(c) for c in contents],
        "worker_with_metadata": [lambda c=c: by_worker(c, display_metadata=metadata) for c in contents],
    }[write]
    for step in (s for after in steps for s in hidden(after)):
        step()
        changes = store.sessions.session_list_changes(RECENT, mark, limit=5)
        assert not changes.removed
        held, mark = changes.entries or held, changes.mark
        fresh = store.sessions.list_sessions_page(RECENT, limit=5).entries
        assert [(str(e.session.session_id), e.preview) for e in held] == [(str(e.session.session_id), e.preview) for e in fresh]


def _returned_claim(store):
    _chat(store, "local-run", 1, "oneshot")
    epoch = store.runtime.begin_epoch(instance_id="e")
    store.admissions.admit(epoch=epoch, principal_id="p", session_id="local-run", request_id="r", payload={"text": "x"})
    claimed = store.admissions.claim(epoch=epoch, session_id="local-run")
    return "local-run", lambda: store.admissions.return_claim(
        epoch=epoch, admission_id=claimed.admission_id, generation=claimed.generation, queued_owner_epoch=epoch)


def _late_marker(store):
    _chat(store, "local-run", 1, "oneshot")
    seed_admission(store, "local-run", "r", "terminal", "completed")
    spec = NewSession(session_id=SessionId("local-run"), source="oneshot", model_config={"_branched_from": "origin"})
    return "local-run", lambda: store.sessions.create(spec)


def _edited_prompt(store):
    _chat(store, "c", 1)
    row = store.messages.read_transcript("c")[0].id
    return "c", lambda: store.messages.set_user_message_content("c", row, "edited")


def _late_transport(store):
    peer = dict(source="telegram", session_key="agent:main:telegram:dm:7", chat_id="7", chat_type="dm")
    _chat(store, "t", 1, **peer)
    return "t", lambda: store.routing.record_session_peer("t", transport_profile="worker", **peer)


def _restamped_root(store):
    peer = dict(source="telegram", session_key="agent:main:telegram:group:7", chat_id="7", chat_type="group")
    _chat(store, "root", 1, user_id="first", **peer)
    store.lineage.publish_compression_child(
        "root", NewSession(session_id=SessionId("tip"), source="telegram", parent_session_id="root"),
        [NewMessage(role="user", content="summary", timestamp=T + 2)], require_compression_lease=False)
    store.routing.record_session_peer("tip", user_id="next", **peer)
    return "tip", lambda: store.routing.record_session_peer("tip", user_id="next", include_compression_ancestors=True, **peer)


@pytest.mark.parametrize("prepare", [_returned_claim, _late_marker, _edited_prompt, _late_transport, _restamped_root])
def test_changes_see_a_write_beside_the_listed_cells(backend, scope_a, prepare):
    store = backend.open(scope_a)
    query = SessionQuery(order=SessionOrder.LAST_ACTIVE, exclude_oneshot_runs=True)
    sid, write = prepare(store)
    mark = store.sessions.session_change_mark()
    write()
    changes = store.sessions.session_list_changes(query, mark, limit=5)
    assert changes.entries == store.sessions.list_sessions(query, SessionWindow(limit=None))
    assert _ids(changes.entries) == [sid]
    write_again = store.sessions.session_change_mark()
    store.messages.set_user_message_content(sid, store.messages.read_transcript(sid)[0].id,
                                            store.messages.read_transcript(sid)[0].content)
    assert store.sessions.session_change_mark() == write_again  # CONTRACT: a write that changes nothing wakes nobody


def test_changes_are_bounded_and_marks_checked(backend, scope_a, scope_b):
    store, other = backend.open(scope_a), backend.open(scope_b)
    mark = store.sessions.session_change_mark()
    for n in range(5):
        seed_session(store, f"c{n}", "cli")
    _chat(store, "sub", 1, "subagent", parent_session_id="c0", lineage_kind=SessionLineageKind.DELEGATE)
    part = store.sessions.session_list_changes(RECENT, mark, limit=2)
    assert part.has_more and len(part.entries) == 2
    rest = store.sessions.session_list_changes(RECENT, part.mark, limit=50)
    assert not rest.has_more and len(set(_ids(part.entries)) | set(_ids(rest.entries))) == 5
    assert "sub" not in rest.removed
    assert other.sessions.session_list_changes(RECENT, mark, limit=5) is None
    now = rest.mark
    for bad in (SessionChangeMark(now.store, now.revision + 1, now.anchor),
                SessionChangeMark(now.store, now.revision, "forged"),
                SessionChangeMark("other", now.revision, now.anchor)):
        assert store.sessions.session_list_changes(RECENT, bad, limit=5) is None


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_paging_while_rows_move(backend, scope_a, seed):
    rng = random.Random(seed)
    store = backend.open(scope_a)
    query = SessionQuery(order=SessionOrder.LAST_ACTIVE)
    live = {f"c{n:02}": f"c{n:02}" for n in range(24)}
    for n, sid in enumerate(live):
        _chat(store, sid, n // 2)
    clock = 100
    mark = store.sessions.session_change_mark()
    page = store.sessions.list_sessions_page(query, limit=4)
    served = [k.root_id for k in page.keys]
    held = {}
    _apply(held, type("C", (), {"removed": (), "entries": page.entries}))
    touched = set()
    while page.has_more:
        for _ in range(3):
            clock += 1
            root = rng.choice(sorted(live))
            op = rng.choice(["move", "new", "archive", "delete", "compress"])
            if op == "new":
                live[f"n{clock}"] = _chat(store, f"n{clock}", clock)
                touched.add(f"n{clock}")
                continue
            touched.add(root)
            if op == "move":
                _say(store, live[root], clock)
            elif op == "archive":
                store.sessions.set_archived(live.pop(root), True)
            elif op == "delete":
                store.sessions.delete(live.pop(root), include_compression_chain=True, media_root=MEDIA_ROOT)
            else:
                _compress(store, live[root], f"{root}x{clock}", clock)
                live[root] = f"{root}x{clock}"
        page = store.sessions.list_sessions_page(query, limit=4, after=page.keys[-1])
        served += [k.root_id for k in page.keys]
        for entry in page.entries:
            held[str(entry.session.session_id)] = entry
    # CONTRACT: no chat is served twice and every untouched chat is served.
    assert len(served) == len(set(served))
    assert {f"c{n:02}" for n in range(24)} - touched <= set(served)
    _catch_up(store, query, held, mark, limit=7)
    assert _shape(held) == _shape(_truth(store, query))


def test_inclusive_bound_keeps_the_row_at_the_key(backend, scope_a):
    store = backend.open(scope_a)
    for n in range(4):
        _chat(store, f"c{n}", n, pinned=n == 0 or None)
    keys = store.sessions.list_sessions_page(RECENT, limit=None).keys
    page = store.sessions.list_sessions_page(RECENT, limit=None, after=keys[1], inclusive=True)
    assert _ids(page.entries) == ["c2", "c1"] and page.pinned == ()
    assert _ids(store.sessions.list_sessions_page(RECENT, limit=None, after=keys[1]).entries) == ["c1"]
