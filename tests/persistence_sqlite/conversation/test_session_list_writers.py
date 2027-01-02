"""Every writer of what a listing reads, followed by a changes read, equals a fresh list."""

import random
import sqlite3
from contextlib import closing, suppress

import pytest

from persistence import CompressionClosed, RewindRefused
from persistence.core.errors import PermanentStoreError
from persistence.conversation.messages import NewMessage, ReplaceMode, RewindTargetUnavailable
from persistence.conversation.sessions import (
    NewSession, ReplaceSessionConfig, SessionLineageKind, SessionOrder, SessionQuery, SessionWindow, TitleSource,
)
from persistence_assembly import open_persistence, open_profile_repair, profile_scope
from tests.fixtures.storage_seed import seed_admission, seed_usage

T = 1_790_000_000.0
#: Written by every API call, heartbeat or title worker and read again with the list itself, not with its changes.
UNREPORTED = frozenset({
    "last_activity_at", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens",
    "api_call_count", "estimated_cost_usd", "actual_cost_usd", "cost_status", "cost_source", "pricing_version",
    "transcript_revision", "rewind_count", "runtime_revision", "runtime_generation", "turn_started_at", "billing_provider", "billing_base_url", "billing_mode", "model_config", "origin_json", "session_key",
})
QUERIES = [
    SessionQuery(order=SessionOrder.LAST_ACTIVE, include_pinned=True, exclude_oneshot_runs=True, min_message_count=1),
    SessionQuery(order=SessionOrder.STARTED_AT, include_archived=True, sources=("cli", "telegram")),
    SessionQuery(order=SessionOrder.LAST_ACTIVE, include_archived=True, include_hidden=True, include_subagents=True),
]


def _user(text, at, **kw):
    return NewMessage(role="user", content=text, timestamp=T + at, **kw)


def _listed(store, query):
    rows = [e.as_list_row() for e in store.sessions.list_sessions(query, SessionWindow(limit=None), compact_rows=True)]
    return {r["id"]: {k: v for k, v in r.items() if k not in UNREPORTED} for r in rows}


def _catch_up(store, query, held, mark, limit):
    while True:
        changes = store.sessions.session_list_changes(query, mark, limit=limit, compact_rows=True)
        assert changes is not None
        for sid in changes.removed:
            held.pop(str(sid), None)
        for row in (e.as_list_row() for e in changes.entries):
            for sid in row.get("_lineage_ids") or ():
                held.pop(sid, None)
            held[row["id"]] = {k: v for k, v in row.items() if k not in UNREPORTED}
        mark = changes.mark
        if not changes.has_more:
            return mark


def _differences(held, fresh):
    return {sid: [(k, a.get(k), b.get(k)) for k in {**a, **b} if a.get(k) != b.get(k)] if a and b else (a is None, b is None)
            for sid in {**held, **fresh} if (a := held.get(sid)) != (b := fresh.get(sid))}


#: A list shows none of these as text, and yet the first prompt is the one it takes.
IMAGE = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
BLANKS = ["", "   ", "\n\t ", IMAGE]


class Writers:
    """One method per public writer. Each picks its own target, and may find nothing to do."""

    def __init__(self, store, home, rng):
        self.store, self.home, self.rng, self.at, self.ids = store, home, rng, 100, []
        for n in range(4):
            self.new()
        for n in range(2):
            self._chat(f"local-run{n}", source="oneshot")
            self.ids.append(f"local-run{n}")

    def _tick(self):
        self.at += 10
        return self.at

    def _chat(self, sid, source="cli", opener="plan a", **kw):
        self.store.sessions.create(NewSession(session_id=sid, source=source, **kw))
        for text in (opener, "hello b"):
            self.store.messages.append(sid, _user(text, self._tick()))
            self.store.messages.append(sid, NewMessage(role="assistant", content="ok", timestamp=T + self._tick()))

    def _any(self, where="1"):
        with closing(sqlite3.connect(self.home / "state.db")) as conn:
            found = [r[0] for r in conn.execute(f"SELECT id FROM sessions WHERE {where} ORDER BY id")]
        return self.rng.choice(found) if found else None

    def _row(self, sid, role="user"):
        rows = [r for r in self.store.messages.read_transcript(sid) if r.role == role]
        return rows[0].id if rows else None

    def _prompt(self):
        """A chat and one of its first prompts."""
        sid = self._any()
        rows = [r.id for r in self.store.messages.read_transcript(sid) if r.role == "user"][:3]
        return sid, self.rng.choice(rows) if rows else None

    def _text(self):
        if self.rng.random() < 0.4:
            return self.rng.choice(BLANKS)
        return self.rng.choice(["plan", "hello", "other"]) + f" {self._tick()}"

    def new(self):
        sid = f"c{self._tick()}"
        self._chat(sid)
        self.ids.append(sid)

    def new_with_a_blank_opener(self):
        self._chat(f"c{self._tick()}", opener=self.rng.choice(BLANKS))

    def append(self):
        self.store.messages.append(self._any(), _user(self._text(), self._tick()))

    def edit_message(self):
        sid, row = self._prompt()
        if row is not None:
            self.store.messages.set_user_message_content(sid, row, self._text())

    def edit_with_metadata(self):
        sid, row = self._prompt()
        if row is not None:
            self.store.messages.set_user_message_content(sid, row, self._text(), {"job_prompt": self.rng.choice(["a job", " ", None])})

    def worker_edit(self):
        from persistence.sqlite.workers._lifecycle import worker_user_content
        sid, row = self._prompt()
        if row is not None:
            payload = {"row_id": row, "content": self._text()}
            if self.rng.random() < 0.5:
                payload["display_metadata"] = {"job_prompt": self.rng.choice(["a job", " ", None])}
            holder = self.store.sessions._store.holder()
            holder._execute_write(lambda conn: worker_user_content(holder, conn, sid, payload))

    def flushed_edit(self):
        sid = f"f{self._tick()}"
        self.store.sessions.create(NewSession(session_id=sid, source="cli"))
        mine = self.store.messages.append_batch(sid, [_user(self._text(), self.at)]).outcomes[0]
        self.store.messages.append(sid, _user("hello next", self._tick()))
        yield
        self.store.messages.append_batch(
            sid, [_user(self._text(), self.at, repair_target=mine.id, db_row_snapshot=mine.db_row_snapshot)])

    def hide_message(self):
        """Or show it again."""
        sid, row = self._prompt()
        if row is not None:
            self.store.messages.merge_message_display_metadata(sid, row, display_kind=self.rng.choice(["hidden", "hidden", "note"]))

    def merge_metadata(self):
        sid, row = self._prompt()
        if row is not None:
            self.store.messages.merge_message_display_metadata(
                sid, row, display_kind=None, display_metadata={"job_prompt": self.rng.choice(["a job", " ", None]), "k": self.at})

    def display_kind_by_content(self):
        sid = self._any()
        for row in self.store.messages.read_transcript(sid)[:1]:
            self.store.messages.set_latest_matching_message_display_kind(
                sid, role=row.role, content=row.content, display_kind="hidden")

    def deactivate(self):
        sid = self._any()
        if (row := self._row(sid)) is not None:
            self.store.messages.deactivate_message(sid, row)

    def replace(self):
        self.store.messages.replace_transcript(
            self._any("source != 'subagent'"), [_user(self._text(), self._tick()), _user("more", self._tick())],
            self.rng.choice(list(ReplaceMode)))

    def clear(self):
        self.store.messages.clear_transcript(self._any())

    def compact(self):
        self.store.messages.compact(self._any(), [_user(self._text(), self._tick())])

    def rewind(self):
        sid = self._any()
        if sum(r.role == "user" for r in self.store.messages.read_transcript(sid)) > 1:
            self.store.messages.rewind_user_turn(sid, self.rng.choice([0, 1]))

    def refuse(self):
        self.store.messages.retain_refused_turn_for_display(self._any(), notice="refused")

    def title(self):
        self.store.sessions.set_title(self._any(), f"plan {self._tick()}")

    def auto_title(self):
        self.store.sessions.set_auto_title(self._any(), f"auto {self._tick()}", source=TitleSource.DERIVED)

    def archive(self):
        self.store.sessions.set_archived(self._any(), self.rng.random() < 0.5)

    def pin(self):
        self.store.sessions.set_pinned(self._any(), self.rng.random() < 0.5)

    def hide(self):
        self.store.sessions.set_hidden(self._any(), self.rng.random() < 0.4)

    def read(self):
        self.store.sessions.set_read(self._any(), self.rng.random() < 0.5)

    def cwd(self):
        self.store.sessions.update_cwd(self._any(), f"/w/{self._tick()}")

    def model(self):
        self.store.sessions.update_model(self._any(), f"m{self._tick()}")

    def end(self):
        self.store.sessions.end(self._any(), self.rng.choice(["session_reset", "user_exit"]))

    def reopen(self):
        self.store.sessions.reopen(self._any())

    def reset_child(self):
        parent = self._any("end_reason = 'session_reset'")
        if parent is not None:
            sid = f"r{self._tick()}"
            self._chat(sid, parent_session_id=parent)

    def legacy_reset(self):
        """A reset child from before markers, which a reopen of its parent stamps."""
        parent, child = f"p{self._tick()}", f"q{self._tick()}"
        self._chat(parent, source="telegram", session_key=f"agent:main:telegram:dm:{self.at}")
        self.store.sessions.end(parent, "session_reset")
        self._chat(child, source="telegram", parent_session_id=parent, session_key=f"agent:main:telegram:dm:{self.at}")
        self.store.sessions.reopen(parent)

    def branch(self):
        self._chat(f"b{self._tick()}", parent_session_id=self._any(), lineage_kind=SessionLineageKind.BRANCH)

    def marker(self):
        write = self.rng.choice([self.store.sessions.patch_model_config, self.store.sessions.patch_model_config_at_tip])
        write(self._any(), {self.rng.choice(["_branched_from", "_reset_from", "_voice_chat", "_chat_adopted"]): "c110"})

    def config(self):
        self.store.sessions.replace_session_config(
            self._any(), ReplaceSessionConfig(model_config={"_branched_from": "c110", "_fork_after_row_id": 2}))

    def late_constructor(self):
        """A row another writer created first takes the marker and identity the constructor brings."""
        sid = self._any("source != 'subagent'")
        self.store.sessions.create(NewSession(
            session_id=sid, source="cli", user_id="u1", chat_id="9", model_config={"_branched_from": "c110"}))

    def peer(self):
        """A refresh of the same few values, so some change one field only, and some only an earlier segment."""
        pick = self.rng.choice
        sid = self._any("parent_session_id IN (SELECT id FROM sessions WHERE end_reason = 'compression')") or self._any()
        for _ in range(3):
            self.store.routing.record_session_peer(
                sid, source="telegram", session_key="agent:main:telegram:group:7", user_id=pick(["7", "8"]),
                chat_id=pick(["7", "9"]), chat_type=pick(["dm", "group"]), thread_id=pick([None, "3"]),
                display_name=pick([None, "Room"]), transport_profile=pick([None, "worker", "other"]),
                include_compression_ancestors=pick([True, False]))
            yield

    def compress(self):
        parent = self._any("end_reason IS NULL AND source != 'subagent'")
        if parent is not None:
            self.store.lineage.publish_compression_child(
                parent, NewSession(session_id=f"{parent}x{self._tick()}", source="cli", parent_session_id=parent),
                [_user(self._text(), self._tick())], require_compression_lease=False)

    def claim_and_return(self):
        sid = self._any("source = 'oneshot'")
        if sid is None:
            return
        epoch = self.store.runtime.begin_epoch(instance_id=f"e{self._tick()}")
        self.store.admissions.admit(epoch=epoch, principal_id="p", session_id=sid, request_id=f"q{self.at}", payload={"text": "x"})
        claimed = self.store.admissions.claim(epoch=epoch, session_id=sid)
        yield
        self.store.admissions.return_claim(epoch=epoch, admission_id=claimed.admission_id, generation=claimed.generation,
                                           queued_owner_epoch=epoch)
        self.store.admissions.cancel(epoch=epoch, admission_id=claimed.admission_id)

    def turn(self):
        sid = self._any("source = 'oneshot'")
        if sid is not None:
            seed_admission(self.store, sid, f"t{self._tick()}", "terminal", "completed")

    def usage(self):
        seed_usage(self.store, self._any(), input_tokens=5)

    def delete(self):
        self.store.sessions.delete(self._any(), include_compression_chain=self.rng.random() < 0.5, media_root=str(self.home / "m"))

    def discard(self):
        self.store.sessions.discard_unadmitted(self._any("id NOT IN (SELECT parent_session_id FROM sessions WHERE parent_session_id IS NOT NULL)"), media_root=str(self.home / "m"))

    def delete_moved(self):
        open_profile_repair(profile_scope(home=self.home), read_only=False).delete_moved_session(
            self._any("id NOT IN (SELECT target_session_id FROM session_admissions)"))


OPS = sorted(name for name in vars(Writers) if not name.startswith("_"))


@pytest.fixture
def home(tmp_path):
    (tmp_path / "config.yaml").write_text("{}\n", encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("seed", range(12))
def test_every_writer_then_changes_equals_a_fresh_list(home, seed):
    rng = random.Random(seed)
    with open_persistence(profile_scope(home=home)) as store:
        world = Writers(store, home, rng)
        state = [[q, _listed(store, q), store.sessions.session_change_mark()] for q in QUERIES]

        def check(op):
            for entry in state:
                query, held, mark = entry
                entry[2] = _catch_up(store, query, held, mark, rng.choice([1, 3, 50]))
                fresh = _listed(store, query)
                assert _differences(held, fresh) == {}, op

        for _ in range(2):  # every writer meets the state the others leave, in two orders
            for op in rng.sample(OPS, len(OPS)):
                with suppress(CompressionClosed, RewindRefused, RewindTargetUnavailable):  # the target refuses this write
                    for _ in getattr(world, op)() or ():
                        check(op)
                check(op)
                if world._any() is None or rng.random() < 0.2:
                    world.new()
                    check("new")


def _raw(home, *statements):
    """State only an older version or another writer leaves, which bumps nothing itself."""
    with closing(sqlite3.connect(home / "state.db")) as conn:
        for sql, *params in statements:
            conn.execute(sql, params)
        conn.commit()


def _compressed(w, parent, child, **kw):
    w.store.lineage.publish_compression_child(
        parent, NewSession(session_id=child, source="cli", parent_session_id=parent, **kw),
        [_user("plan next", w._tick())], require_compression_lease=False)


def _returned_claim(w):
    epoch = w.store.runtime.begin_epoch(instance_id="e")
    w.store.admissions.admit(epoch=epoch, principal_id="p", session_id="local-run0", request_id="q", payload={"text": "x"})
    claimed = w.store.admissions.claim(epoch=epoch, session_id="local-run0")
    return lambda: w.store.admissions.return_claim(
        epoch=epoch, admission_id=claimed.admission_id, generation=claimed.generation, queued_owner_epoch=epoch)


def _stamping_reopen(w):
    key = "agent:main:telegram:dm:5"
    w._chat("p", source="telegram", session_key=key)
    w.store.sessions.end("p", "session_reset")
    w._chat("q", source="telegram", parent_session_id="p", session_key=key)
    _raw(w.home, ("UPDATE sessions SET model_config = NULL WHERE id = 'q'",))
    return lambda: w.store.sessions.reopen("p")


def _discarded_continuation(w):
    _compressed(w, "c110", "next")
    return lambda: w.store.sessions.discard_unadmitted("next", media_root=str(w.home / "m"))


def _first_peer(w):
    w._chat("t", source="telegram", session_key="agent:main:telegram:dm:7")
    return lambda: w.store.routing.record_session_peer(
        "t", source="telegram", user_id="7", session_key="agent:main:telegram:dm:7", chat_id="7", chat_type="dm")


def _stamped_ancestors(w):
    _compressed(w, "c110", "next")
    _raw(w.home, ("UPDATE sessions SET created_source = NULL WHERE id IN ('c110', 'next')",))
    from persistence.sqlite.workers._receipt import _worker_usage
    holder = w.store.sessions._store.holder()
    return lambda: holder._execute_write(lambda conn: _worker_usage(holder, conn, "next", {"source": "cli"}))


def _legacy_ancestors(w):
    _compressed(w, "c110", "next")
    _raw(w.home, ("UPDATE sessions SET created_source = NULL WHERE id = 'c110'",))
    from persistence.sqlite.conversation._store.compression import stamp_legacy_compression_chains
    return lambda: stamp_legacy_compression_chains(w.store.sessions._store.holder())


def _late_surface(w):
    _raw(w.home, ("UPDATE sessions SET created_source = NULL WHERE id = 'c110'",))
    from persistence.sqlite.workers._receipt import _worker_usage
    holder = w.store.sessions._store.holder()
    return lambda: holder._execute_write(lambda conn: _worker_usage(holder, conn, "c110", {"source": "cli"}))


def _worker_edit(w):
    from persistence.sqlite.workers._lifecycle import worker_user_content
    holder, row = w.store.sessions._store.holder(), w._row("c110")
    return lambda: holder._execute_write(
        lambda conn: worker_user_content(holder, conn, "c110", {"row_id": row, "content": "other"}))


def _flushed_edit(w):
    """A turn flush that finds its stored prompt and rewrites it in place."""
    w.store.sessions.create(NewSession(session_id="s", source="cli"))
    mine = w.store.messages.append_batch("s", [_user("plan", 5)]).outcomes[0]
    return lambda: w.store.messages.append_batch(
        "s", [_user("plan and more", 5, repair_target=mine.id, db_row_snapshot=mine.db_row_snapshot)])


def _healed_reset(w):
    from persistence.sqlite._schema import _heal_reset_rows_carrying_a_delegate_marker as heal
    w._chat("reset", source="telegram", session_key="agent:main:telegram:dm:3")
    _raw(w.home, ("UPDATE sessions SET model_config = ? WHERE id = 'reset'", '{"_reset_from": "x", "_delegate_from": "x"}'))
    holder = w.store.sessions._store.holder()
    return lambda: holder._execute_write(lambda conn: heal(holder, conn.cursor()))


@pytest.mark.parametrize("prepare", [
    _returned_claim, _stamping_reopen, _discarded_continuation, _first_peer, _stamped_ancestors, _legacy_ancestors, _late_surface, _worker_edit,
    _flushed_edit, _healed_reset,
])
def test_a_rare_writer_then_changes_equals_a_fresh_list(home, prepare):
    with open_persistence(profile_scope(home=home)) as store:
        write = prepare(Writers(store, home, random.Random(0)))
        held, mark = [_listed(store, q) for q in QUERIES], store.sessions.session_change_mark()
        before = [dict(h) for h in held]
        write()
        for query, rows in zip(QUERIES, held, strict=True):
            _catch_up(store, query, rows, mark, 50)
            assert _differences(rows, _listed(store, query)) == {}
        assert held != before, "the case changes no listing"


_PEER = {"source": "telegram", "session_key": "agent:main:telegram:group:7", "user_id": "7", "chat_id": "7",
         "chat_type": "group", "thread_id": "1", "display_name": "Room", "transport_profile": "default"}


@pytest.mark.parametrize("field", [None, *_PEER])
@pytest.mark.parametrize("chain", [False, True])
def test_a_peer_refresh_of_one_field_is_recorded(home, field, chain):
    with open_persistence(profile_scope(home=home)) as store:
        w = Writers(store, home, random.Random(0))
        store.routing.record_session_peer("c110", **_PEER)
        sid, peer = "c110", {**_PEER, **({field: "new"} if field else {})}
        if chain:  # the last segment has the peer already, and the chat lists with the first one's
            _compressed(w, "c110", "next")
            sid = "next"
            store.routing.record_session_peer(sid, **peer)
        held, mark = [_listed(store, q) for q in QUERIES], store.sessions.session_change_mark()
        store.routing.record_session_peer(sid, include_compression_ancestors=chain, **peer)
        for query, rows in zip(QUERIES, held, strict=True):
            _catch_up(store, query, rows, mark, 50)
            assert _differences(rows, _listed(store, query)) == {}
        assert (store.sessions.session_change_mark() == mark) is (field is None), "the same values wake nobody"


_BAD_TEXT = "UPDATE messages SET content = CAST(X'ff68656c6c6f' AS TEXT) WHERE id = ?"
_BAD_BYTES = "UPDATE messages SET content = X'ff68656c6c6f' WHERE id = ?"


@pytest.mark.parametrize("damage", [_BAD_TEXT, _BAD_BYTES, "start"], ids=["text", "bytes", "start"])
@pytest.mark.parametrize("write", ["edit", "hide", "replace", "compact", "clear"])
def test_a_damaged_chat_can_be_written_and_is_recorded(home, damage, write):
    """The write may be the one that repairs it."""
    with open_persistence(profile_scope(home=home)) as store:
        Writers(store, home, random.Random(0))
        row = store.messages.read_transcript("c110")[0].id
        if damage == "start":
            _raw(home, ("UPDATE sessions SET started_at = 'unknown', model_config = ? WHERE id = 'c110'", '{"_branched_from": "x"}'))
        else:
            _raw(home, (damage, row))
        mark = store.sessions.session_change_mark()
        rows = [_user("repaired", 1)]
        calls = {
            "edit": lambda: store.messages.set_user_message_content("c110", row, "repaired"),
            "hide": lambda: store.messages.merge_message_display_metadata("c110", row, display_kind="hidden"),
            "replace": lambda: store.messages.replace_transcript("c110", rows, ReplaceMode.DESTRUCTIVE),
            "compact": lambda: store.messages.compact("c110", rows),
            "clear": lambda: store.messages.clear_transcript("c110"),
        }
        if write == "compact" and damage == _BAD_TEXT:  # the compaction itself reads that text
            with pytest.raises(PermanentStoreError, match="UTF-8"):
                calls[write]()
            return
        calls[write]()
        with closing(sqlite3.connect(home / "state.db")) as conn:
            found = {r[0] for r in conn.execute("SELECT session_id FROM sessions_change_journal WHERE revision > ?", (mark.revision,))}
        assert found == {"c110"}


def test_only_damaged_text_is_forgiven(home):
    """Any other error of the read around a write fails that write."""
    from persistence.sqlite.conversation._store.list_journal import journaled_message
    with open_persistence(profile_scope(home=home)) as store:
        Writers(store, home, random.Random(0))
        holder = store.sessions._store.holder()

        def write(conn):
            conn.execute("ALTER TABLE messages RENAME COLUMN display_kind TO gone")
            with journaled_message(conn, "c110", 1):
                pass
        with pytest.raises(sqlite3.OperationalError, match="display_kind"):
            holder._execute_write(write)


@pytest.mark.parametrize("opener", [*BLANKS, "plan a"], ids=["empty", "spaces", "lines", "image", "text"])
@pytest.mark.parametrize("branch", [False, True])
def test_every_change_of_the_first_prompt_is_recorded(home, opener, branch):
    """Hidden, shown, edited and annotated, by the chat itself and by a worker, from and to a prompt without text."""
    from persistence.sqlite.workers._lifecycle import worker_user_content
    with open_persistence(profile_scope(home=home)) as store:
        w, messages, holder = Writers(store, home, random.Random(0)), store.messages, store.sessions._store.holder()
        kw = {"parent_session_id": "c110", "lineage_kind": SessionLineageKind.BRANCH} if branch else {}
        w._chat("c", opener=opener, **kw)
        row = w._row("c")

        def worker(content, **payload):
            holder._execute_write(lambda conn: worker_user_content(holder, conn, "c", {"row_id": row, "content": content, **payload}))

        def show(kind, metadata=None):
            messages.merge_message_display_metadata("c", row, display_kind=kind, display_metadata=metadata)
        writes = [lambda: show("hidden"), lambda: show("note"), lambda: show(None, {"job_prompt": "a job"}),
                  lambda: show(None, {"job_prompt": None}), lambda: show("hidden")]
        for content in (*BLANKS, "plan b"):
            writes += [lambda c=content: messages.set_user_message_content("c", row, c), lambda: show("note"),
                       lambda c=content: worker(c, display_metadata={"job_prompt": "a job"}), lambda: show("hidden"),
                       lambda c=content: worker(c, display_metadata={"job_prompt": None}), lambda: show("note"),
                       lambda c=content: worker(c), lambda: show("hidden")]
        held, mark = [_listed(store, q) for q in QUERIES], store.sessions.session_change_mark()
        for n, write in enumerate(writes):
            write()
            marks = [_catch_up(store, q, rows, mark, 50) for q, rows in zip(QUERIES, held, strict=True)]
            for query, rows in zip(QUERIES, held, strict=True):
                assert _differences(rows, _listed(store, query)) == {}, n
            mark = marks[0]


def test_a_peer_refresh_passes_a_damaged_ancestor_id(home):
    with open_persistence(profile_scope(home=home)) as store:
        w = Writers(store, home, random.Random(0))
        _compressed(w, "c110", "next")
        _raw(home, ("UPDATE sessions SET id = CAST(X'ff' AS TEXT) WHERE id = 'c110'",),
             ("UPDATE sessions SET parent_session_id = CAST(X'ff' AS TEXT) WHERE id = 'next'",))
        mark = store.sessions.session_change_mark()
        store.routing.record_session_peer("next", include_compression_ancestors=True, **_PEER)
        with closing(sqlite3.connect(home / "state.db")) as conn:
            assert conn.execute("SELECT DISTINCT user_id FROM sessions WHERE end_reason = 'compression' OR id = 'next'").fetchall() == [("7",)]
            assert conn.execute("SELECT 1 FROM sessions_change_journal WHERE revision > ? AND session_id = 'next'", (mark.revision,)).fetchone()
