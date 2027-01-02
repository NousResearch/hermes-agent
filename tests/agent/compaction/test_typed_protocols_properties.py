"""Property tests for compaction's typed host roles and the persisted-state boundary under them.

* The role protocols in ``agent.compaction.protocols``: a hand-written pure-Python host satisfies a role
  exactly when it has every member, a store capability counts only on the class, and the compaction
  readers that consult a capability call it exactly when the host has it.
* Stored admission payloads: whatever text sits in ``session_admissions.payload_json``, the admission
  reads never raise and return only decoded dicts, and maintenance never rewrites a corrupt row.
* The durable compaction counters on ``sessions``: a write survives a store reopen, a non-decreasing run of
  writes reads back non-decreasing across reopens, and a corrupt stored value reads as zero.
* ``agent.compaction.protocols`` (and the leaf value types it re-exports) loads only the standard library.

Real objects only: a real SQLite store through ``persistence.sqlite.SQLiteBackend`` and plain classes as
hosts; no mocks.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agent.compaction import protocols
from agent.compaction.persistence import recovery, store
from agent.compaction.turn import runtime_bridge
from hermes_constants import get_hermes_home
from persistence.sqlite import SQLiteBackend, _registry
from tests.contracts._scopes import profile_scope
from tests.fixtures.storage_seed import seed_session

REPO = Path(__file__).resolve().parents[3]
# Each example opens its own store, so no generated draw sees rows an earlier one left behind.
_DB_EXAMPLES = settings(max_examples=30, deadline=None)


# --- a real store ---------------------------------------------------------------------------------------------


class _Store:
    """One profile store on disk that a test can close and reopen."""

    def __init__(self, root: Path) -> None:
        self.scope = profile_scope(f"typed-{uuid.uuid4().hex[:8]}")
        self.path = root / "state.db"
        self._backend: Any = None
        self.store: Any = None
        self.reopen()

    def reopen(self) -> Any:
        self.close()
        self._backend = SQLiteBackend({self.scope.hermes_home_key: self.path})
        self.store = self._backend.open(self.scope)
        self.store.ready()
        return self.store

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()
            _registry.close_all()
            self._backend = self.store = None

    def write(self, sql: str, params: tuple = ()) -> None:
        self.store.holder()._execute_write(lambda conn: conn.execute(sql, params))


@contextmanager
def fresh_store() -> Iterator[_Store]:
    """A new store in its own temporary directory, closed and removed when the example ends."""
    with tempfile.TemporaryDirectory(dir=get_hermes_home()) as root:
        opened = _Store(Path(root))
        try:
            yield opened
        finally:
            opened.close()


def _insert_admission(db: _Store, session_id: str, payload_json: str, *, principal: str, request_id: str,
                      status: str = "terminal") -> str:
    admission_id = uuid.uuid4().hex
    db.write(
        "INSERT INTO session_admissions(admission_id, request_id, principal_id, target_session_id, lineage_json,"
        " payload_json, payload_digest, intent, status, generation) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (admission_id, request_id, principal, session_id, "[]", payload_json, "d", "queue", status, 1))
    return admission_id


def _webhook(chat_id: str) -> dict[str, Any]:
    return {"native_text_v1": {"source": {"chat_id": chat_id, "platform": "webhook"}}, "text": "hi"}


_PIXELS = "data:image/png;base64,iVBORw0KGgo="
# Text a stored payload may hold after damage: arbitrary text, non-object JSON, JSON5 that SQLite accepts and
# Python refuses, truncations of a real payload, nesting past both parsers' depth limits, and a NUL tail.
_corrupt_payloads = st.one_of(
    st.text(max_size=80),
    st.builds(json.dumps, st.one_of(st.integers(), st.lists(st.integers(), max_size=3), st.none(), st.text(max_size=8))),
    st.sampled_from([
        '{"native_text_v1":{"source":{"chat_id":"c","platform":"webhook"}},}',
        "{'native_text_v1':{'source':{'chat_id':'c','platform':'webhook'}}}",
        '{"api_turn_v1":{"history":[1],},"x":"' + _PIXELS + '"}',
        "[" * 1100 + "]" * 1100,
        '{"a":' * 1100 + "1" + "}" * 1100,
    ]),
    st.builds(lambda n: json.dumps(_webhook("c"))[:n], st.integers(0, 60)),
    # SQLite reads text up to a NUL, so these pass ``json_valid`` and still fail Python's decoder.
    st.builds(lambda tail: json.dumps(_webhook("c")) + "\x00" + tail, st.text(max_size=5)),
    st.just('{"api_turn_v1":{"history":[{"role":"user","content":"x"}]}}\x00'),
)


# --- stored admission payloads --------------------------------------------------------------------------------


@_DB_EXAMPLES
@given(corrupt=st.lists(_corrupt_payloads, min_size=1, max_size=4), good=st.integers(0, 3))
def test_admission_reads_skip_corrupt_payloads_and_keep_every_decodable_one(corrupt, good) -> None:
    sid = f"w-{uuid.uuid4().hex[:8]}"
    chat = uuid.uuid4().hex
    with fresh_store() as db:
        seed_session(db.store, sid, "webhook")
        for n, text in enumerate(corrupt):
            _insert_admission(db, sid, text.replace('"c"', json.dumps(chat)), principal="p", request_id=f"bad{n}")
        good_ids = {_insert_admission(db, sid, json.dumps(_webhook(chat)), principal="p", request_id=f"ok{n}")
                    for n in range(good)}
        admissions = db.store.admissions

        payloads = admissions.webhook_ingress_payloads(chat_id=chat)
        assert all(type(p) is dict for p in payloads)
        assert payloads.count(_webhook(chat)) >= good
        assert all(p["native_text_v1"]["source"]["chat_id"] == chat for p in payloads)
        unfinalized = admissions.unfinalized_webhook_admissions()
        assert good_ids <= set(unfinalized)
        # Webhook recovery reads every listed id back; none of them may fail that read.
        for admission_id in unfinalized:
            assert type(admissions.get(admission_id=admission_id).payload) is dict


@_DB_EXAMPLES
@given(corrupt=st.lists(_corrupt_payloads, min_size=1, max_size=4))
def test_api_payload_compaction_never_raises_and_leaves_corrupt_rows_untouched(corrupt) -> None:
    sid = f"a-{uuid.uuid4().hex[:8]}"
    with fresh_store() as db:
        seed_session(db.store, sid, "api_server")
        rows = {_insert_admission(db, sid, text + _PIXELS * (n % 2), principal="api", request_id=f"r{n}"): text
                + _PIXELS * (n % 2) for n, text in enumerate(corrupt)}
        admissions = db.store.admissions

        candidates = admissions.api_compaction_candidates()
        assert set(candidates) <= set(rows)
        admissions.compact_api_payloads(admission_ids=list(rows))
        stored = dict(db.store.holder()._read_all(
            f"SELECT admission_id, payload_json FROM session_admissions WHERE admission_id IN ({','.join('?' * len(rows))})",
            tuple(rows)))
    for admission_id, text in rows.items():
        try:
            decodable = isinstance(json.loads(text), dict)
        except (ValueError, RecursionError):
            decodable = False
        if not decodable:
            assert stored[admission_id] == text


# --- durable compaction counters ------------------------------------------------------------------------------


@_DB_EXAMPLES
@given(steps=st.lists(st.tuples(st.integers(0, 50), st.booleans()), min_size=1, max_size=6))
def test_compaction_counter_is_monotonic_across_store_reopens(steps) -> None:
    sid = f"c-{uuid.uuid4().hex[:8]}"
    with fresh_store() as db:
        seed_session(db.store, sid, "cli")
        value, seen = 0, []
        for bump, reopen in steps:
            value += bump
            db.store.lineage.set_compression_ineffective_count(sid, value)
            if reopen:
                db.reopen()
            seen.append(db.store.lineage.compression_ineffective_count(sid))
        assert seen == sorted(seen)
        assert seen[-1] == value
        db.reopen()
        assert db.store.lineage.compression_ineffective_count(sid) == value


@_DB_EXAMPLES
@given(raw=st.one_of(
    st.integers(-10**6, 10**6), st.floats(allow_nan=False, allow_infinity=True), st.text(max_size=12),
    st.sampled_from(["1e999", "-1e999", "nan", "3.5", ""])))
def test_corrupt_stored_counter_reads_as_a_non_negative_int(raw) -> None:
    sid = f"k-{uuid.uuid4().hex[:8]}"
    with fresh_store() as db:
        seed_session(db.store, sid, "cli")
        db.write("UPDATE sessions SET compression_ineffective_count = ? WHERE id = ?", (raw, sid))
        for _ in range(2):
            count = db.store.lineage.compression_ineffective_count(sid)
            assert type(count) is int and count >= 0
            db.reopen()


# --- role protocols with plain hosts --------------------------------------------------------------------------

_STORE_CAPS = {
    protocols.CooldownRowReader: "get_compression_failure_cooldown_row",
    protocols.CooldownRowRestorer: "restore_compression_failure_cooldown_row",
    protocols.CooldownRecorder: "record_compression_failure_cooldown",
    protocols.CooldownClearer: "clear_compression_failure_cooldown",
    protocols.SessionRowReader: "get_session",
    protocols.OrphanReopener: "reopen_orphaned_compression_session",
    protocols.CompressionTipReader: "get_compression_tip",
    protocols.ConversationLoader: "get_messages_as_conversation",
    protocols.LockHolderReader: "get_compression_lock_holder",
    protocols.MessageRoleReader: "get_message_role",
    protocols.RewrittenRowReader: "rewritten_held_row_ids",
    protocols.CooldownReader: "get_compression_failure_cooldown",
    protocols.ModelConfigReader: "get_session_model_config_value",
    protocols.ModelConfigPatcher: "patch_session_model_config",
    protocols.PrunedRowRewriter: "rewrite_pruned_rows",
    protocols.ArchiveCompactor: "archive_and_compact",
    protocols.MessageWatermarkReader: "get_active_message_watermark",
}
_DISPLAY_CAPS = {protocols.ActivitySink: "_touch_activity", protocols.WarningSink: "_emit_warning",
                 protocols.StatusSink: "_emit_status"}
# NoticeSink's members; every display host below has them, so DisplayHost turns on the three sinks.
_NOTICE_MEMBERS = {"status_callback", "event_callback", "_warn_uncompressed_context_overflow",
                   "_clear_context_overflow_warn"}


def _host_class(methods: set[str], calls: list) -> type:
    def method(name: str):
        def call(self, *args, **kwargs):
            calls.append((name, args, kwargs))
            return {"ended_at": 1.0, "end_reason": "compression"} if name == "get_session" else True
        return call
    return type("PlainHost", (), {name: method(name) for name in methods})


@given(chosen=st.sets(st.sampled_from(sorted(_STORE_CAPS.values()))))
def test_store_host_satisfies_exactly_the_capabilities_it_defines(chosen) -> None:
    host = _host_class(chosen, [])()
    for role, member in _STORE_CAPS.items():
        assert protocols.class_provides(host, role) == (member in chosen)
    assert protocols.class_provides(host, protocols.CompactionStoreHost) == (chosen == set(_STORE_CAPS.values()))
    assert isinstance(host, protocols.CompactionStoreHost) == (chosen == set(_STORE_CAPS.values()))


@given(chosen=st.sets(st.sampled_from(sorted(_STORE_CAPS.values()))))
def test_a_store_capability_set_on_the_instance_does_not_count(chosen) -> None:
    calls: list = []
    host = _host_class(set(), calls)()
    for name in chosen:
        setattr(host, name, lambda *a, **k: calls.append(a) or True)
    assert not any(protocols.class_provides(host, role) for role in _STORE_CAPS)
    assert recovery._session_was_rotated_by_compression(host, "s") is False
    recovery._reopen_orphaned_parent(host, "s")
    assert calls == []


@given(chosen=st.sets(st.sampled_from(sorted(_STORE_CAPS.values()))), sid=st.text(min_size=1, max_size=8))
def test_recovery_reads_call_the_store_exactly_when_it_has_the_capability(chosen, sid) -> None:
    calls: list = []
    host = _host_class(chosen, calls)()
    rotated = recovery._session_was_rotated_by_compression(host, sid)
    assert rotated == ("get_session" in chosen)
    recovery._reopen_orphaned_parent(host, sid)
    assert [c[0] for c in calls] == [n for n in ("get_session", "reopen_orphaned_compression_session") if n in chosen]
    assert all(c[1] == (sid,) for c in calls)


class _Compressor:
    def __init__(self, session_db: Any, session_id: str) -> None:
        self._session_db = session_db
        self._session_id = session_id


@given(chosen=st.sets(st.sampled_from(["record_compression_failure_cooldown", "clear_compression_failure_cooldown",
                                       "restore_compression_failure_cooldown_row"])),
       remaining=st.sampled_from([0.0, 30.0]), exact=st.booleans())
def test_cooldown_rollback_reaches_the_store_capability_it_needs(chosen, remaining, exact) -> None:
    import time
    calls: list = []
    compressor = _Compressor(_host_class(chosen, calls)(), "s")
    snapshot = {"_summary_failure_cooldown_until": time.monotonic() + remaining if remaining else 0.0,
                "_last_summary_error": "boom"}
    durable = {"session_exists": True, "cooldown_until": None, "error": None}
    if exact:
        if "restore_compression_failure_cooldown_row" in chosen:
            store._rollback_durable_cooldown(compressor, snapshot, True, durable)
            assert [c[0] for c in calls] == ["restore_compression_failure_cooldown_row"]
            assert calls[0][1] == ("s", durable)
        else:
            with pytest.raises(RuntimeError, match="unavailable"):
                store._rollback_durable_cooldown(compressor, snapshot, True, durable)
            assert calls == []
        return
    store._rollback_durable_cooldown(compressor, snapshot, None, None)
    want = "record_compression_failure_cooldown" if remaining else "clear_compression_failure_cooldown"
    assert [c[0] for c in calls] == ([want] if want in chosen else [])


@given(chosen=st.sets(st.sampled_from(sorted(_DISPLAY_CAPS.values()))), waited=st.floats(0, 1e4))
def test_display_host_gets_the_warning_exactly_when_it_can_show_one(chosen, waited) -> None:
    calls: list = []
    agent = _host_class(chosen | _NOTICE_MEMBERS, calls)()
    for role, member in _DISPLAY_CAPS.items():
        assert isinstance(agent, role) == (member in chosen)
    assert isinstance(agent, protocols.NoticeSink)
    assert isinstance(agent, protocols.DisplayHost) == (chosen == set(_DISPLAY_CAPS.values()))
    assert not isinstance(_host_class(chosen, [])(), protocols.DisplayHost)
    runtime_bridge._warn_commit_overrun(agent, waited, 60.0)
    warned = [c for c in calls if c[0] == "_emit_warning"]
    assert len(warned) == ("_emit_warning" in chosen)
    assert not [c for c in calls if c[0] != "_emit_warning"]


class _Agent:
    def __init__(self, session_id: Any, session_db: Any) -> None:
        self.session_id = session_id
        self._session_db = session_db


class _PreflightAgent(_Agent):
    model = "m"
    provider = "p"
    platform = "cli"
    context_compressor = None
    api_mode = "chat_completions"
    base_url = ""
    api_key = ""
    client = None
    tools = None
    max_tokens = None
    runtime_capabilities = None
    _custom_providers = None


@given(session_id=st.one_of(st.none(), st.just(""), st.text(min_size=1, max_size=6)), bound=st.booleans())
def test_turn_start_recovery_needs_a_bound_session(session_id, bound) -> None:
    calls: list = []
    db = _host_class({"get_session"}, calls)() if bound else None
    agent = _Agent(session_id, db)
    assert isinstance(agent, protocols.SessionBound)
    assert not isinstance(agent, protocols.PreflightHost)
    assert isinstance(_PreflightAgent(session_id, db), protocols.PreflightHost)
    assert recovery.recover_rotated_compression_session(agent) is None
    assert bool(calls) == (bool(session_id) and bound)
    assert recovery.recover_rotated_compression_session(object()) is None


# --- module load ----------------------------------------------------------------------------------------------


def test_protocols_module_loads_only_the_standard_library() -> None:
    code = (
        "import sys, agent.compaction\n"
        "before = set(sys.modules)\n"
        "import agent.compaction.protocols\n"
        "added = sorted(set(sys.modules) - before)\n"
        "own = {'agent.compaction.protocols', 'agent.compaction.config', 'agent.compaction.turn_state'}\n"
        "bad = [n for n in added if n not in own and n.split('.')[0] not in sys.stdlib_module_names]\n"
        "assert not bad, bad\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120,
                            check=False)
    assert result.returncode == 0, result.stderr
