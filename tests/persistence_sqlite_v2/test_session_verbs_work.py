"""Sessions: one test per ledger line this group fixed.

Each test pins the work a session verb no longer does (the statements it runs by registered name, the digests and
decodes it no longer computes, the rows a walk no longer reads again), or, for the wrong-content cause C4, legacy's
answer on a store holding the data shape the cause needs. Each fails on the base tree (``3f0a7265d0c3``) and passes at
the group's head.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import time
from pathlib import Path
from typing import Any

import pytest

import persistence_assembly
from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import (
    NewSession, RecentBrowseQuery, SessionCountQuery, SessionLineageKind, SessionOrder, SessionQuery, SessionWindow,
    TitleSource,
)
from persistence.conversation.usage import TokenCounts, UsageDelta
from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2.conversation import _session_graph, _session_listing, _session_rows, _session_writes
from persistence.sqlite_v2.projections import rollup
from tests.persistence_sqlite_v2.test_stmt_budgets import _traced_connections, measuring, store


def _names(window: Any) -> list[str]:
    by_sql = {st.sql: st.name for st in sql_registry.all_statements()}
    return [by_sql.get(sql, "<unregistered>") for sql, _many in window.statements]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _seed(store: Any, sid: str, n: int, **fields: Any) -> SessionId:
    store.sessions.create(NewSession(SessionId(sid), fields.pop("source", "cli"), **fields))
    if n:
        store.messages.append_batch(SessionId(sid), [NewMessage("user" if k % 2 == 0 else "assistant", f"m{k}")
                                                     for k in range(n)])
    return SessionId(sid)


class _Counter:
    """Wraps a module function and counts the calls whose first argument is not None."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, module: Any, name: str) -> None:
        self.calls: list[Any] = []
        real = getattr(module, name)

        def counted(*args: Any, **kwargs: Any) -> Any:
            if not args or args[0] is not None:
                self.calls.append(args[0] if args else None)
            return real(*args, **kwargs)
        monkeypatch.setattr(module, name, counted)


# ------------------------------------------------------------------ L01 V2C-F19: one digest per body


def test_a_facet_write_digests_each_changed_body_once_and_a_kept_body_never(store: Any,
                                                                                monkeypatch: pytest.MonkeyPatch):
    s = store.sessions
    s.create(NewSession(SessionId("d"), "cli", system_prompt="the prompt " * 50))
    s.update_tool_pin(SessionId("d"), [{"name": "t", "schema": "x" * 500}])
    digests = _Counter(monkeypatch, _session_writes, "text_digest")
    s.patch_model_config(SessionId("d"), {"k": 1})                      # both texts kept
    assert digests.calls == []
    s.update_system_prompt(SessionId("d"), "a new prompt")              # one text changed, one kept
    assert digests.calls == ["a new prompt"]
    digests.calls.clear()
    s.create(NewSession(SessionId("n"), "cli", system_prompt="fresh"))  # a new prefix: one digest per set body
    assert digests.calls == ["fresh"]
    record = s.get(SessionId("d"))
    assert (record.system_prompt, record.model_config, json.loads(record.tool_names)[0]["name"]) == \
        ("a new prompt", {"k": 1}, "t")
    assert record.system_prompt_hash == _sha("a new prompt")


# ------------------------------------------------------------------ L02 V2C-N1: a sidecar config decoded once


def _with_sidecars(store: Any) -> SessionId:
    sid = _seed(store, "sc", 0, model_config={"keep": True})
    store.sessions.patch_model_config(sid, {"_usage_anchor": {"at": 7}, "_context_route": "r"})
    return sid


def _config_decodes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every ``json.loads`` of a text holding the session's own config key (the prefix config or a merge of it)."""
    seen: list[str] = []
    real = json.loads

    def loads(text: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(text, str) and '"keep"' in text:
            seen.append(text)
        return real(text, *args, **kwargs)
    monkeypatch.setattr(json, "loads", loads)
    return seen


def test_a_row_with_sidecars_decodes_its_config_once(store: Any, monkeypatch: pytest.MonkeyPatch):
    sid = _with_sidecars(store)
    decodes = _config_decodes(monkeypatch)
    record = store.sessions.get(sid)
    assert record.model_config == {"keep": True, "_usage_anchor": {"at": 7}, "_context_route": "r"}
    assert not record.model_config_corrupt
    assert len(decodes) == 1, decodes                                   # base: the prefix, then the merged text again
    assert json.loads(record.model_config_json) == record.model_config
    decodes.clear()
    assert store.sessions.get_model_config_value(sid, "_usage_anchor") == {"at": 7}
    assert len(decodes) == 1, decodes


# ------------------------------------------------------------------ L03 V2C-N2: narrow reads under the writer


def test_a_no_change_patch_and_a_title_write_read_no_body(store: Any):
    s = store.sessions
    s.create(NewSession(SessionId("w"), "cli", system_prompt="p" * 9000, model_config={"a": 1}))
    s.update_tool_pin(SessionId("w"), [{"name": "t", "schema": "y" * 9000}])
    with measuring(store) as same:
        s.patch_model_config(SessionId("w"), {"a": 1})
    with measuring(store) as titled:
        s.set_title(SessionId("w"), "A title")
        s.set_auto_title(SessionId("w"), "Ignored", source=TitleSource.LLM)
    for window in (same, titled):
        names = _names(window)
        assert "p1.get.core" not in names and "p1.get.texts" not in names and "p1.get.facts" in names, names
    with measuring(store) as changed:                                   # a change reads the kept texts by hash
        s.patch_model_config(SessionId("w"), {"a": 2})
    names = _names(changed)
    assert "p1.get.core" not in names and names.count("p1.get.texts") == 1, names
    record = s.get(SessionId("w"))
    assert (record.system_prompt, record.model_config, record.title) == ("p" * 9000, {"a": 2}, "A title")
    assert json.loads(record.tool_names)[0]["schema"] == "y" * 9000


# ------------------------------------------------------------------ L05 V2C-F20 and L08 V2C-C5: create


def test_create_checks_existence_on_the_narrow_row_and_still_fills_an_existing_one(store: Any):
    s = store.sessions
    with measuring(store) as window:
        s.create(NewSession(SessionId("c"), "cli", model="m1"))
    assert "p1.get.core" not in _names(window), _names(window)
    with measuring(store) as again:                                     # an existing id: unset facets fill
        s.create(NewSession(SessionId("c"), "telegram", system_prompt="late", cwd="/w"))
    assert "p1.get.core" not in _names(again), _names(again)
    s.update_system_prompt(SessionId("c"), "kept")
    s.create(NewSession(SessionId("c"), "cli", system_prompt="ignored", model="m2"))
    record = s.get(SessionId("c"))
    assert (record.system_prompt, record.cwd, record.model) == ("kept", "/w", "m1")


def test_create_exclusive_reads_a_new_ids_wide_row_once_after_its_insert(store: Any):
    s = store.sessions
    with measuring(store) as window:
        record = s.create_exclusive(SessionId("x"), source="cli", system_prompt="sp", model_config={"k": 1},
                                    title="Exclusive")
    names = _names(window)
    assert names.count("p1.get.core") == 2, names                       # base: four (the first finds no row)
    with measuring(store) as collision:
        with pytest.raises(Exception, match="exist"):
            s.create_exclusive(SessionId("x"), source="cli")
    assert _names(collision) == ["p1.get.core"], _names(collision)       # the writer holds one read, as at the base
    assert record == s.get(SessionId("x"))
    assert (record.title, record.system_prompt, record.created_source, record.profile_name) == \
        ("Exclusive", "sp", None, None)


# ------------------------------------------------------------------ L12 V2C-N3 and L42 V2C-C6: narrow reads for ids


def test_a_list_row_reads_no_text(store: Any):
    _seed(store, "lr", 3, system_prompt="q" * 5000, model="m")
    with measuring(store) as window:
        row = store.sessions.list_row(SessionId("lr"))
    assert "p1.get.core" not in _names(window) and "p1.get.facts" in _names(window)
    assert (row.message_count, row.model, row.source) == (3, "m", "cli")


def test_resolve_by_title_reads_the_narrow_row(store: Any):
    s = store.sessions
    _seed(store, "t1", 0, system_prompt="z" * 3000)
    s.set_title(SessionId("t1"), "Plan")
    with measuring(store) as window:
        assert s.resolve_by_title("Plan") == "t1"
    assert "p1.get.core" not in _names(window)
    with measuring(store) as wide:
        assert s.get_by_title("Plan").system_prompt == "z" * 3000          # the contract's record: the wide read
    assert "p1.get.core" in _names(wide)


# ------------------------------------------------------------------ L40 V2C-C1: the usage group alone


def test_the_usage_group_reads_no_log_tail_and_no_walk(store: Any):
    sid = _seed(store, "u", 8)
    rollup.fold_now(store.holder())
    store.messages.compact(sid, [NewMessage("user", "summary"), NewMessage("assistant", "tail")])   # retracting tail
    store.usage.queue_usage(sid, UsageDelta(tokens=TokenCounts(input_tokens=5, output_tokens=2), api_call_count=1,
                                            estimated_cost_usd=0.5, source="cli"))
    record = store.sessions.get(sid)
    with measuring(store) as usage:
        got = (record.input_tokens, record.output_tokens, record.api_call_count, record.estimated_cost_usd)
    names = _names(usage)
    assert not {"p3.totals", "p3.retract.edits", "p3.walk", "p3.counts"} & set(names), names
    with store.holder().read(snapshot=True) as conn:
        totals = rollup.read_session_totals(conn, str(sid))
    assert got == (totals.input_tokens, totals.output_tokens, totals.api_call_count, totals.estimated_cost_usd)
    assert (record.message_count, record.billing_provider) == (totals.message_count, totals.billing_provider)


# ------------------------------------------------------------------ L41 V2C-C2 and L46 V2C-F09: listings read no body


def test_a_listing_reads_no_prompt_or_tools_body_and_hashes_none(store: Any, monkeypatch: pytest.MonkeyPatch):
    s = store.sessions
    for n in range(4):
        s.create(NewSession(SessionId(f"l{n}"), "cli", system_prompt=f"prompt {n} " + "p" * 3000))
        s.update_tool_pin(SessionId(f"l{n}"), [{"name": f"tool-{n}", "schema": "x" * 3000}])
    digests = _Counter(monkeypatch, _session_rows, "text_digest")
    with measuring(store) as listing:
        entries = s.list_sessions(SessionQuery(), SessionWindow(limit=10))
    assert not any("prefix_prompts" in sql or "prefix_tools" in sql for sql, _ in listing.statements)
    with measuring(store) as hashed:
        hashes = {str(e.session.session_id): (e.session.system_prompt_hash, e.session.tool_names) for e in entries}
    assert _names(hashed) == [] and digests.calls == []
    for sid, (prompt_hash, tools_hash) in hashes.items():
        full = s.get(SessionId(sid))
        assert prompt_hash == _sha(full.system_prompt) and tools_hash == _sha(full.tool_names)
    with measuring(store) as prompts:                                   # every listed prompt in one read, on demand
        texts = {str(e.session.session_id): e.session.system_prompt for e in entries}
    assert _names(prompts) == ["sessions.rows.prompts"]
    assert texts == {f"l{n}": f"prompt {n} " + "p" * 3000 for n in range(4)}
    assert s.summary(SessionId("l2")).session.system_prompt == texts["l2"]
    assert s.summary(SessionId("l2"), compact_rows=True).session.system_prompt is None


def test_a_projected_root_carries_its_tips_prompt_and_hash(store: Any):
    s = store.sessions
    s.create(NewSession(SessionId("root"), "cli", system_prompt="root prompt"))
    s.end(SessionId("root"), "compression")
    s.create(NewSession(SessionId("tip"), "cli", system_prompt="tip prompt", parent_session_id=SessionId("root")))
    (entry,) = [e for e in s.list_sessions(SessionQuery(), SessionWindow(limit=10)) if e.lineage_root_id == "root"]
    assert (entry.session.system_prompt, entry.session.system_prompt_hash) == ("tip prompt", _sha("tip prompt"))


# ------------------------------------------------------------------ L52 V2C-L1: the activity walk bounded in SQL


def test_excluded_sources_are_dropped_in_the_activity_walk(store: Any):
    s = store.sessions
    base = time.time()
    for n in range(10):
        _seed(store, f"keep{n}", 0)
        s.touch_activity(SessionId(f"keep{n}"), base - 1000 + n)
    for n in range(300):                                                # newer, excluded sessions
        _seed(store, f"tool{n:03d}", 0, source="tool")
        s.touch_activity(SessionId(f"tool{n:03d}"), base + n)
    with measuring(store) as window:
        found = s.list_recent_sessions(RecentBrowseQuery(limit=5, exclude_sources=("tool",), candidate_limit=8))
    assert _names(window).count("sessions.activity_nodes") == 1, _names(window)   # base: a walk that grows
    assert [e.session_id for e in found] == [f"keep{n}" for n in (9, 8, 7, 6, 5)]


# ------------------------------------------------------------------ L53 V2C-L2: a later batch reads on, not again


def test_a_later_batch_continues_below_the_first(store: Any, monkeypatch: pytest.MonkeyPatch):
    s = store.sessions
    base = time.time()
    for n in range(60):
        _seed(store, f"s{n:02d}", 0)
        s.touch_activity(SessionId(f"s{n:02d}"), base - 10_000 + n * 10)
        if n < 3:
            s.set_title(SessionId(f"s{n:02d}"), f"needle {n}")
    batches: list[list[str]] = []
    real = _session_listing.bounded_nodes

    def recorded(*args: Any, **kwargs: Any) -> Any:
        found = real(*args, **kwargs)
        batches.append([n.id for n in found])
        return found
    monkeypatch.setattr(_session_listing, "bounded_nodes", recorded)
    entries = s.list_sessions(SessionQuery(order=SessionOrder.LAST_ACTIVE, search_text="needle"), SessionWindow(limit=8))
    assert sorted(e.session.session_id for e in entries) == ["s00", "s01", "s02"]
    assert len(batches) >= 2
    for earlier, later in itertools.pairwise(batches):                    # base: the later batch starts from the top
        assert not set(earlier) & set(later), (earlier, later)
    by_start = s.list_sessions(SessionQuery(search_text=None), SessionWindow(limit=50))
    assert [e.session.session_id for e in by_start] == [f"s{n:02d}" for n in range(59, 9, -1)]


# ------------------------------------------------------------------ O02: count_sessions in SQL, legacy's answer


def _old_count(store: Any, query: SessionCountQuery) -> int:
    """The base tree's count: every node of the catalog, matched in Python."""
    with store.holder().read() as conn:
        graph = _session_graph.Graph(conn, min_messages=query.min_message_count)
        superseded = _session_listing._local_lineages(conn, graph)[0] if query.exclude_children else set()
    return sum(1 for n in graph.values()
               if n.id not in superseded and _session_listing._matches(graph, n, query, query.exclude_children))


def _count_store(store: Any) -> None:
    s = store.sessions
    s.create(NewSession(SessionId("r1"), "cli", cwd="/Work/Repo/a"))
    s.create(NewSession(SessionId("r2"), "telegram", session_key="agent:main:telegram:dm:1", cwd="/work/repo"))
    s.create(NewSession(SessionId("r3"), "local", cwd="C:\\work\\repo"))
    s.create(NewSession(SessionId("tl"), "tool", parent_session_id=SessionId("r1")))
    s.create(NewSession(SessionId("br"), "cli", parent_session_id=SessionId("r1"), lineage_kind=SessionLineageKind.BRANCH))
    s.create(NewSession(SessionId("dg"), "cli", parent_session_id=SessionId("r1"),
                        lineage_kind=SessionLineageKind.DELEGATE))
    s.create(NewSession(SessionId("cont"), "cli", parent_session_id=SessionId("r1")))  # a plain child: not listable
    s.end(SessionId("r2"), "session_reset")
    s.create(NewSession(SessionId("rs"), "telegram", session_key="agent:main:telegram:dm:1",
                        parent_session_id=SessionId("r2")))                 # a legacy reset child: same key
    s.create(NewSession(SessionId("rk"), "telegram", session_key="agent:main:telegram:dm:2",
                        parent_session_id=SessionId("r2")))                 # another key: not listable
    s.end(SessionId("r3"), "branched")
    s.create(NewSession(SessionId("lb"), "local", parent_session_id=SessionId("r3")))   # started after the end
    s.patch_model_config(SessionId("cont"), {"_delegate_from": None, "other": [1, 2]})
    s.patch_model_config(SessionId("r1"), {"_branched_from": None})
    s.set_archived(SessionId("r3"), True)


@pytest.mark.parametrize("query", [
    SessionCountQuery(),
    SessionCountQuery(exclude_children=True),
    SessionCountQuery(exclude_children=True, include_subagents=True),
    SessionCountQuery(exclude_children=True, include_archived=True),
    SessionCountQuery(archived_only=True),
    SessionCountQuery(include_archived=True, sources=("cli", "local"), local_created_sources=("local",)),
    SessionCountQuery(include_archived=True, sources=("telegram",), exclude_sources=("cli",)),
    SessionCountQuery(include_archived=True, exclude_sources=("tool", "telegram")),
    SessionCountQuery(include_archived=True, cwd_prefix="/work/repo/"),
    SessionCountQuery(include_archived=True, cwd_prefix="c:\\WORK"),
    SessionCountQuery(include_archived=True, exclude_children=True, sources=()),
])
def test_count_sessions_counts_in_sql_with_the_base_answer(store: Any, query: SessionCountQuery):
    _count_store(store)
    expected = _old_count(store, query)
    with measuring(store) as window:
        assert store.sessions.count_sessions(query) == expected
    names = _names(window)
    if query != SessionCountQuery():                                    # the default filter reads the rollup's count
        assert "sessions.catalog" not in names and "sessions.count" in names, names


def test_count_sessions_decodes_no_config(store: Any, monkeypatch: pytest.MonkeyPatch):
    _count_store(store)
    decodes = _Counter(monkeypatch, _session_graph, "parse_model_config")
    store.sessions.count_sessions(SessionCountQuery(exclude_children=True))
    assert decodes.calls == []                                          # base: one per session


# ------------------------------------------------------------------ C4: the skill session's picker preview


_BODY = "Follow these steps carefully.\n" + "\n".join(f"Step {k}: do the thing number {k} with care." for k in range(90))


def _skill_turn() -> str:
    return ('[IMPORTANT: The user has invoked the "work" skill, indicating they want you to follow its instructions. '
            "The full skill content is loaded below.]\n\n" + _BODY + "\n\n"
            "The user has provided the following instruction alongside the skill invocation: fix the title leak"
            "\n\n[Runtime note: none]")


def _preview(home: Path, provider: str) -> str:
    home.mkdir()
    (home / "config.yaml").write_text(f"persistence:\n  provider: {provider}\n", encoding="utf-8")
    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True) as p:
        p.sessions.create(NewSession(SessionId("skill"), "cli"))
        p.messages.append_batch(SessionId("skill"), [NewMessage("user", _skill_turn()), NewMessage("assistant", "ok")])
        (entry,) = p.sessions.list_sessions(SessionQuery(), SessionWindow(limit=5))
        assert p.sessions.previews_for([SessionId("skill")]) == {"skill": entry.preview}
        return entry.preview


def test_a_long_skill_turns_preview_is_legacys(tmp_path: Path):
    assert len(_skill_turn()) > 800                                     # the shape: a skill turn past two windows
    legacy = _preview(tmp_path / "legacy", "sqlite")
    assert legacy.startswith("/work — fix the title leak")              # legacy names the skill and the instruction
    assert _preview(tmp_path / "v2", "sqlite-v2") == legacy             # base: a fragment of the first 200 characters


def _recorded_batches(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    batches: list[list[str]] = []
    real = _session_listing.bounded_nodes

    def recorded(*args: Any, **kwargs: Any) -> Any:
        found = real(*args, **kwargs)
        batches.append([n.id for n in found])
        return found
    monkeypatch.setattr(_session_listing, "bounded_nodes", recorded)
    return batches


def test_tied_keys_are_read_once(store: Any, monkeypatch: pytest.MonkeyPatch):
    """A recency walk continues by (key, id), so a batch of tied keys is not read again."""
    s = store.sessions
    at = time.time() - 50
    for n in range(60):
        _seed(store, f"t{n:02d}", 0)
        s.touch_activity(SessionId(f"t{n:02d}"), at)
    batches = _recorded_batches(monkeypatch)
    assert s.list_sessions(SessionQuery(order=SessionOrder.LAST_ACTIVE, search_text="absent"),
                           SessionWindow(limit=8)) == ()
    assert len(batches) >= 2 and not set(batches[0]) & set(batches[1]), batches
    assert sorted(i for b in batches for i in b) == [f"t{n:02d}" for n in range(60)]


def test_a_continuation_after_a_fold_still_reaches_the_oldest_match(store: Any, monkeypatch: pytest.MonkeyPatch):
    """Rows the tail lifts above the floor do not take the rollup walk's slots, so a short batch is the
    end of the store and the oldest match is still found."""
    s = store.sessions
    base = time.time() - 10_000
    for n in range(80):
        _seed(store, f"f{n:02d}", 0)
        s.touch_activity(SessionId(f"f{n:02d}"), base + n * 10)
    s.set_title(SessionId("f00"), "needle")
    rollup.fold_now(store.holder())
    for n in range(64, 80):
        s.touch_activity(SessionId(f"f{n:02d}"), base + 5_000 + n)
    batches = _recorded_batches(monkeypatch)
    entries = s.list_sessions(SessionQuery(order=SessionOrder.LAST_ACTIVE, search_text="needle"), SessionWindow(limit=8))
    assert [e.session.session_id for e in entries] == ["f00"]
    for earlier, later in itertools.pairwise(batches):
        assert not set(earlier) & set(later), (earlier, later)


def test_an_ordinary_spilled_turn_is_classified_by_its_inline_body():
    """The scaffold test reads the inline body; only the excerpt of a scaffold reads a spilled whole."""
    sql = _session_listing._PREVIEWS
    assert "p.body LIKE" in sql and "py.data AS TEXT) END, p.body) LIKE" not in sql
