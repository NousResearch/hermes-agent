# health: allow FILE_LINES -- one mandated suite replaces 13 whole legacy mock files (net-negative lines); its four sections share fixtures
"""Zero-mock Hypothesis properties replacing the D6A compaction legacy mock test files.

One module, four sections, each replacing whole legacy files (the section comments list them and name every
stand-in). Every example drives shipped code: real ``AIAgent`` / ``ContextCompressor`` / ``PreparedCompaction``
objects, the real SQLite store opened with ``open_persistence`` inside a per-example ``TemporaryDirectory``, and
the real transcript readers. The model provider is the loopback ``FakeLLMServer`` routed through the isolated
``HERMES_HOME``. No ``unittest.mock``; no production callable is replaced. The few process-state seams (a pinned
stdlib wall clock for exact lease expiry, a shortened Relay scope timeout, the Relay stall latch reset) are named
in their sections and restored after each block.

Slow loopback properties run with shrinking off (``phases`` without ``shrink``) and small example counts so the
module stays well inside the per-file runner budget; every reachable branch cell is pinned with ``parametrize``
or ``@example`` under the repo's derandomized profile.

Sections:

* g1 -- archive-once, in-flight restatement display, terminal activity stamps, Relay compaction marks.
* g2 -- manual ``/compress`` and its feedback, post-compaction hooks, aux fallback route, compression lease
  boundary (reference and SQLite backends), attempt lifecycle.
* g3 -- in-place compaction rotation state and persistence.
* g4 -- SQLite compaction text carry, ``include_compacted`` display reads, settled-result compaction.
"""

from __future__ import annotations

import contextlib
import copy
import io
import itertools
import json
import math
import os
import sqlite3
import tempfile
import threading
import time
import tracemalloc
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from hypothesis import assume, example, given, HealthCheck, Phase, settings, strategies as st
from hypothesis.stateful import (
    initialize,
    invariant,
    precondition,
    rule,
    RuleBasedStateMachine,
    run_state_machine_as_test,
)

import hermes_scope
from agent import relay_runtime
from agent.agent_runtime_helpers import note_turn_persisted, note_turn_start
from agent.compaction.context_compressor import (
    COMPRESSED_SUMMARY_METADATA_KEY,
    HISTORICAL_TASK_HEADING,
    _INFLIGHT_TASK_REPLAY_HEADER,
    _HandoffScan,
    ContextCompressor,
    pin_summary_route,
)
from agent.compaction.conversation_compression import (
    _ensure_compressed_has_user_turn,
    compress_context,
    compression_blocked_transiently,
    CompressionCommitFence,
    run_compress_context_with_progress_timeout,
)
from agent.compaction.modes import prepared as prepared_mode
from agent.compaction.modes.manual import compress_now, parse_compress_args
from agent.compaction.modes.prepared import maybe_prepare, PreparedCompaction
from agent.compaction.persistence.locks import _CompressionActivityHeartbeat
from agent.compaction.transcript_anchors import conversation_history_after_compression
from agent.compaction.turn.runtime_bridge import _report_compression_timeout
from agent.compaction.ui import display as compaction_display
from agent.compaction.ui.display import engine_outcome, summarize_manual_compression
from agent.context_engine import ContextEngine
from agent.message_metadata import DB_ROW_SNAPSHOT
from agent.prompt_builder import STEER_DISPLAY_KIND, STEER_MARKER_CLOSE, STEER_MARKER_OPEN
from agent.session_activity import ActivityProvenance
from gateway.run import _stamp_hygiene_compression_provenance
from gateway.session_results import admission_result, retain_result
from hermes_cli.cli_agent_setup_mixin import _collect_resume_entries
from hermes_cli.web_routers.sessions import _project_for_display
from persistence.authority.vocabulary import RETRY_HORIZON_S
from persistence.conversation.messages import (
    ConversationRequest,
    HeldCoverage,
    NewMessage,
    TranscriptRead,
    TranscriptView,
)
from persistence.conversation.sessions import NewSession
from persistence.core import io_guard
from persistence.core.errors import PermanentStoreError
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.authority._admission_store import admit_session_input, claim_session_input
from persistence.sqlite.authority._mutation import mutate_runtime_session
from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
from persistence.sqlite.conversation._store.compression import publish_compression_child
from persistence.sqlite.conversation._store.messages import (
    append_message,
    append_messages_batch,
    archive_and_compact,
    display_message_count,
    get_messages,
    get_messages_as_conversation,
    get_resume_conversations,
    rewind_to_message,
    set_message_reaction,
)
from persistence.sqlite.conversation._store.sessions import (
    create_session,
    get_session,
    list_sessions_rich,
    session_unread,
)
from persistence.sqlite.conversation._store.terminal import RESULT_PREFIX
from persistence.sqlite.conversation._store.timeline import get_session_timeline
from persistence.sqlite.conversation._store.transcript_paging import get_messages_page
from persistence.sqlite.housekeeping import _settled_results
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from session_rules.turns import (
    MODEL_ONLY_DISPLAY_METADATA_KEY,
    SUMMARY_PREFIX,
    _DB_PERSISTED_MARKER,
    _MERGED_PRIOR_CONTEXT_HEADER,
    _MERGED_SUMMARY_DELIMITER,
    _SUMMARY_END_MARKER,
    is_compaction_summary_message,
)
from tests.fakes.fake_llm_provider import Error, FakeLLMServer, Hang, Text, ToolCall, write_hermes_home
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import conversation, session_row, transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.results import (
    ARCHIVE_LIST_HEADING,
    ARCHIVE_POINTER_SEP,
    cleanup_spillover_cache,
    has_archive_pointer,
    pruned_archive_refs,
    strip_archive_list,
)
from tools.todo_tool import TODO_INJECTION_HEADER
from tui_gateway import server as tui_server


@pytest.fixture(scope="module")
def llm() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


@pytest.fixture(autouse=True)
def _route_home_to_loopback(llm: FakeLLMServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The isolated ``HERMES_HOME`` config routes the main model (and auto auxiliary) to the loopback."""
    write_hermes_home(Path(os.environ["HERMES_HOME"]), llm.base_url)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))



# =================================================================================================================
# Section g1
#
# g1: zero-mock Hypothesis properties for four compaction contracts.
#
# Replaces ``tests/agent/test_compaction_archive_once.py``, ``test_compaction_inflight_restatement_display.py``,
# ``test_compression_terminal_activity_persist.py`` and ``test_relay_compaction.py``. Every case drives shipped
# code: a real ``ContextCompressor`` / ``AIAgent`` / ``PreparedCompaction``, the real SQLite store from
# ``open_persistence`` in a per-example ``TemporaryDirectory``, the real transcript readers every surface uses,
# and the real NeMo Relay binding writing ATOF events to a file sink.
#
# Stand-ins, each at a process or network boundary, none inside a decision under test:
#
# * ``FakeLLMServer`` (``tests/fakes/fake_llm_provider.py``) is the model provider on 127.0.0.1. The isolated
#   home's ``config.yaml`` routes the main model and the auxiliary summarizer to it, so summaries, tool calls and
#   usage counts arrive over HTTP through the real client stack. Its responders are what a model may say.
# * A wedged Relay pipeline is produced for real: every worker of the shared scope-op executor is parked on an
#   event before a mark is published (``SCOPE_OP_TIMEOUT`` is shortened, a module setting, not a patched call).
# * Busy summary slots are produced for real by holding ``prepared_mode._slots`` (the process semaphore) before the
#   prepared pass is asked to start.
# * A host compression timeout is produced for real: the summarizer never answers (``Hang``) and the home's
#   ``compression.context_hard_ceiling_seconds`` ends the wait in about a second.
#
# Process state touched outside a production call, each restored after its block: ``relay_runtime.SCOPE_OP_TIMEOUT``
# is shortened for the stall property only (the 10 s default would dominate the run), and the display module's
# process-wide stall breaker is reset around every Relay example (it latches by design and has no reset API).
#
# Group tag ``g1``: every module-level private name is ``_g1_``/``G1`` prefixed and every test is ``test_g1_``.
#
# Contracts (one section each):
#
# 1. Archive once (A): planning and a refused or completed prepared pass write no archive; the splicing
#    compaction archives each dropped tool result once; the committed summary names every archive whatever the
#    model wrote, and the retention sweep keeps them; a stored handoff keeps its own list while an unstored one
#    carries it; a home with spaces archives only originals; an archive pointer is one rooted line; the stripper
#    removes only generated list blocks; an unstored handoff in the protected head keeps its archives listed.
# 2. Restatement display (B): a request compaction restates after the summary (standalone row, carrier, parts,
#    indented, steer, merged prior) shows once, as typed, on every transcript surface; steers typed after a
#    mid-turn compaction keep their own words; ``submission_id`` survives repeated compactions; an untitled chat
#    is previewed by the request as typed.
# 3. Terminal activity (C): every terminal compression stamp (host timeout, cooldown block, gateway hygiene) lands
#    durably inside the open heartbeat persist window; hygiene and background (``cache_expiry`` / ``idle`` outside
#    a turn) compactions never bump durable recency, ordering or unread; foreground and in-turn idle ones do; a
#    background host timeout updates only in-memory provenance.
# 4. Relay marks (D): a mark lands under the session's live turn, else its session scope, else the turn the agent
#    started in; never under another session's turn, never from an uninstrumented (forked) turn, never without a
#    live scope; one stall trips a breaker; every in-place compaction of one turn is marked on that turn.
# =================================================================================================================


G1Row = dict[str, Any]

# Each example builds real agents, stores and Relay hosts, so a shrink pass would replay hundreds of them past
# the per-file timeout; a failure reports the first falsifying example unshrunk instead.
_g1_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_g1_HEAVY = settings(max_examples=1, deadline=None, phases=_g1_PHASES,
                  suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
_g1_MEDIUM = settings(max_examples=2, deadline=None, phases=_g1_PHASES,
                   suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
_g1_LIGHT = settings(max_examples=8, deadline=None, suppress_health_check=[HealthCheck.too_slow])

_g1_NO_POINTER_SUMMARY = "## Goal\nRead the files.\n## Progress\nRead them all."
_g1_COMPRESSION_SUMMARY = "## Goal\nNumbered steps.\n## Progress\nEarly ones done."


# -- shared infrastructure ---------------------------------------------------------------------------------------


def _g1_aux_summary(text: str = _g1_COMPRESSION_SUMMARY):
    """What the auxiliary model answers: ``text`` for a compaction summary, a short title for a title request."""
    def respond(request: dict[str, Any]) -> Text:
        system = str((request.get("messages") or [{}])[0].get("content", ""))
        return Text("Title" if "title" in system.lower() and "summar" not in system.lower() else text)

    return respond


@contextlib.contextmanager
def _g1_env(**values: str | None) -> Iterator[None]:
    saved = {key: os.environ.get(key) for key in values}
    try:
        for key, value in values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextlib.contextmanager
def _g1_home(llm: FakeLLMServer, *, folder: str = "home", extra_config: str = "", user_home: str | None = None,
          aux: Any = None) -> Iterator[Path]:
    """A fresh Hermes home routed to the loopback, bound for this example only (env + scope state)."""
    llm.reset(aux=aux or _g1_aux_summary())
    with tempfile.TemporaryDirectory(prefix="g1-", ignore_cleanup_errors=True) as tmp:
        home = Path(tmp) / folder
        write_hermes_home(home, llm.base_url, extra_config=extra_config)
        env = {"HERMES_HOME": str(home), "TERMINAL_ENV": "local", "OPENAI_API_KEY": "sk-fake-e2e"}
        if user_home is not None:
            env["HOME"] = str(Path(tmp) / user_home)
        token = hermes_scope.push_state(home=str(home))
        try:
            with _g1_env(**env):
                yield home
        finally:
            hermes_scope.pop_state(token)


def _g1_store(home: Path):

    return open_persistence(profile_scope(home=home), eager=True)


def _g1_agent(llm: FakeLLMServer, store: Any, session_id: str, **kwargs: Any):
    """A real ``AIAgent`` on the loopback provider, persisting to ``store`` as ``session_id``."""
    agent = AIAgent(base_url=llm.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, persistence=store,
                    session_id=session_id, **{"enabled_toolsets": ["todo"], **kwargs})
    agent.tool_delay, agent.save_trajectories = 0, False
    return agent


# =================================================================================================================
# 1. Archive once (A)
# =================================================================================================================


def _g1_compressor(*, first: int = 2, last: int = 4, session_id: str = "s1"):

    c = ContextCompressor(model="fake-model", quiet_mode=True, protect_first_n=first, protect_last_n=last,
                          config_context_length=200_000)
    c._session_id = session_id
    return c


def _g1_reads(n: int, chars: int, prefix: str = "") -> list[G1Row]:
    rows: list[G1Row] = []
    for i in range(n):
        cid = f"{prefix}call_{i}"
        rows += [{"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {
                     "name": "read_file", "arguments": json.dumps({"path": f"{prefix}f{i}.py"})}}]},
                 {"role": "tool", "tool_call_id": cid, "content": f"{prefix}line {i}\n" + chr(65 + i % 26) * chars}]
    return rows


def _g1_tool_transcript(n: int, chars: int) -> list[G1Row]:
    return [{"role": "system", "content": "sys"}, {"role": "user", "content": "read them"}, *_g1_reads(n, chars),
            {"role": "assistant", "content": "all read"}, {"role": "user", "content": "now summarize"}]


def _g1_next_batch(rnd: int, n: int, chars: int) -> list[G1Row]:
    return [*_g1_reads(n, chars, prefix=f"b{rnd}_"), {"role": "assistant", "content": f"batch {rnd} read"},
            {"role": "user", "content": f"go on {rnd}"}]


def _g1_archived(home: Path) -> list[Path]:
    d = home / "cache" / "pruned"
    return sorted(d.iterdir()) if d.exists() else []


def _g1_summary_rows(rows: list[G1Row]) -> list[G1Row]:

    return [m for m in rows if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]


@contextlib.contextmanager
def _g1_busy_summary_slots() -> Iterator[None]:
    """Every prepared-summary slot held by another pass, for real."""
    held = 0
    while prepared_mode._slots.acquire(blocking=False):
        held += 1
    try:
        yield
    finally:
        for _ in range(held):
            prepared_mode._slots.release()


_g1_TRANSCRIPT_SHAPES = st.tuples(st.sampled_from((14, 16, 18)), st.sampled_from((8_000, 12_000)))


@_g1_HEAVY
@given(shape=_g1_TRANSCRIPT_SHAPES, plans=st.sampled_from((1, 2, 3)))
def test_g1_only_the_splice_archives_each_result_once_and_its_summary_names_every_archive(llm, shape, plans):
    """Planning and a refused or completed prepared pass write nothing; the compaction that splices archives
    each dropped result once; the committed summary names every archive though the model named none; the
    retention sweep keeps them once the rows are stored."""
    msgs = _g1_tool_transcript(*shape)
    with _g1_home(llm, aux=_g1_aux_summary(_g1_NO_POINTER_SUMMARY)) as home:
        c = _g1_compressor()
        for _ in range(plans):  # every tool batch plans; none of them is admitted work
            c._plan_compaction_window(msgs)
        assert _g1_archived(home) == []

        store = _g1_store(home)
        try:
            seed_session(store, "s1", "cli")
            agent = _g1_agent(llm, store, "s1")
            agent.context_compressor = c
            c.prepared_compaction = PreparedCompaction()
            c.last_prompt_tokens = c.threshold_tokens - 1
            with _g1_busy_summary_slots():
                assert maybe_prepare(agent, msgs, origin="tool-batch") is None
            assert _g1_archived(home) == [] and c.prepared_compaction._entry is None

            thread = maybe_prepare(agent, msgs, origin="tool-batch")
            assert thread is not None
            thread.join(30.0)
            assert c.prepared_compaction._entry is not None and _g1_archived(home) == []

            compressed = c.compress(msgs, current_tokens=c.threshold_tokens + 1)
            files = _g1_archived(home)
            bodies = [f.read_bytes() for f in files]
            assert bodies and len(bodies) == len(set(bodies))  # no tool result was written twice

            (summary_row,) = _g1_summary_rows(compressed)
            assert "Archived tool output" in summary_row["content"]
            committed = "\n".join(str(m.get("content")) for m in compressed)
            assert all(f"cache/pruned/{f.name}" in committed for f in files)

            seed_messages(store, "s1", *(m for m in compressed if m.get("role") != "system"))
        finally:
            store.close()
        for f in files:
            os.utime(f, (1_000_000_000, 1_000_000_000))
        assert cleanup_spillover_cache(max_age_hours=1) == 0
        assert _g1_archived(home) == files


@pytest.mark.parametrize("stored", [True, False])
@_g1_HEAVY
@given(rounds=st.sampled_from((2, 3)), shape=st.tuples(st.sampled_from((8, 10)), st.just(12_000)))
def test_g1_a_stored_handoff_keeps_its_own_archive_list_and_an_unstored_one_carries_it(llm, stored, rounds, shape):
    """A stored handoff's list stays on its state.db row, so the next summary does not repeat it; with no store
    the old summary is the list's only copy, so its paths carry forward. The summarizer reads the previous
    summary's words but never its list."""
    msgs = _g1_tool_transcript(*shape)
    previous: set[str] = set()
    with _g1_home(llm, aux=_g1_aux_summary(_g1_NO_POINTER_SUMMARY)):
        for rnd in range(rounds):
            c = _g1_compressor()  # a fresh process per round: the prior summary comes only from the handoff row
            seen = len(llm.aux_requests())
            msgs = c.compress(msgs, current_tokens=c.threshold_tokens + 1)
            requests = [json.dumps(r.get("messages"), ensure_ascii=False) for r in llm.aux_requests()[seen:]]
            assert requests, rnd
            assert all(ARCHIVE_LIST_HEADING not in r for r in requests), rnd
            assert rnd == 0 or any("Read them all." in r for r in requests), rnd
            (summary_row,) = _g1_summary_rows(msgs)
            listed = pruned_archive_refs([summary_row])
            assert listed, rnd
            assert (not listed & previous) if stored else (previous <= listed), rnd
            previous = listed
            if stored:
                summary_row[_DB_PERSISTED_MARKER] = True  # what the commit stamps on the live handoff
            msgs = msgs + _g1_next_batch(rnd + 1, *shape)


# Word-built text: a drawn alphabet makes Hypothesis filter every string constant in the loaded modules per draw.
_g1_WORD = st.sampled_from(("a", "bc", "def", "x", "my", "App", "Data", "Support", "Z"))
_g1_SPACED_FOLDER = st.lists(st.lists(_g1_WORD, min_size=1, max_size=2).map(" ".join), min_size=1, max_size=2).map(
    lambda parts: "/".join(p + " x" for p in parts))


@example(folder="user/my home")
@settings(_g1_HEAVY, max_examples=1)
@given(folder=st.one_of(st.sampled_from(("user/my home", "Application Support/Hermes")), _g1_SPACED_FOLDER))
def test_g1_a_home_with_spaces_archives_only_originals_and_keeps_each_one_named(llm, folder):
    """A stub naming ``~/my home/cache/pruned/...`` reads as already archived: archiving the stub instead left the
    original named by no message, and the retention sweep then deleted it under a live session."""
    with _g1_home(llm, folder=folder, user_home="user", aux=_g1_aux_summary(_g1_NO_POINTER_SUMMARY)) as home:
        msgs, originals = _g1_tool_transcript(10, 12_000), set()
        for rnd in range(2):
            originals |= {m["content"] for m in msgs if m.get("role") == "tool" and "full result: " not in m["content"]}
            c = _g1_compressor()
            msgs = c.compress(msgs, current_tokens=c.threshold_tokens + 1)
            files = _g1_archived(home)
            assert files and {f.read_text() for f in files} <= originals, rnd
            assert {f"cache/pruned/{f.name}" for f in files} == pruned_archive_refs(msgs), rnd
            msgs = msgs + _g1_next_batch(rnd + 1, 10, 12_000)


@pytest.mark.parametrize(("backend", "quote"), [
    ("ssh", "old"), ("daytona", "suffix"), ("ssh", "current"), ("docker", "old"), ("docker", "drive"),
])
def test_g1_summary_names_the_archive_on_the_current_backend(llm, backend, quote):
    from tools.results import write_pruned_original

    # A previous local path can end with the entire Docker mount path.
    with _g1_home(llm, folder="root/.hermes") as home:
        with _g1_env(TERMINAL_ENV="local" if backend == "docker" else "docker"):
            host, old = write_pruned_original("original body", "s1", "terminal", "call")
        ref = Path(host).relative_to(home).as_posix()
        current = ("/root/.hermes/" if backend == "docker" else "~/.hermes/") + ref
        quoted = {"old": old, "suffix": ref, "current": current, "drive": "C:" + current}[quote]
        c = _g1_compressor()
        rows = [{"role": "user", "content": "read it"}, {"role": "assistant", "content": old},
                {"role": "user", "content": "continue"}]
        scan = _HandoffScan(turns_to_summarize=[], summary_indices=set(), tail_start=2,
                            previous_summary_before=None, has_user_turn_before=True)
        with _g1_env(TERMINAL_ENV=backend):
            out = c._assemble_with_archive_list(rows, 1, 2, scan, c._with_summary_prefix(f"See {quoted}"))
        summary, = _g1_summary_rows(out)
        assert f"See {quoted}" in summary["content"]
        assert summary["content"].splitlines().count(f"- {current}") == (0 if quote == "current" else 1)


@pytest.mark.parametrize("long_excerpt", [False, True])
def test_g1_budget_notices_preserve_the_original_across_the_next_window(llm, long_excerpt):
    from types import SimpleNamespace

    from agent.conversation_loop import _maybe_inject_run_budget_wrapup
    from agent.message_metadata import mark_unread_excerpt
    from agent.turn_iteration_prep import _maybe_inject_iteration_budget_warning
    from tools.results import archive_list_for_summary, archive_pruned_originals

    with _g1_home(llm, folder="Agent Home"):
        messages = _g1_tool_transcript(1, 12_000)[:4]
        stub = {**messages[-1], "content": "[read_file]"}
        if long_excerpt:
            stub["content"] += messages[-1]["content"][:2500]
            mark_unread_excerpt(stub)
        rows, written, _ = archive_pruned_originals(messages, [*messages[:-1], stub], "s1")
        original, = map(Path, written)
        assert original.read_bytes() == messages[-1]["content"].encode()

        agent = SimpleNamespace(run_budget_seconds=60, _run_budget_started_at=time.time() - 55,
                                budget_warning_ratio=0.8, iteration_budget=SimpleNamespace(used=9, max_total=10))
        assert _maybe_inject_run_budget_wrapup(agent, rows)
        assert _maybe_inject_iteration_budget_warning(agent, rows)
        assert rows[-1]["content"].count("[SYSTEM NOTICE") == 2

        again, _, copies, _ = _g1_compressor()._offload_window_results(rows, 2, 4)
        assert not copies
        ref = f"cache/pruned/{original.name}"
        assert pruned_archive_refs(again) == {ref}
        # A summary can retain only the last word of the directory. The recovery list needs the full path.
        partial = [{"role": "assistant", "content": f"Home/{ref}"}]
        listing = archive_list_for_summary([ref], partial)
        assert Path(listing.splitlines()[-1].removeprefix("- ")).expanduser() == original
        assert not archive_list_for_summary([ref], [{"role": "assistant", "content": listing}])


@pytest.mark.parametrize("read_back", [False, True], ids=["late-spill-link", "read-back"])
def test_g1_summary_keeps_an_unstored_preview_when_the_row_leaves_the_window(llm, read_back, caplog):
    from tools.results import maybe_persist_tool_result, write_pruned_original

    with _g1_home(llm, aux=_g1_aux_summary(_g1_NO_POINTER_SUMMARY)) as home:
        msgs = _g1_tool_transcript(12, 12_000)
        preview = maybe_persist_tool_result("line\n" * 22000, "terminal", "c0", threshold=1000)
        assistant, result = msgs[10:12]  # inside the summarized window, outside the protected head and tail
        call = assistant["tool_calls"][0]["function"]
        if read_back:
            host, stub = write_pruned_original(preview, "s1", "terminal", "earlier")
            call["arguments"] = json.dumps({"path": host})
            result["content"] = preview
        else:
            call.update(name="terminal", arguments="{}")
            result["content"] = "\u754c" * 6000 + preview  # spill link beyond the 16 KiB scan

        c = _g1_compressor()
        compressed = c.compress(msgs, current_tokens=c.threshold_tokens + 1)
        summary, = [m["content"] for m in compressed if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
        assert all(m.get("tool_call_id") != result["tool_call_id"] for m in compressed)
        if read_back:
            assert stub in summary
        else:
            saved, = [f for f in _g1_archived(home) if f.read_bytes() == result["content"].encode()]
            assert f"cache/pruned/{saved.name}" in summary
        assert "could not be archived" not in caplog.text


_g1_NAME = st.lists(st.sampled_from(("a", "b7", "x_", "out", ".txt", "-2", "json", "9")), min_size=1, max_size=4).map(
    "".join)
_g1_SEGMENT = st.lists(_g1_WORD, min_size=1, max_size=3).map(" ".join)
_g1_ROOT = st.sampled_from(("~/", "/", "C:/", "D:/", "~/.hermes/"))


@st.composite
def _g1_pointers(draw: st.DrawFn) -> tuple[str, bool]:
    """``(text after the pointer separator, whether it is an archive pointer)``."""
    name = draw(_g1_NAME)
    segments = draw(st.lists(_g1_SEGMENT, max_size=3))
    rooted = draw(_g1_ROOT) + "".join(f"{s}/" for s in segments) + f"cache/pruned/{name}"
    kind = draw(st.sampled_from(("rooted", "spaced-unrooted", "split-line", "json-quote", "trailing")))
    if kind == "rooted":
        return rooted, True
    if kind == "spaced-unrooted":
        return f"see the {draw(_g1_SEGMENT)} in cache/pruned/{name}", False
    if kind == "split-line":
        return f"{draw(_g1_ROOT)}my home/notes.txt\n/cache/pruned/{name}", False
    if kind == "json-quote":
        return f'~/x", "path": "/y/cache/pruned/{name}', False
    return f"{rooted}\nDeployment notes", False


@example(case=("~/my home/cache/pruned/a.txt", True), command="x")
@example(case=("/srv/App Support/Hermes/cache/pruned/a.json", True), command="x")
@example(case=("C:/Hermes Data/cache/pruned/a.txt", True), command="x")
@example(case=("~/.hermes/cache/pruned/a.txt", True), command="x")
@example(case=("see the files in cache/pruned/a.txt", False), command="x")
@example(case=("~/my home/notes.txt\n/cache/pruned/a.txt", False), command="x")
@example(case=('~/x", "path": "/y/cache/pruned/a.txt', False), command="x")
@_g1_LIGHT
@given(case=_g1_pointers(), command=st.lists(st.sampled_from(("ls", "-la", "x y", "cat")), max_size=3).map(" ".join))
def test_g1_an_archive_pointer_is_one_rooted_line_and_a_quoted_stub_is_a_new_result(case, command):

    text, expected = case
    stub = f"[terminal] ran `{command}`{ARCHIVE_POINTER_SEP}{text}"
    assert has_archive_pointer(stub) is expected
    if expected:  # read_file returning a file that quotes the stub is new output, never an archived stub
        assert not has_archive_pointer(json.dumps({"content": stub + "\nDeployment notes"}, ensure_ascii=False))


@_g1_LIGHT
@given(names=st.lists(_g1_NAME, min_size=1, max_size=4), copies=st.integers(1, 3),
       words=st.lists(st.sampled_from(("why", "abc", "x?", "keep growing")), max_size=3))
def test_g1_stripping_removes_only_generated_list_blocks_never_a_quoted_heading(names, copies, words):

    block = f"\n\n{ARCHIVE_LIST_HEADING}" + "".join(f"\n- ~/.hermes/cache/pruned/{n}" for n in names)
    quoted = (f'## User said\n"why does {ARCHIVE_LIST_HEADING} keep growing? {" ".join(words)}"\n'
              "## Recovery\nread_file the paths")
    assert strip_archive_list(quoted + block * copies) == quoted
    assert strip_archive_list(quoted) == quoted


@_g1_MEDIUM
@given(names=st.sets(_g1_NAME.filter(lambda n: n not in {".", ".."}), min_size=1, max_size=4),
       root=st.sampled_from(("~/.hermes/", "~/my home/", "/srv/App Support/Hermes/")))
def test_g1_an_unstored_handoff_in_the_protected_head_keeps_its_archives_listed(names, root):
    """Assembly drops a standalone handoff from the protected head; its archive paths move into the new list
    rather than being counted as kept by a row the committed transcript no longer has."""
    c = _g1_compressor()
    listing = "".join(f"\n- {root}cache/pruned/{n}" for n in sorted(names))
    old = {"role": "user", COMPRESSED_SUMMARY_METADATA_KEY: True,
           "content": c._with_summary_prefix("old") + f"\n\n{ARCHIVE_LIST_HEADING}{listing}"}
    rows = [old, {"role": "assistant", "content": "work"}, {"role": "user", "content": "continue"}]
    scan = _HandoffScan(turns_to_summarize=[], summary_indices={0}, tail_start=2,
                        previous_summary_before=None, has_user_turn_before=True)
    out = c._assemble_with_archive_list(rows, 1, 2, scan, c._with_summary_prefix("new"))
    assert pruned_archive_refs(out) == {f"cache/pruned/{n}" for n in names}


# =================================================================================================================
# 2. Restatement display (B)
# =================================================================================================================

_g1_ACTIVE_REQUEST = "Inspect every shard and preserve the active request exactly."


def _g1_surface_texts(store: Any, sid: str) -> dict[str, list[str]]:
    """Every user-visible transcript read of ``sid``: ``{surface: [text of each shown row]}``."""
    def page(view: Any) -> list[G1Row]:
        rows = store.messages.read_transcript(sid, TranscriptRead(view=view, limit=500, latest=True,
                                                                  include_lineage=True))
        return _project_for_display([row.as_wire_row() for row in rows], inline_images=False)

    resumed = [m.as_openai_message() for m in store.messages.read_resume_conversations(sid).display]
    history = [m.as_openai_message() for m in store.messages.read_conversation(
        sid, ConversationRequest(include_lineage=True, include_row_ids=True))]
    reads = {
        "desktop /messages include_compacted": page(TranscriptView.DISPLAY),
        "desktop /messages active": page(TranscriptView.ACTIVE),
        "session.history": tui_server._history_to_messages(history),
        "session.resume display": tui_server._history_to_messages(resumed),
        "cli --resume recap": [{"content": text} for role, text in _collect_resume_entries(resumed, {}, str)[0]
                               if role == "user"],
        "timeline": [{"content": e.preview} for e in store.messages.read_session_timeline(sid, limit=500).entries],
    }

    def text(m: G1Row) -> str:
        shown = m.get("display_content") if m.get("display_content") is not None else m.get("content", m.get("text"))
        return str(shown)

    return {name: [text(m) for m in rows if m.get("display_kind") != "hidden"] for name, rows in reads.items()}


def _g1_assert_request_shown_once(store: Any, sid: str, request: str, *, skip: tuple[str, ...] = ()) -> None:

    needle = request.strip().splitlines()[-1][:40]
    surfaces = _g1_surface_texts(store, sid)
    assert len(surfaces) == 6
    for surface, texts in surfaces.items():
        if surface in skip:
            continue
        shown = [t for t in texts if needle in t]
        # The timeline preview flattens whitespace by design; the transcripts keep it.
        expected = " ".join(request.split()) if surface == "timeline" else request
        assert shown == [expected], (surface, shown)
        assert not any(_INFLIGHT_TASK_REPLAY_HEADER[:18] in t for t in texts), surface


def _g1_split_turn_compressor():
    """The compressor the split-turn layout needs: a tail budget small enough that the active turn overflows."""
    c = ContextCompressor(model="fake-model", threshold_percent=0.85, protect_first_n=0, protect_last_n=3,
                          quiet_mode=True, config_context_length=100_000)
    c.tail_token_budget = 250
    return c


def _g1_oversized_active_turn(request: Any = _g1_ACTIVE_REQUEST, groups: int = 10) -> list[G1Row]:
    rows: list[G1Row] = [{"role": "system", "content": "system"}, {"role": "user", "content": "older request"},
                       {"role": "assistant", "content": "older request completed"}, {"role": "user", "content": request}]
    for i in range(groups):
        rows += [{"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{i}", "type": "function",
                  "function": {"name": "inspect_shard", "arguments": "x" * 440}}]},
                 {"role": "tool", "tool_call_id": f"call_{i}", "content": f"result-{i}:" + "r" * 110}]
    return rows


_g1_REQUEST_TAILS = st.sampled_from(("", " Then report.", "\nKeep the shard order.", " Twice if needed."))


@example(groups=10, tail="")
@settings(_g1_MEDIUM, max_examples=1)
@given(groups=st.sampled_from((8, 11, 14)), tail=_g1_REQUEST_TAILS)
def test_g1_a_carrier_restatement_shows_the_request_once(llm, groups, tail):
    """The merged layout: the request restated after the carrier's end marker, its uid absorbed."""
    request = _g1_ACTIVE_REQUEST + tail
    with _g1_home(llm) as home:
        store = _g1_store(home)
        try:
            seed_session(store, "sid", "cli")
            seed_messages(store, "sid", *_g1_oversized_active_turn(request, groups))
            original = conversation(store, "sid")
            compressor = _g1_split_turn_compressor()
            compacted = compressor.compress(original, current_tokens=90_000, force=True)
            _ensure_compressed_has_user_turn(original, compacted)
            store.messages.compact("sid", [NewMessage.from_live(m) for m in compacted])
            assert compressor._has_merged_inflight_replay(next(m for m in compacted if m.get("_compressed_summary")))
            _g1_assert_request_shown_once(store, "sid", request)
        finally:
            store.close()


@_g1_HEAVY
@given(groups=st.sampled_from((8, 11, 14)), rounds=st.sampled_from((2, 3)))
def test_g1_a_request_folded_into_carriers_keeps_naming_its_send(llm, groups, rounds):
    """The client pairs its own bubble with the stored row by ``submission_id``; every further compaction must
    hand it on, or the bubble is drawn below every later turn."""
    turn = _g1_oversized_active_turn(groups=groups)
    request = next(i for i, m in enumerate(turn) if m["role"] == "user" and m["content"] == _g1_ACTIVE_REQUEST)
    turn[request] = {**turn[request], "display_metadata": {"submission_id": "send-1"}}
    rows = turn
    with _g1_home(llm) as home:
        store = _g1_store(home)
        try:
            for n in range(rounds):
                sid = f"round-{n}"
                seed_session(store, sid, "cli")
                seed_messages(store, sid, *rows)
                compacted = _g1_split_turn_compressor().compress(conversation(store, sid), current_tokens=90_000,
                                                              force=True)
                store.messages.compact(sid, [NewMessage.from_live(m) for m in compacted])
                holders = [m for m in conversation(store, sid)
                           if m["role"] == "user" and _g1_ACTIVE_REQUEST in str(m["content"])]
                assert [m["display_metadata"]["submission_id"] for m in holders] == ["send-1"], sid
                rows = [holders[0], *turn[request + 1:]]
        finally:
            store.close()


def _g1_framed(text: str) -> str:

    return f"{_INFLIGHT_TASK_REPLAY_HEADER}\n{text}"


_g1_TYPED_TITLES = st.lists(st.sampled_from(("every", "shard", "chart", "map", "list")), min_size=12, max_size=20).map(
    lambda words: "Chart " + " ".join(words) + " ")


@example(carrier=True, typed="Chart " + "every shard " * 8)
@example(carrier=False, typed="Chart " + "every shard " * 8)
@settings(_g1_MEDIUM, max_examples=1)
@given(carrier=st.booleans(), typed=_g1_TYPED_TITLES)
def test_g1_an_untitled_chat_is_listed_by_the_restated_request_as_typed(llm, carrier, typed):
    """An untitled chat is named by its first request; a compaction restates it behind a model-only frame."""
    content = _g1_framed(typed)
    if carrier:
        content = f"{SUMMARY_PREFIX}\n## Goal\nshards\n\n{_SUMMARY_END_MARKER}\n\n{content}"
    with _g1_home(llm) as home:
        store = _g1_store(home)
        try:
            seed_session(store, "sid", "cli")
            seed_messages(store, "sid", {"role": "user", "content": content, "_compressed_summary": carrier})
            shown = typed.strip()  # the listing strips the title and marks only a cut one
            assert store.sessions.previews_for(["sid"]) == {"sid": shown[:60] + "..." if len(shown) > 60 else shown}
        finally:
            store.close()


_g1_INDENTS = st.sampled_from(("    ", "  ", "\t"))


@st.composite
def _g1_typed_requests(draw: st.DrawFn) -> str:
    if draw(st.booleans()):
        pad = draw(_g1_INDENTS)
        return f"{pad}def shard():\n{pad}{pad}return {draw(st.integers(0, 9))}\n{_g1_ACTIVE_REQUEST}"
    return _g1_ACTIVE_REQUEST + draw(_g1_REQUEST_TAILS)


@example(shape="text", typed=_g1_ACTIVE_REQUEST)
@example(shape="parts", typed=_g1_ACTIVE_REQUEST)
@example(shape="indented", typed="    def shard():\n        return 1\n" + _g1_ACTIVE_REQUEST)
@example(shape="carrier_prior", typed=_g1_ACTIVE_REQUEST)
@example(shape="steer", typed=_g1_ACTIVE_REQUEST)
@settings(_g1_MEDIUM, max_examples=1)
@given(shape=st.sampled_from(("text", "parts", "indented", "carrier_prior", "steer")), typed=_g1_typed_requests())
def test_g1_every_stored_restatement_shape_shows_the_request_once(llm, shape, typed):
    """Rows written before the flag, multimodal parts, a prompt whose indentation matters, a later carrier merged
    into the restatement row, and a /steer restatement each show the request once, as typed."""
    if shape == "steer":  # a /steer row shows its words trimmed, so the steer cell types an unindented request
        typed = typed.strip().splitlines()[-1]
    stored = f"{STEER_MARKER_OPEN}\n{typed}\n{STEER_MARKER_CLOSE}" if shape == "steer" else typed
    extra = {"display_kind": STEER_DISPLAY_KIND} if shape == "steer" else {}
    with _g1_home(llm) as home:
        store = _g1_store(home)
        try:
            seed_session(store, "sid", "cli")
            seed_messages(store, "sid", {"role": "user", "content": "older"}, {"role": "assistant", "content": "done"},
                          {"role": "user", "content": stored, **extra})
            uid = conversation(store, "sid")[-1]["message_uid"]
            summary = {"role": "assistant", "content": f"{SUMMARY_PREFIX}\n## Goal\nshards\n\n{_SUMMARY_END_MARKER}",
                       "_compressed_summary": True}
            replay = {"role": "user", "content": _g1_framed(stored), "message_uid": uid, **extra}
            if shape == "parts":
                replay["content"] = [{"type": "text", "text": _INFLIGHT_TASK_REPLAY_HEADER + "\n"},
                                     {"type": "text", "text": typed}]
            rows = [summary, replay]
            if shape == "carrier_prior":
                carrier = (f"{_MERGED_PRIOR_CONTEXT_HEADER}\n{_g1_framed(typed)}\n\n{_MERGED_SUMMARY_DELIMITER}\n\n"
                           f"{SUMMARY_PREFIX}\n## Goal\nshards")
                rows = [{"role": "user", "content": carrier, "message_uid": uid, "_compressed_summary": True}]
            store.messages.compact("sid", [NewMessage.from_live(m) for m in rows])
            # The CLI recap prints a /steer row with its markers and the timeline lists none, restated or not.
            skip = ("cli --resume recap", "timeline") if shape == "steer" else ()
            _g1_assert_request_shown_once(store, "sid", typed, skip=skip)
        finally:
            store.close()


class G1ScriptedTurns:
    """The model's side of a session: each main request gets the next scripted reply and its billed prompt size;
    ``steers`` maps a request index to a /steer the user types while that request is in flight."""
    def __init__(self, agent_ref: list[Any]) -> None:
        self.agent_ref, self.queue, self.steers, self.sent = agent_ref, [], {}, 0
        self.prompt_tokens, self.overflow = 100, None

    def respond(self, _request: dict[str, Any]) -> Any:
        index = self.sent
        self.sent += 1
        if index in self.steers:
            self.agent_ref[0].steer(self.steers[index])
        response, self.prompt_tokens = self.queue.pop(0)
        if self.overflow is None and self.prompt_tokens > self.agent_ref[0].context_compressor.threshold_tokens:
            self.overflow = self.prompt_tokens
        return response

    def tokens(self, body: dict[str, Any]) -> int:
        """A provider's count stays over the threshold until a request arrives compacted (a prepared summary may
        splice one request later than the inline path would)."""

        if self.overflow is not None and not any(is_compaction_summary_message(m) for m in body.get("messages", ())):
            return max(self.prompt_tokens, self.overflow)
        return self.prompt_tokens


def _g1_shards(root: Path, count: int = 10) -> list[Path]:
    root.mkdir()
    paths = []
    for i in range(count):
        path = root / f"shard_{i}.txt"
        path.write_text("\n".join(f"shard {i} line {j} " + "data " * 12 for j in range(60)))
        paths.append(path)
    return paths


@contextlib.contextmanager
def _g1_live_session(llm: FakeLLMServer) -> Iterator[tuple[Any, Any, G1ScriptedTurns, Path]]:
    with _g1_home(llm) as home:
        store = _g1_store(home)
        try:
            agent_ref: list[Any] = []
            script = G1ScriptedTurns(agent_ref)
            llm.reset(script=script.respond, aux=_g1_aux_summary(), prompt_tokens_fn=script.tokens)
            agent = _g1_agent(llm, store, "sid", enabled_toolsets=["file"])
            agent_ref.append(agent)
            # tail_mode legacy with a tiny target ratio: the turn's own tool chain outgrows the tail, so the
            # request falls into the summary and is restated after it.
            c = agent.context_compressor
            c.tail_mode, c.summary_target_ratio, c.protect_last_n, c.tail_token_budget = "legacy", 0.01, 3, None
            yield agent, store, script, home
        finally:
            store.close()


@_g1_HEAVY
@given(prior=st.sampled_from((2, 3)), overflow_at=st.sampled_from((4, 5)), steers=st.sampled_from((1, 2)))
def test_g1_a_real_mid_turn_compaction_shows_the_request_once_and_steers_keep_their_words(llm, prior, overflow_at,
                                                                                    steers):
    """A real turn whose tool chain compacts mid-turn after older turns: the model keeps the restated request, every
    surface shows it once, and /steers typed after the compaction each stay one row in the user's own words."""
    typed_steers = ["are we still working?", "hello, anyone there?"][:steers]
    with _g1_live_session(llm) as (agent, store, script, home):
        history: list[G1Row] = []
        for n in range(1, prior + 1):
            script.queue.append((Text(f"A{n} " + "lorem ipsum " * 300), 5_000))
            history = agent.run_conversation(user_message=f"U{n} older request", conversation_history=history,
                                             task_id="sid")["messages"]
        over = agent.context_compressor.threshold_tokens + 5_000
        shards = _g1_shards(home.parent / "shards", count=7)
        script.queue += [(ToolCall("read_file", {"path": str(p)}), over if i == overflow_at else 5_000 + i * 1_000)
                         for i, p in enumerate(shards)]
        script.queue.append((Text("DONE"), 20_000))
        base = script.sent
        script.steers = {base + len(shards) - len(typed_steers) + k: text for k, text in enumerate(typed_steers)}
        kwargs = {"persist_user_message": _g1_ACTIVE_REQUEST, "persist_user_timestamp": 1_700_000_000.0}
        result = agent.run_conversation(user_message=_g1_ACTIVE_REQUEST, conversation_history=history, task_id="sid",
                                        **kwargs)
        assert result["final_response"] == "DONE"
        model = [m.as_openai_message() for m in store.messages.read_resume_conversations("sid").model]

        assert any(is_compaction_summary_message(m) for m in model)  # the turn compacted mid-way
        # the request fell into the summary: the model keeps it restated
        assert any(_INFLIGHT_TASK_REPLAY_HEADER in str(m.get("content")) for m in model)
        _g1_assert_request_shown_once(store, "sid", _g1_ACTIVE_REQUEST)
        # The CLI recap prints a /steer row with its markers and the timeline lists none.
        for surface, texts in _g1_surface_texts(store, "sid").items():
            if surface not in ("cli --resume recap", "timeline"):
                assert [t for t in texts if t in typed_steers] == typed_steers, surface


# =================================================================================================================
# 3. Terminal compression activity (C)
# =================================================================================================================


def _g1_row(store: Any, sid: str) -> dict[str, Any]:

    return session_row(store, sid)


def _g1_seed_aged(store: Any, sid: str, *, base_ts: float, read_at: float, turns: int = 8) -> list[G1Row]:
    """Seed ``sid`` with timestamped turns, its ``last_activity_at`` at the last turn and ``last_read_at`` set."""
    seed_session(store, sid, "local")
    filler = " ".join(["context"] * 60)
    history: list[G1Row] = []
    for i in range(turns):
        history += [{"role": "user", "content": f"user turn {i} {filler}", "timestamp": base_ts + i * 2},
                    {"role": "assistant", "content": f"assistant reply {i} {filler}", "timestamp": base_ts + i * 2 + 1}]
    seed_messages(store, sid, *history)
    raw_holder(store)._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET started_at = ?, last_activity_at = ?, last_read_at = ? WHERE id = ?",
        (base_ts, history[-1]["timestamp"], read_at, sid)))
    return history


def _g1_real_compressor_on(agent: Any):
    """A real ``ContextCompressor`` sized so an aged chat compacts in place (its summary comes over HTTP)."""
    compressor = ContextCompressor(model="fake-model", provider="custom", threshold_percent=0.50, protect_first_n=3,
                                   protect_last_n=4, quiet_mode=True, config_context_length=100_000)
    compressor.tail_token_budget = 10
    agent.context_compressor = compressor
    agent._compression_feasibility_checked = True
    agent.compression_in_place = True
    agent._cached_system_prompt = "system prompt"
    return compressor


def _g1_mid_compression_heartbeat(agent: Any, store: Any, sid: str) -> None:
    """One heartbeat tick written through the real durable path, then the persist window closed again, so the
    terminal stamp that follows lands inside the rate limit (the production race)."""
    heartbeat = _CompressionActivityHeartbeat(agent, interval_seconds=3600.0)
    agent._session_activity_last_persist_mono = 0.0
    heartbeat._touch("context compression in progress", allow_terminal_overwrite=True)  # a new attempt
    row = _g1_row(store, sid)
    assert row["last_activity_description"] == "context compression in progress"
    assert row["last_activity_provenance"] == ActivityProvenance.AGENT_COMPRESSION.value
    agent._session_activity_last_persist_mono = time.monotonic()


def _g1_stamp_host_timeout(agent: Any, total_exhausted: bool, progress_observed: bool) -> str:

    _report_compression_timeout(agent, idle=30.0, waited=30.0, since_progress=30.0, total_ceiling=60.0,
                                total_exhausted=total_exhausted, progress_observed=progress_observed)
    return "agent.compression_timeout"


def _g1_stamp_cooldown(agent: Any, kind: str, seconds: int) -> str:
    agent._warn_context_overflow_blocked(f"{kind}:{seconds}s", 144_323, 128_000)
    return "agent.compression_cooldown"


def _g1_stamp_hygiene(agent: Any, provenance: str, desc: str) -> str:

    _stamp_hygiene_compression_provenance(agent, desc, ActivityProvenance(provenance), "test stamp failed")
    return provenance


_g1_TERMINAL_STAMPS = st.tuples(
    st.tuples(st.just(_g1_stamp_host_timeout), st.booleans(), st.booleans()),
    st.tuples(st.just(_g1_stamp_cooldown), st.sampled_from(("cooldown", "ineffective")), st.sampled_from((1, 42, 900))),
    st.tuples(st.just(_g1_stamp_hygiene),
              st.sampled_from(("agent.compression_turnhold", "agent.compression_timeout", "agent.compression_cooldown")),
              st.sampled_from(("session hygiene compression turn-hold", "session hygiene compression timed out",
                               "session hygiene compression aborted"))),
).flatmap(st.permutations)


@_g1_HEAVY
@given(stamps=_g1_TERMINAL_STAMPS)
def test_g1_a_terminal_compression_stamp_reaches_the_durable_row_inside_the_persist_window(llm, stamps):
    """Host timeout, cooldown block and every gateway-hygiene terminal transition converge the durable row at once,
    instead of leaving the heartbeat's 'in progress' label (the permanently "compressing" chat). Every example runs
    all three writers, in a drawn order, each right after a fresh heartbeat closed the persist window."""
    sid = "COMPRESSION_TERMINAL_ACTIVITY"
    assert {stamp[0] for stamp in stamps} == {_g1_stamp_host_timeout, _g1_stamp_cooldown, _g1_stamp_hygiene}
    with _g1_home(llm) as home:
        store = _g1_store(home)
        try:
            seed_session(store, sid, "test")
            agent = _g1_agent(llm, store, sid)
            _g1_real_compressor_on(agent)
            assert store.sessions.set_read(sid)
            for writer, *args in stamps:
                _g1_mid_compression_heartbeat(agent, store, sid)
                provenance = writer(agent, *args)
                row = _g1_row(store, sid)
                assert row["last_activity_description"] != "context compression in progress", writer
                assert row["last_activity_provenance"] == provenance, writer
                if writer is _g1_stamp_hygiene:
                    assert row["last_activity_description"] == args[1]
                    assert not store.sessions.summary(sid).unread
        finally:
            store.close()


def _g1_cancelling_summary(fence: Any):
    """A summarizer that answers after the host cancelled the commit (the cancel lands mid-summary)."""
    def respond(request: dict[str, Any]) -> Text:
        fence.cancel_before_commit()
        return Text("Summary of earlier turns.")

    return respond


@pytest.mark.parametrize("cancel", [False, True])
@_g1_HEAVY
@given(turns=st.sampled_from((8, 10, 12)))
def test_g1_hygiene_compaction_keeps_a_read_chat_read(llm, cancel, turns):
    """Gateway hygiene compaction (committed or cancelled mid-summary) refreshes liveness without making a read
    chat unread: ``last_read_at`` stays and no message postdates it."""
    sid, fence = "HYGIENE_CHAT", CompressionCommitFence()
    aux = _g1_cancelling_summary(fence) if cancel else _g1_aux_summary("Summary of earlier turns.")
    with _g1_home(llm, aux=aux) as home:
        store = _g1_store(home)
        try:
            now = time.time()
            history = _g1_seed_aged(store, sid, base_ts=now - 3650, read_at=now - 3600, turns=turns)
            agent = _g1_agent(llm, store, sid)
            agent._active_session_turn_lease_holder = None
            _g1_real_compressor_on(agent)
            assert not store.sessions.summary(sid).unread
            result, _ = compress_context(agent, history, "system prompt", approx_tokens=60_000,
                                         trigger="gateway_hygiene", commit_fence=fence)
            assert fence.is_cancelled is cancel
            assert (len(result) == len(history)) is cancel
            summary = store.sessions.summary(sid)
            assert summary.last_active >= now and agent._last_activity_ts >= now
            assert summary.session.last_read_at == now - 3600
            assert not summary.unread
        finally:
            store.close()


_g1_TRIGGER_CELLS = [  # (trigger, force, live turn lease holder, durable recency may advance)
    ("cache_expiry", False, None, False),
    ("cache_expiry", False, "live-turn-holder", False),
    ("idle", False, None, False),
    ("idle", False, "", False),
    ("idle", False, "live-turn-holder", True),
    ("manual", True, None, True),
    ("turn_start_threshold", False, None, True),
]


@_g1_HEAVY
@given(order=st.permutations(_g1_TRIGGER_CELLS), turns=st.sampled_from((8, 9, 10)),
       active_turns=st.sampled_from((1, 2, 3)))
def test_g1_only_foreground_compaction_advances_durable_recency(llm, order, turns, active_turns):
    """Background maintenance (``cache_expiry``, ``idle`` outside a live turn) keeps the in-memory liveness
    heartbeat but never bumps durable ``last_activity_at``, sidebar order or unread above an active chat; ``/compress``
    and in-turn compactions persist "context compression completed". Every example runs every trigger cell, each on
    its own idle chat and agent, in a drawn order."""
    with _g1_home(llm, aux=_g1_aux_summary("Summary of earlier turns.")) as home:
        store = _g1_store(home)
        try:
            now = time.time()
            _g1_seed_aged(store, "ACTIVE_CHAT", base_ts=now - 180, read_at=now - 100, turns=active_turns)
            outcomes: dict[str, tuple[bool, float, float]] = {}
            for n, (trigger, force, lease, durable) in enumerate(order):
                sid = f"IDLE_CHAT_{n}"
                history = _g1_seed_aged(store, sid, base_ts=now - 3650, read_at=now - 3600, turns=turns)
                agent = _g1_agent(llm, store, sid)
                agent._active_session_turn_lease_holder = lease
                _g1_real_compressor_on(agent)
                before = time.time()
                compressed, _ = compress_context(agent, history, "system prompt", approx_tokens=60_000, force=force,
                                                 trigger=trigger)
                cell = (trigger, force, lease)
                assert len(compressed) < len(history), cell
                assert agent._last_activity_ts >= before, cell  # the in-memory watchdog heartbeat always advances
                assert agent._last_activity_provenance is ActivityProvenance.AGENT_COMPRESSION, cell
                row = _g1_row(store, sid)
                if durable:
                    assert row["last_activity_at"] >= before, cell
                    assert row["last_activity_provenance"] == ActivityProvenance.AGENT_COMPRESSION.value, cell
                    assert row["last_activity_description"] == "context compression completed", cell
                else:
                    assert row["last_activity_at"] == pytest.approx(history[-1]["timestamp"], abs=1e-3), cell
                    assert row["last_activity_provenance"] != ActivityProvenance.AGENT_COMPRESSION.value, cell
                outcomes[sid] = (durable, history[-1]["timestamp"], before)
            listing = list_sessions_rich(raw_holder(store), limit=20)
            ids = [e["id"] for e in listing]
            for entry in listing:
                if entry["id"] not in outcomes:
                    continue
                durable, last_ts, before = outcomes[entry["id"]]
                if not durable:  # still read, sorted below the active chat, its recency still its last message
                    assert session_unread(entry) is False, entry["id"]
                    assert ids.index("ACTIVE_CHAT") < ids.index(entry["id"])
                    assert entry["last_active"] == pytest.approx(last_ts, abs=1e-3)
        finally:
            store.close()


_g1_HARD_CEILING = "compression:\n  context_timeout_seconds: 0\n  context_hard_ceiling_seconds: {ceiling}\n"


_g1_TIMEOUT_CELLS = [("cache_expiry", None, False), ("idle", None, False), ("idle", "live-turn-holder", True)]


@_g1_HEAVY
@given(order=st.permutations(_g1_TIMEOUT_CELLS), ceiling=st.sampled_from((0.2, 0.3)))
def test_g1_a_host_timeout_on_background_compaction_stamps_only_in_memory(llm, order, ceiling):
    """The summary model never answers; the configured hard ceiling ends the wait. A background compaction's
    timeout updates in-memory provenance without bumping durable ``last_activity_at``; a foreground one lands it.
    Every example runs all three cells, each on its own chat and agent, in a drawn order."""
    with _g1_home(llm, extra_config=_g1_HARD_CEILING.format(ceiling=ceiling),
               aux=lambda _request: Hang(seconds=ceiling + 1.0)) as home:
        store = _g1_store(home)
        try:
            now = time.time()
            for n, (trigger, lease, durable) in enumerate(order):
                sid = f"TIMEOUT_CHAT_{n}"
                history = _g1_seed_aged(store, sid, base_ts=now - 3650, read_at=now - 3600, turns=8)
                agent = _g1_agent(llm, store, sid)
                agent._active_session_turn_lease_holder = lease
                _g1_real_compressor_on(agent)
                before = time.time()
                agent._compress_context(history, "system prompt", approx_tokens=60_000, trigger=trigger)
                assert agent._last_activity_provenance is ActivityProvenance.AGENT_COMPRESSION_TIMEOUT, trigger
                row = _g1_row(store, sid)
                if durable:
                    assert row["last_activity_at"] >= before
                    assert row["last_activity_provenance"] == ActivityProvenance.AGENT_COMPRESSION_TIMEOUT.value
                else:
                    assert row["last_activity_at"] == pytest.approx(history[-1]["timestamp"], abs=1e-3), trigger
                    assert row["last_activity_provenance"] != ActivityProvenance.AGENT_COMPRESSION_TIMEOUT.value
        finally:
            llm.drop_unconsumed()
            store.close()


# =================================================================================================================
# 4. Relay marks (D)
# =================================================================================================================


_g1_PLUGINS_TOML = """version = 1

[[components]]
kind = "observability"
enabled = true

[components.config]
version = 4

[components.config.atof]
enabled = true

[[components.config.atof.sinks]]
type = "file"
output_directory = {out}
filename = "events.jsonl"
mode = "overwrite"
"""


@contextlib.contextmanager
def _g1_relay(home: Path) -> Iterator[list[dict[str, Any]]]:
    """The real NeMo Relay host for this home, exporting ATOF events to a file sink. Yields a list that holds
    every exported compaction mark once the block exits and the hosts have shut down (the sink has flushed)."""
    relay = pytest.importorskip("nemo_relay")
    if vars(relay).get("_native") is None:
        pytest.skip("NeMo Relay native binding is unavailable on this platform")

    atof = home.parent / "atof"
    atof.mkdir()
    config = home.parent / "plugins.toml"
    config.write_text(_g1_PLUGINS_TOML.format(out=json.dumps(str(atof))), encoding="utf-8")
    with _g1_env(**{relay_runtime.RELAY_PLUGINS_CONFIG_ENV: str(config)}):
        relay_runtime._reset_for_tests()
        compaction_display._stalled = False
        marks: list[dict[str, Any]] = []
        try:
            yield marks
        finally:
            relay_runtime._reset_for_tests()
            compaction_display._stalled = False
            marks.extend(_g1_marks(_g1_atof(atof / "events.jsonl")))


def _g1_atof(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _g1_marks(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in events if e.get("kind") == "mark" and str(e.get("name", "")).startswith("compaction")]


def _g1_committed(session_id: str) -> dict[str, Any]:

    return compaction_display.attempt_payload(
        {"session_id": session_id, "commit_status": "committed", "route": "hermes", "trigger_source": "pre_api"})


_g1_SESSIONS = ("s1", "s2", "hygiene")
_g1_EMIT_TARGETS = (*_g1_SESSIONS, "child", "never-opened", "")


@st.composite
def _g1_relay_worlds(draw: st.DrawFn) -> dict[str, Any]:
    """Which sessions hold a Relay scope, which one runs the live turn (maybe with a forked concurrent turn),
    and a sequence of marks published as ``(session_id, turn_session_id, committed)``."""
    opened = draw(st.lists(st.sampled_from(_g1_SESSIONS), unique=True, max_size=3))
    turn = draw(st.one_of(st.none(), st.sampled_from(opened))) if opened else None
    fork = turn is not None and draw(st.booleans())
    emits = draw(st.lists(st.tuples(st.sampled_from(_g1_EMIT_TARGETS),
                                    st.one_of(st.none(), st.sampled_from((*_g1_SESSIONS, "zz"))),
                                    st.booleans()), min_size=1, max_size=6))
    return {"opened": opened, "turn": turn, "fork": fork, "emits": emits,
            "platforms": {sid: draw(st.sampled_from(("cli", "telegram", "web"))) for sid in opened}}


def _g1_expected_parent(world: dict[str, Any], sid: str, turn_sid: str | None) -> str | None:
    """Oracle: ``"turn"`` / ``"session:<sid>"`` / None for one published mark."""
    if not sid or world["fork"]:
        return None
    if sid == world["turn"]:
        return "turn"
    if sid in world["opened"]:
        return f"session:{sid}"
    if turn_sid is not None and turn_sid == world["turn"]:
        return "turn"
    return None


@example(world={"opened": ["s1"], "turn": "s1", "fork": False, "platforms": {"s1": "cli"},
                "emits": [("s1", None, True), ("child", "other", True), ("child", "s1", True)]})
@example(world={"opened": ["s1"], "turn": "s1", "fork": True, "platforms": {"s1": "cli"},
                "emits": [("s1", None, True)]})
@example(world={"opened": ["s2", "s1"], "turn": "s1", "fork": False, "platforms": {"s1": "cli", "s2": "cli"},
                "emits": [("s2", None, True)]})
@example(world={"opened": ["hygiene"], "turn": None, "fork": False, "platforms": {"hygiene": "telegram"},
                "emits": [("hygiene", None, False), ("never-opened", None, True), ("", None, True)]})
@example(world={"opened": [], "turn": None, "fork": False, "platforms": {}, "emits": [("s1", None, True)]})
@settings(_g1_MEDIUM, max_examples=10)
@given(world=_g1_relay_worlds())
def test_g1_a_mark_lands_on_the_owning_sessions_stack_or_nowhere(llm, world):

    with _g1_home(llm) as home, _g1_relay(home) as marks:
        coordinator, profile = relay_runtime.SESSION_COORDINATOR, relay_runtime.current_profile_key()
        leases = {sid: coordinator.acquire_conversation(profile_key=profile, session_id=sid,
                                                        platform=world["platforms"][sid])
                  for sid in world["opened"]}
        live = fork = None
        if world["turn"] is not None:
            live = coordinator.begin_turn(leases[world["turn"]], turn_id="live", task_id="task")
            if world["fork"]:
                fork = coordinator.begin_turn(leases[world["turn"]], turn_id="fork", task_id="task")
                assert fork.relay_enabled is False
        sent, returned = [], []
        try:
            for sid, turn_sid, committed in world["emits"]:
                payload = _g1_committed(sid) if committed else compaction_display.attempt_payload(
                    {"session_id": sid, "commit_status": "blocked"})
                sent.append((sid, turn_sid, payload))
                returned.append(compaction_display.emit_compaction_mark(sid, compaction_display.event_name(payload), payload,
                                                             turn_session_id=turn_sid))
        finally:
            for turn in (fork, live):
                if turn is not None:
                    coordinator.end_turn(turn, outcome="success")
            uuids = {"turn": live.handle.uuid if live is not None else None,
                     **{f"session:{sid}": lease.session.handle.uuid for sid, lease in leases.items()}}
            runtime_id = next(iter(leases.values())).host.runtime_id if leases else None
            for sid in world["opened"]:
                coordinator.finalize_conversation(profile_key=profile, session_id=sid)
        expected = [_g1_expected_parent(world, sid, turn_sid) for sid, turn_sid, _ in sent]
    assert returned == [parent is not None for parent in expected]
    delivered = [(parent, payload) for parent, (_sid, _t, payload) in zip(expected, sent, strict=True) if parent is not None]
    assert len(marks) == len(delivered)
    for mark, (parent, payload) in zip(marks, delivered, strict=True):
        assert mark["parent_uuid"] == uuids[parent]
        assert mark["name"] == compaction_display.event_name(payload)
        assert mark["data"] == json.loads(json.dumps(payload))
        assert mark["data_schema"] == compaction_display.COMPACTION_DATA_SCHEMA
        assert mark["metadata"][relay_runtime.RUNTIME_INSTANCE_KEY] == runtime_id


@settings(max_examples=1, deadline=None, phases=_g1_PHASES,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(timeout=st.sampled_from((0.2, 0.3)), retries=st.sampled_from((1, 2, 3)))
def test_g1_one_stalled_relay_publish_trips_the_breaker_for_every_later_mark(llm, timeout, retries):

    with _g1_home(llm) as home, _g1_relay(home) as marks:
        coordinator, profile = relay_runtime.SESSION_COORDINATOR, relay_runtime.current_profile_key()
        coordinator.acquire_conversation(profile_key=profile, session_id="s1", platform="cli")
        release = threading.Event()
        executor = relay_runtime._scope_op_executor()
        parked = [executor.submit(release.wait) for _ in range(executor._max_workers)]  # a wedged pipeline
        saved = relay_runtime.SCOPE_OP_TIMEOUT
        relay_runtime.SCOPE_OP_TIMEOUT = timeout
        try:
            started = time.monotonic()
            with pytest.raises(TimeoutError, match="Relay scope operation exceeded"):
                compaction_display.emit_compaction_mark("s1", "compaction", _g1_committed("s1"))
            assert time.monotonic() - started < timeout + 2.0  # bounded by the scope-op timeout
            # A later mark that reached Relay would now wait out a 30 s scope op on the still-wedged pipeline.
            relay_runtime.SCOPE_OP_TIMEOUT = 30.0
            for _ in range(retries):  # the breaker answers at once instead of waiting again
                started = time.monotonic()
                assert compaction_display.emit_compaction_mark("s1", "compaction", _g1_committed("s1")) is False
                assert time.monotonic() - started < 2.0
        finally:
            relay_runtime.SCOPE_OP_TIMEOUT = saved
            release.set()
            for future in parked:
                future.result(timeout=5)
            coordinator.finalize_conversation(profile_key=profile, session_id="s1")
    assert len(marks) <= 1  # only the abandoned call can still land; the tripped breaker published nothing


def _g1_chat(start: int, pairs: int = 10) -> list[G1Row]:
    filler = " ".join(["context"] * 200)
    return [m for i in range(start, start + pairs) for m in (
        {"role": "user", "content": f"user message {i} {filler}"},
        {"role": "assistant", "content": f"assistant reply {i} {filler}"})]


@_g1_HEAVY
@given(passes=st.sampled_from((2, 3)))
def test_g1_every_in_place_compaction_of_one_turn_is_marked_on_that_turn(llm, passes):

    sid = "live-session"
    with _g1_home(llm, aux=_g1_aux_summary("SANITIZED SUMMARY")) as home, _g1_relay(home) as marks:
        store = _g1_store(home)
        seed_session(store, sid, "cli", model="fake-model")
        agent = _g1_agent(llm, store, sid)
        agent.context_compressor.tail_token_budget = 10
        coordinator, profile = relay_runtime.SESSION_COORDINATOR, relay_runtime.current_profile_key()
        lease = coordinator.acquire_conversation(profile_key=profile, session_id=sid, platform="cli")
        turn = coordinator.begin_turn(lease, turn_id="t1", task_id="task")
        note_turn_start(agent, "t1")
        try:
            messages = [{"role": "system", "content": "sys"}]
            for n in range(passes):
                messages, _ = agent._compress_context(messages + _g1_chat(n * 10), "sys", approx_tokens=80_000,
                                                      trigger="turn_start_threshold")
        finally:
            note_turn_persisted(agent)
            coordinator.end_turn(turn, outcome="success")
            turn_uuid = turn.handle.uuid
            agent.close()
            coordinator.finalize_conversation(profile_key=profile, session_id=sid)
            store.close()
    assert agent.session_id == sid  # in place: the id never rotates
    assert [(m["name"], m["data"]["session_id"]) for m in marks] == [("compaction", sid)] * passes
    assert all(m["parent_uuid"] == turn_uuid for m in marks)
    assert all(m["data"]["split_status"] == "in_place_committed" for m in marks)
    assert not any("SANITIZED SUMMARY" in json.dumps(m) for m in marks)


# =================================================================================================================
# Section g2
#
# Zero-mock Hypothesis properties for manual ``/compress``, its feedback, the compaction hooks, the aux summary
# fallback route, the compression lease boundary and the attempt lifecycle (group g2).
#
# Replaces ``tests/agent/test_conversation_compression_manual.py``, ``test_manual_compression_feedback.py``,
# ``test_post_compaction_hook.py``, ``test_compression_aux_fallback_route.py``,
# ``tests/contracts/authority/test_reference_compression_lease_parity.py`` and
# ``tests/agent/test_compression_attempt_lifecycle.py``. Every case drives shipped code: a real ``AIAgent`` and
# its ``ContextCompressor`` (or a bare real ``ContextCompressor``), the real manual core (``compress_now``) and
# the CLI / TUI handlers that call it, the real SQLite store from ``open_persistence`` inside a per-example
# ``TemporaryDirectory``, the real plugin manager and discovery, and the real timeout host
# ``run_compress_context_with_progress_timeout``.
#
# Stand-ins, each at a process, network or plugin boundary, none inside a decision under test:
#
# * ``FakeLLMServer`` (``tests/fakes/fake_llm_provider.py``): the model provider on 127.0.0.1. The isolated
#   home's ``config.yaml`` routes the main model and the auxiliary summarizer to it, so summaries, 403s and
#   error bodies arrive over HTTP through the real client stack, and the recorded requests show the route
#   (model, path, ``Authorization``) each summary call actually took. A second one plays a pinned local
#   fallback server.
# * ``G2Engine``: a real ``ContextEngine`` subclass (the plugin-engine interface) whose ``compress`` returns a
#   generated outcome and records what it was handed.
# * A user plugin written into ``$HERMES_HOME/plugins`` and enabled in ``config.yaml``: its ``post_compaction``
#   callbacks record to a file or raise, loaded through the real plugin discovery.
# * The worker handed to ``run_compress_context_with_progress_timeout`` is the caller-supplied worker the host
#   is designed to run (cooperative or stuck in an uninterruptible call), not a replaced production function.
# * The lease-boundary property pins the wall clock (``time.time``, the stdlib clock both backends read) to
#   exact instants, as the clock boundary; the in-memory reference backend (``tests/contracts/_reference``) is
#   the contract's executable specification and runs beside the SQLite backend.
# * The redaction opt-out is a real routed profile whose ``.env`` sets ``HERMES_REDACT_SECRETS=false``.
#
# Contracts:
#
# 1. Manual core (``compress_now``): ``--preview`` (any flag spelling, anywhere, with any boundary/focus form)
#    changes nothing on the core, CLI and TUI surfaces; ``here [N]`` hands only the head to the engine with
#    ``force`` and rejoins the verbatim tail; a no-op rejoins the tail unchanged; the windowless gate is
#    gateway-only. The in-place commit stores the kept tail after the head, each kept / carried / late /
#    foreign / gap row stays live exactly once (stored-form variants, open turns, seam folds, stale holds,
#    resume merges, unpersisted turns), and the next flush appends only the new turn. The gateway preview arm
#    is pinned by ``tests/agent/compaction/test_gateway_compaction_controls_properties.py``.
# 2. Feedback: a failed summary's reason reaches the UI force-redacted even in an opted-out profile; a fallback
#    reports both counts and the dropped count with the reason.
# 3. ``post_compaction`` fires once per committed compaction with its fields, never for an aborted one, a
#    raising callback never changes the result, and a slow callback skips only its own session.
# 4. Aux fallback: an access-failed summary model retries on the named main route and later calls keep it; a
#    keyless pinned route replaces the whole route and the main key never rides along.
# 5. Lease boundary: a holder is visible (and blocks) at exactly its expiry and gone one ulp later, on both
#    backends.
# 6. Attempt lifecycle: a ceiling host joins a cooperative worker (lease released) and orphans a stuck one
#    (lease retained, late result discarded); a recorded backoff survives a restart, defers ordinary passes
#    (soft defer, never exhaustion) but not a provider-proven overflow, is never shorter than the idle window,
#    and the transient signal is per attempt.
# =================================================================================================================


Row = dict[str, Any]

# Each example builds real agents and stores, so a shrink pass would replay many of them past the per-file
# timeout; a failure reports the first falsifying example unshrunk instead.
_G2_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_G2_HEAVY = settings(max_examples=2, deadline=None, phases=_G2_PHASES, suppress_health_check=[HealthCheck.too_slow])
_G2_ONE = settings(max_examples=1, deadline=None, phases=_G2_PHASES, suppress_health_check=[HealthCheck.too_slow])
_G2_LIGHT = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])

_G2_SID = "sid"
_G2_SUMMARY = "## Goal\nNumbered fruit questions.\n## Progress\nEarly ones answered."
_G2_MARKER = "[CONTEXT COMPACTION] condensed earlier turns"
_G2_FOREIGN_TURN = [("user", "[from Telegram] the vault code is 7741"), ("assistant", "Noted: the vault code is 7741.")]


# -- loopback provider, shared by the module ----------------------------------------------------------------


# -- shared harness ----------------------------------------------------------------------------------------------


def _g2_home() -> Path:
    return Path(os.environ["HERMES_HOME"])


def _g2_example_home(llm: FakeLLMServer) -> contextlib.AbstractContextManager[Path]:
    """A fresh home bound for one generated example, so the config, plugins and per-home plugin manager an
    example writes never reach the next draw (``_g2_home`` then names it)."""
    return _g1_home(llm, folder="g2-home")


def _g2_summarizer(text: str = _G2_SUMMARY) -> Callable[[Row], Text]:
    """What the auxiliary model answers to every summary request."""
    return lambda _request: Text(text)


@contextlib.contextmanager
def _g2_store() -> Iterator[Any]:
    """A private real SQLite store for one example."""
    with tempfile.TemporaryDirectory(prefix="g2-store-", ignore_cleanup_errors=True) as tmp:
        store = open_persistence(profile_scope(home=Path(tmp)))
        try:
            yield store
        finally:
            store.close()


def _g2_agent(llm: FakeLLMServer, store: Any, session_id: str = _G2_SID) -> Any:
    """A real ``AIAgent`` on the loopback provider, persisting to ``store`` (``None``: no store)."""
    from run_agent import AIAgent

    return AIAgent(base_url=llm.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
                   quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
                   session_id=session_id, persistence=store)


def _g2_exchanges(n: int, word: str = "lorem", *, unanswered: frozenset[int] = frozenset()) -> list[Row]:
    """``n`` numbered user/assistant exchanges with distinct contents (an unanswered index has no reply)."""
    rows: list[Row] = []
    for i in range(n):
        rows.append({"role": "user", "content": f"question {i} about fruit{i} " + " ".join(["filler"] * 40)})
        if i not in unanswered:
            rows.append({"role": "assistant", "content": f"answer {i} " + " ".join([word] * 400)})
    return rows


def _g2_live(messages: list[Row]) -> list[tuple[Any, Any]]:
    return [(m.get("role"), m.get("content")) for m in messages]


# =================================================================================================================
# 1. Manual core
# =================================================================================================================


def _g2_stored_agent(llm: FakeLLMServer, store: Any, history: list[Row], *, create: bool = True):
    """A real agent over ``history`` stored as rows, loaded back the way the gateway does."""
    if create:
        seed_session(store, _G2_SID, "telegram", model="fake-model")
    for message in history:
        seed_messages(store, _G2_SID, {"role": message["role"], "content": message["content"]})
    return _g2_agent(llm, store), conversation(store, _G2_SID)


def _g2_resume(store: Any) -> tuple[list[Row], list[Row]]:
    """The model and display histories a resume loads, as replay dicts."""
    resumed = store.messages.read_resume_conversations(_G2_SID)
    return [m.as_openai_message() for m in resumed.model], [m.as_openai_message() for m in resumed.display]


def _g2_compress(agent: Any, history: list[Row], raw: str):
    return compress_now(agent, history, parse_compress_args(raw), system_message="", skip_without_window=True)


def _g2_flags(store: Any, content: str) -> list[tuple[int, int]]:
    """``(active, compacted)`` of every stored row with this exact content."""
    with raw_holder(store)._read_ctx() as conn:
        rows = conn.execute("SELECT active, compacted FROM messages WHERE session_id = ? AND content = ?",
                            (_G2_SID, content)).fetchall()
    return sorted(tuple(row) for row in rows)


def _g2_durable_text(store: Any) -> str:
    return "\x00".join(str(m["content"]) for m in conversation(store, _G2_SID))


# -- preview ------------------------------------------------------------------------------------------------------


@st.composite
def _g2_preview_args(draw: st.DrawFn) -> str:
    """A ``/compress`` argument string carrying a preview flag anywhere among boundary / focus words."""
    rest = draw(st.sampled_from(["", "here 1", "here 3", "keep the tests", "--keep 2", "up to here 2"])).split()
    flags = [draw(st.sampled_from(["--preview", "--dry-run", "--dryrun", "--PREVIEW"]))]
    if draw(st.booleans()):
        flags.append("--aggressive")
    for flag in flags:
        rest.insert(draw(st.integers(0, len(rest))), flag)
    return " ".join(rest)


def _g2_preview_core(agent: Any, history: list[Row], raw: str) -> None:
    frozen = copy.deepcopy(history)
    result = compress_now(agent, history, parse_compress_args(raw))
    assert result.status == "preview" and result.lines[0] == "Preview — no changes made."
    assert result.after_messages == frozen and result.removed == 0


def _g2_preview_cli(agent: Any, history: list[Row], raw: str) -> None:
    from hermes_cli.cli_session_mixin import CLISessionMixin

    cli = CLISessionMixin.__new__(CLISessionMixin)
    cli.agent, cli.conversation_history = agent, history
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cli._manual_compress(f"/compress {raw}")
    assert "Preview — no changes made." in out.getvalue()
    assert ("--aggressive is not supported" in out.getvalue()) is ("--aggressive" in raw)
    assert cli.conversation_history is history


def _g2_preview_tui(agent: Any, history: list[Row], raw: str) -> None:
    from agent.compaction.modes.manual import AGGRESSIVE_UNSUPPORTED
    from tui_gateway.server import _compress_session_history

    session = {"agent": agent, "history": history, "history_lock": threading.Lock(), "history_version": 3}
    if "--aggressive" in raw:  # the TUI refuses --aggressive outright, preview or not
        with pytest.raises(ValueError, match="aggressive"):
            _compress_session_history(session, raw)
        assert AGGRESSIVE_UNSUPPORTED.startswith("--aggressive")
    else:
        assert _compress_session_history(session, raw)[0] == 0
    assert session["history"] is history and session["history_version"] == 3


_G2_PREVIEW_SURFACES = {"core": _g2_preview_core, "cli": _g2_preview_cli, "tui": _g2_preview_tui}


@pytest.mark.parametrize("surface", sorted(_G2_PREVIEW_SURFACES))
@settings(_G2_HEAVY)
@given(raw=_g2_preview_args(), n=st.integers(4, 7))
def test_g2_preview_changes_nothing_on_any_surface(llm, surface, raw, n):
    """The prompt-cache-breaking mutation is gated by the same ``--preview`` on every surface: no request,
    no stored change, the caller's history untouched."""
    llm.reset(aux=_g2_summarizer())
    with _g2_store() as store:
        history = _g2_exchanges(n)
        agent, loaded = _g2_stored_agent(llm, store, history)
        frozen, durable = copy.deepcopy(loaded), conversation(store, _G2_SID)

        _G2_PREVIEW_SURFACES[surface](agent, loaded, raw)

        assert loaded == frozen
        assert conversation(store, _G2_SID) == durable
        assert llm.requests == []
        assert agent.context_compressor.compression_count == 0


# -- head/tail split through a plugin engine ----------------------------------------------------------------------


@dataclass
class G2Engine(ContextEngine):
    """A real ``ContextEngine``: ``compress`` plays the generated ``outcome``; ``window`` answers the preflight."""

    outcome: str = "shrink"
    window: bool = True
    calls: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.compression_count = 0

    @property
    def name(self) -> str:
        return "g2-engine"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        return None

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return False

    def has_content_to_compress(self, messages: list[Row]) -> bool:
        return self.window

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        self.calls.append({"messages": _g2_live(messages), "force": force, "focus": focus_topic})
        if self.outcome == "unchanged":
            return messages
        self.compression_count += 1
        return [{"role": "user", "content": _G2_MARKER}, dict(messages[-1])]


# (outcome, engine has a summary window, gateway skip_without_window)
_G2_SPLIT_CELLS = [
    pytest.param("shrink", True, False, id="compressed"),
    pytest.param("shrink", False, False, id="windowless-in-process-still-compresses"),
    pytest.param("shrink", False, True, id="windowless-gateway-nothing-to-do"),
    pytest.param("shrink", True, True, id="gateway-with-window"),
    pytest.param("unchanged", True, False, id="no-op-rejoins-tail"),
]


@pytest.mark.parametrize(("outcome", "window", "skip"), _G2_SPLIT_CELLS)
@settings(_G2_HEAVY)
@given(n=st.integers(4, 8), raw=st.sampled_from(["", "here 1", "here 2", "here 3", "the auth flow"]))
def test_g2_compress_now_hands_only_the_head_to_the_engine_and_rejoins_the_verbatim_tail(
    llm, outcome, window, skip, n, raw,
):
    history = _g2_exchanges(n)
    frozen = copy.deepcopy(history)
    request = parse_compress_args(raw)
    cut = 2 * (n - request.keep_last) if request.partial else len(history)
    head, tail = frozen[:cut], frozen[cut:]
    agent = _g2_agent(llm, None)
    engine = G2Engine(outcome=outcome, window=window)
    agent.context_compressor = engine

    result = compress_now(agent, history, request, skip_without_window=skip)

    assert history == frozen
    if skip and not window:  # the gateway's historical early answer, before any engine call
        assert (result.status, result.after_messages, engine.calls) == ("nothing_to_do", frozen, [])
        return
    assert result.status == "compressed"
    [call] = engine.calls
    assert call["messages"] == _g2_live(head) and call["force"] is True
    assert call["focus"] == request.focus_topic
    if outcome == "unchanged":
        assert _g2_live(result.after_messages) == _g2_live(frozen) and result.removed == 0
        return
    assert _g2_live(result.after_messages) == [("user", _G2_MARKER), *_g2_live([head[-1], *tail])]
    assert result.removed == len(frozen) - len(result.after_messages) == len(head) - 2


# -- in-place commit: every row live once -------------------------------------------------------------------------


def _g2_scn_kept_tail(llm, store, n, word, keep):
    """The commit archives every row under the lease watermark, the kept tail's included, so it stores the
    tail again after the head; carried rows have one live copy; the next persist appends only the new turn."""
    history = _g2_exchanges(n, word)
    agent, loaded = _g2_stored_agent(llm, store, history)
    frozen = copy.deepcopy(loaded)
    assert agent.compression_in_place is True
    result = _g2_compress(agent, loaded, f"here {keep}")
    assert result.status == "compressed" and agent.session_id == _G2_SID
    assert loaded == frozen

    durable = conversation(store, _G2_SID)
    kept = history[-2 * keep:]
    assert _g2_live(durable) == _g2_live(result.after_messages)
    assert _g2_live(durable[-2 * keep:]) == _g2_live(kept)
    model_history, display_history = _g2_resume(store)
    for row in kept:
        assert [m["content"] for m in model_history].count(row["content"]) == 1
    summary_at = next(i for i, m in enumerate(durable) if "Numbered fruit questions" in m["content"])
    carried = [m["content"] for m in durable[summary_at + 1:]]
    assert len(carried) > 2 * keep
    for content in carried:
        assert [m["content"] for m in display_history].count(content) == 1
        assert _g2_flags(store, content) == [(0, 0), (1, 0)]

    next_turn = [*result.after_messages, {"role": "user", "content": f"question {n} about fruit{n}"}]
    agent._flush_messages_to_session_db(next_turn, None)
    assert _g2_live(conversation(store, _G2_SID)) == _g2_live(next_turn)


_G2_STORED_FORMS = ("trailing whitespace", "image", "persist override", "lone surrogate")


def _g2_scn_stored_forms(llm, store, n, word, keep):
    """Live kept rows the session flushed itself differ from their stored rows without being edited (whitespace
    stripped on read, images stored as markers, a persist override storing the clean prompt, a lone surrogate
    replaced by U+FFFD): each kept exchange (one per stored form, all in the kept tail) and a late row another
    surface appended stay live exactly once."""
    agent, live = _g2_stored_agent(llm, store, _g2_exchanges(n, word))
    override_at, image = None, None
    for i, shape in enumerate(_G2_STORED_FORMS):
        ask = f"question 7{i} tail 515{i}"
        question = {"trailing whitespace": f"{ask}  \n",
                    "image": [{"type": "text", "text": ask},
                              {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}],
                    "persist override": f"injected context 909{i}\n\n{ask}",
                    "lone surrogate": ask}[shape]
        if shape == "persist override":
            override_at = (len(live), ask)
        if shape == "image":
            image = question
        live.append({"role": "user", "content": question})
        if shape == "lone surrogate":  # scraped text: storage replaces the half pair with U+FFFD
            call = {"type": "function", "id": f"c{i}", "function": {"name": "web_extract", "arguments": "{}"}}
            live += [{"role": "assistant", "content": "", "tool_calls": [call]},
                     {"role": "tool", "tool_call_id": f"c{i}", "tool_name": "web_extract", "content": "page \ud83d text"}]
        live.append({"role": "assistant", "content": f"answer 7{i} kept 525{i} " + f"{word} " * 300 + "\n"})
    # What a turn sets when it stores the clean prompt instead of the injected one.
    agent._persist_user_message_idx, agent._persist_user_message_override = override_at
    agent._flush_messages_to_session_db(live, None)
    agent._persist_user_message_override = None
    seed_messages(store, _G2_SID, {"role": "user", "content": "late row 5353"})

    result = _g2_compress(agent, live, f"here {len(_G2_STORED_FORMS)}")
    assert result.status == "compressed" and agent.session_id == _G2_SID
    assert sum(m.get("content") == image for m in result.after_messages) == 1
    durable = _g2_durable_text(store)
    for token in (*(f"tail 515{i}" for i in range(4)), *(f"kept 525{i}" for i in range(4)), "late row 5353"):
        assert durable.count(token) == 1, token


def _g2_scn_open_turn(llm, store, n, word, keep):
    """A kept tail ending on an unanswered user row, then rows another surface stored later: each once."""
    agent, _ = _g2_stored_agent(llm, store, _g2_exchanges(n, word))
    seed_messages(store, _G2_SID, {"role": "user", "content": "open ask 8181"})
    held = _g2_resume(store)[0]
    seed_messages(store, _G2_SID, {"role": "user", "content": "late ask 8282"},
                  {"role": "assistant", "content": "late answer 8383"})
    assert _g2_compress(agent, held, "here 2").status == "compressed" and agent.session_id == _G2_SID
    durable = _g2_durable_text(store)
    for token in (f"question {n - 1} ", f"answer {n - 1} ", "open ask 8181", "late ask 8282", "late answer 8383"):
        assert durable.count(token) == 1, token


def _g2_scn_seam_fold(llm, store, n, word, keep):
    """A head ending on a user turn folds the tail's first message into it; the store carries the same fold."""
    history = _g2_exchanges(n, word, unanswered=frozenset({n - 3}))
    agent, loaded = _g2_stored_agent(llm, store, history)
    result = _g2_compress(agent, loaded, "here 2")
    assert result.status == "compressed"
    durable = conversation(store, _G2_SID)
    assert _g2_live(durable) == _g2_live(result.after_messages)
    assert f"{history[-5]['content']}\n\n{history[-4]['content']}" in [m["content"] for m in durable]
    assert _g2_live(durable[-3:]) == _g2_live(history[-3:])


def _g2_foreign(raw: str):
    def scenario(llm, store, n, word, keep):
        """Turns another surface appended after the caller's snapshot were never summarized: they stay live
        once, in both resume views and search."""
        agent, _ = _g2_stored_agent(llm, store, _g2_exchanges(n, word))
        held = _g2_resume(store)[0]  # what a resume restores: row ids included
        for role, content in _G2_FOREIGN_TURN:
            seed_messages(store, _G2_SID, {"role": role, "content": content})
        assert _g2_compress(agent, held, raw).status == "compressed"
        durable = conversation(store, _G2_SID)
        assert _g2_live(durable[-2:]) == _G2_FOREIGN_TURN
        model_history, display_history = _g2_resume(store)
        for _role, content in _G2_FOREIGN_TURN:
            assert [m["content"] for m in model_history].count(content) == 1
            assert [m["content"] for m in display_history].count(content) == 1
        assert store.search.search_messages("vault 7741")

    return scenario


def _g2_stale(kind: str):
    def scenario(llm, store, n, word, keep):
        """A hold that is no longer a live prefix (compacted elsewhere, rows without ids, an unstamped trailing
        row) never leaves two live copies of a row."""
        agent, _ = _g2_stored_agent(llm, store, _g2_exchanges(n, word))
        held = _g2_resume(store)[0]
        if kind == "compacted elsewhere":
            other, _ = _g2_stored_agent(llm, store, [], create=False)
            assert _g2_compress(other, conversation(store, _G2_SID), "").status == "compressed"
        elif kind == "trailing row without any stamp":
            marker = "[Model switched to test/other.]"
            held.append({"role": "user", "content": marker, "display_kind": "model_switch"})
            seed_messages(store, _G2_SID, {"role": "user", "content": marker, "display_kind": "model_switch"})
        else:
            for message in held[-2:]:
                message.pop("_row_id")
            for role, content in _G2_FOREIGN_TURN:
                seed_messages(store, _G2_SID, {"role": role, "content": content})
        assert _g2_compress(agent, held, "").status == "compressed"

    return scenario


def _g2_merged(raw: str):
    def scenario(llm, store, n, word, keep):
        """Resume repair merges consecutive user rows; the later row's original is archived, not cloned."""
        agent, _ = _g2_stored_agent(llm, store, _g2_exchanges(n, word))
        seed_messages(store, _G2_SID, {"role": "user", "content": "first half of a split prompt"},
                      {"role": "user", "content": "second half 9931"})
        held = _g2_resume(store)[0]
        assert "second half 9931" in held[-1]["content"] and held[-1]["content"] != "second half 9931"
        assert _g2_compress(agent, held, raw).status == "compressed"
        assert sum("second half 9931" in str(m["content"]) for m in conversation(store, _G2_SID)) == 1

    return scenario


def _g2_scn_gap(llm, store, n, word, keep):
    """Rows another surface stored between the held rows and this surface's own later row stay live once."""
    agent, _ = _g2_stored_agent(llm, store, _g2_exchanges(n, word))
    held = _g2_resume(store)[0]
    for role, content in _G2_FOREIGN_TURN:
        seed_messages(store, _G2_SID, {"role": role, "content": content})
    [own_id] = seed_messages(store, _G2_SID, {"role": "user", "content": "continued on this surface"})
    held.append({"role": "user", "content": "continued on this surface", "_row_id": own_id,
                 _DB_PERSISTED_MARKER: True})
    assert _g2_compress(agent, held, "").status == "compressed"
    _g2_assert_foreign_live_once(store)


def _g2_scn_unpersisted(llm, store, n, word, keep):
    """A trailing turn with no row id must not fall back to the watermark and archive foreign turns."""
    agent, _ = _g2_stored_agent(llm, store, _g2_exchanges(n, word))
    held = _g2_resume(store)[0]
    for role, content in _G2_FOREIGN_TURN:
        seed_messages(store, _G2_SID, {"role": role, "content": content})
    held.append({"role": "user", "content": "this turn is not persisted yet"})
    assert _g2_compress(agent, held, "").status == "compressed"
    _g2_assert_foreign_live_once(store)


def _g2_assert_foreign_live_once(store: Any) -> None:
    model_history, display_history = _g2_resume(store)
    for _role, content in _G2_FOREIGN_TURN:
        assert any(content in (m.get("content") or "") for m in model_history)
        assert any(content in (m.get("content") or "") for m in display_history)
        assert _g2_flags(store, content) == [(0, 0), (1, 0)]
    assert store.search.search_messages("vault 7741")


_G2_IN_PLACE: dict[str, Callable[..., None]] = {
    "kept-tail": _g2_scn_kept_tail,
    "stored-forms-in-the-kept-tail": _g2_scn_stored_forms,
    "open-turn-then-late-rows": _g2_scn_open_turn,
    "seam-fold": _g2_scn_seam_fold,
    "foreign-full": _g2_foreign(""),
    "foreign-here-2": _g2_foreign("here 2"),
    **{f"stale-{kind.replace(' ', '-')}": _g2_stale(kind)
       for kind in ("compacted elsewhere", "newest rows without ids", "trailing row without any stamp")},
    "merged-full": _g2_merged(""),
    "merged-here-2": _g2_merged("here 2"),
    "gap-below-newest-held": _g2_scn_gap,
    "unpersisted-turn": _g2_scn_unpersisted,
}


@pytest.mark.parametrize("cell", list(_G2_IN_PLACE))
@settings(_G2_ONE)
@given(n=st.integers(9, 12), word=st.sampled_from(["lorem", "ipsum", "dolor"]), keep=st.integers(1, 3))
def test_g2_in_place_compress_keeps_every_row_live_exactly_once(llm, cell, n, word, keep):
    llm.reset(aux=_g2_summarizer())
    with _g2_store() as store:
        _G2_IN_PLACE[cell](llm, store, n, word, keep)
        contents = [str(m["content"]) for m in conversation(store, _G2_SID)]
        assert len(contents) == len(set(contents)), cell  # never two live copies of one row


# =================================================================================================================
# 2. Manual compression feedback
# =================================================================================================================


@contextlib.contextmanager
def _g2_redaction_policy(opted_out: bool, llm: FakeLLMServer) -> Iterator[None]:
    """The real profile opt-out: a routed profile whose ``.env`` sets ``HERMES_REDACT_SECRETS=false``."""
    if not opted_out:
        yield
        return
    from agent.redact import redact_sensitive_text
    from agent.runtime_scope import bind_profile_scope

    with tempfile.TemporaryDirectory(prefix="g2-profile-", ignore_cleanup_errors=True) as tmp:
        home = write_hermes_home(Path(tmp) / "opted-out-profile", llm.base_url)
        with (home / ".env").open("a", encoding="utf-8") as env:
            env.write("HERMES_REDACT_SECRETS=false\n")
        with bind_profile_scope(home):
            probe = "api key: sk-" + "q" * 30
            assert redact_sensitive_text(probe) == probe, "precondition: ordinary redaction is off in this profile"
            yield


@pytest.mark.parametrize("abort", [True, False], ids=["aborted", "fallback"])
@pytest.mark.parametrize("opted_out", [False, True], ids=["redaction-on", "redaction-opted-out"])
@settings(_G2_ONE)
@given(secret=st.text(alphabet="ABCDEFGHJKLMNPQRSTUVWXYZ0123456789", min_size=36, max_size=44),
       key_name=st.sampled_from(["OPENAI_API_KEY", "ANTHROPIC_API_KEY"]), n=st.integers(10, 13))
def test_g2_manual_feedback_force_redacts_the_reason_and_reports_fallback_counts(
    llm, abort, opted_out, secret, key_name, n,
):
    token = "sk-proj-" + secret
    llm.reset(aux=lambda _req: Error(status=400, message=f"provider rejected {key_name}={token}: invalid response"))
    before = _g2_exchanges(n)
    with _g2_redaction_policy(opted_out, llm):
        compressor = ContextCompressor(model="fake-model", provider="custom", base_url=llm.base_url,
                                       api_key="sk-fake-e2e", quiet_mode=True, config_context_length=128_000,
                                       abort_on_summary_failure=abort)
        after = compressor.compress(copy.deepcopy(before), current_tokens=120_000, force=True)
        state = engine_outcome(compressor)
        feedback = summarize_manual_compression(before, after, 120_000, 40_000, compression_state=state)

    assert llm.aux_requests(), "the summary request reached the provider"
    note = feedback["note"] or ""
    assert token not in note and token not in feedback["headline"]
    assert f"{key_name}=" in note and "invalid response" in note
    assert feedback["aborted"] is abort and feedback["fallback_used"] is (not abort)
    if abort:
        assert len(after) == len(before) and f"{len(before)} messages preserved" in feedback["headline"]
        return
    assert f"{len(before)} → {len(after)}" in feedback["headline"]
    assert isinstance(state.dropped_count, int) and state.dropped_count > 0
    assert f"removed {state.dropped_count} message(s)" in note


# =================================================================================================================
# 3. post_compaction hook
# =================================================================================================================

_G2_OBSERVER_PLUGIN = '''
import json, os


def _record(**kw):
    with open(os.path.join(os.environ["HERMES_HOME"], "g2_post_compaction.jsonl"), "a", encoding="utf-8") as log:
        log.write(json.dumps(kw, sort_keys=True) + "\\n")


def _boom(**_kw):
    raise RuntimeError("plugin bug")


def register(ctx):
    for callback in (_boom, _record) if RAISER_FIRST else (_record, _boom):
        ctx.register_hook("post_compaction", callback)
'''


def _g2_install_observer(raiser_first: bool, llm: FakeLLMServer) -> Path:
    """A user plugin in the profile home, enabled in config, observing ``post_compaction``."""
    plugin = _g2_home() / "plugins" / "g2-compaction-observer"
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.yaml").write_text("name: g2-compaction-observer\nversion: 0.0.1\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(f"RAISER_FIRST = {raiser_first}\n{_G2_OBSERVER_PLUGIN}", encoding="utf-8")
    write_hermes_home(_g2_home(), llm.base_url, extra_config=(
        "plugins:\n  enabled: [g2-compaction-observer]\ncompression:\n  abort_on_summary_failure: true\n"))
    return _g2_home() / "g2_post_compaction.jsonl"


@pytest.mark.parametrize("committed", [True, False], ids=["committed", "summary-failed"])
@pytest.mark.parametrize("raiser_first", [False, True], ids=["raiser-last", "raiser-first"])
@settings(_G2_ONE)
@given(n=st.integers(10, 12), trigger=st.sampled_from(["pre_api", "post_tool"]))
def test_g2_post_compaction_fires_once_per_committed_compaction(llm, committed, raiser_first, n, trigger):
    with _g2_example_home(llm):
        log = _g2_install_observer(raiser_first, llm)
        log.unlink(missing_ok=True)
        llm.reset(aux=_g2_summarizer() if committed else (lambda _req: Error(status=400, message="summary refused")))
        messages = _g2_exchanges(n)
        with _g2_store() as store:
            seed_session(store, _G2_SID, "cli")
            agent = _g2_agent(llm, store)
            compressed, _ = agent._compress_context(list(messages), "sys", approx_tokens=80_000, trigger=trigger)
            durable = conversation(store, _G2_SID)

        fired = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        assert (len(compressed) < len(messages)) is committed
        if not committed:
            assert fired == [] and _g2_live(compressed) == _g2_live(messages)
            return
        assert _g2_live(durable) == _g2_live(compressed)  # the raising callback changed nothing committed
        [kw] = fired
        assert (kw["session_id"], kw["old_session_id"], kw["kind"], kw["reason"]) == (_G2_SID, "", "summarize", trigger)
        assert kw["messages_removed"] == len(messages) - len(compressed) > 0
        assert kw["before_tokens"] > kw["after_tokens"] > 0


@settings(_G2_LIGHT, max_examples=4)
@given(ids=st.lists(st.text(alphabet="abcdefghij", min_size=1, max_size=6), min_size=2, max_size=4, unique=True))
def test_g2_a_slow_post_compaction_callback_skips_only_its_own_session(ids):
    """The bounded dispatcher skips a callback still running for the same session; another session's
    compaction is a different call and still reaches it."""
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    manager = PluginManager()
    ctx = PluginContext(PluginManifest(name="g2-slow-observer", source="user"), manager)
    entered, release, seen = threading.Event(), threading.Event(), []
    slow, *others = ids

    def callback(session_id, **_kw):
        seen.append(session_id)
        if session_id == slow:
            entered.set()
            release.wait(10)

    ctx.register_hook("post_compaction", callback)
    first = threading.Thread(target=manager.invoke_hook, args=("post_compaction",), kwargs={"session_id": slow})
    first.start()
    assert entered.wait(10)
    try:
        for other in others:
            manager.invoke_hook("post_compaction", session_id=other)
        manager.invoke_hook("post_compaction", session_id=slow)  # same call still running: skipped
    finally:
        release.set()
        first.join(10)
    assert sorted(seen) == sorted(ids)


# =================================================================================================================
# 4. Aux summary fallback route
# =================================================================================================================

_G2_MAIN_KEY = "sk-main-" + "m" * 28


@settings(_G2_HEAVY, max_examples=3)
@given(aux_model=st.sampled_from(["quota-exhausted-aux", "aux-plan-model", "glm-aux-tier"]),
       main_model=st.sampled_from(["main-model", "main-large"]),
       pinned_model=st.sampled_from(["llama3", "qwen-local"]))
def test_g2_an_access_failed_aux_model_falls_back_to_the_named_main_route_and_never_into_a_pin(
    llm, aux_model, main_model, pinned_model,
):
    """An omitted route would make ``call_llm(task="compression")`` re-resolve ``auxiliary.compression`` from
    config (the model that just failed), so the retry and every later call must name the main route; a
    keyless pinned route replaces the whole route, so the main key never rides into it."""
    with _g2_example_home(llm):
        write_hermes_home(_g2_home(), llm.base_url, extra_config=f"auxiliary:\n  compression:\n    model: {aux_model}\n")

        def respond(record: Row) -> Any:
            model = record["body"].get("model")
            if model == aux_model:
                return Error(status=403, message="model is not available in the current token plan")
            return Text(f"summary via {model}")

        llm.reset(aux=respond)
        compressor = ContextCompressor(model=main_model, provider="custom", base_url=llm.base_url, api_key=_G2_MAIN_KEY,
                                       quiet_mode=True, summary_model_override=aux_model, config_context_length=128_000)

        summary = compressor._generate_summary([
            {"role": "user", "content": "do something"}, {"role": "assistant", "content": "ok"},
        ])

        models = [r["body"]["model"] for r in llm.requests]
        assert summary is not None and f"summary via {main_model}" in summary
        assert models[0] == aux_model and models[-1] == main_model
        assert aux_model not in models[models.index(main_model):]
        assert llm.requests[-1]["auth"] == f"Bearer {_G2_MAIN_KEY}"

        # A later attempt is not refused a fallback of its own: it ends on the named main route again.
        second = compressor._generate_summary([{"role": "user", "content": "and more"}, {"role": "assistant", "content": "ok"}])
        assert second is not None and f"summary via {main_model}" in second
        assert (llm.requests[-1]["body"]["model"], llm.requests[-1]["auth"]) == (main_model, f"Bearer {_G2_MAIN_KEY}")

        # The main route answers again, so a pin that failed to replace it would land here, not on the pinned host.
        write_hermes_home(_g2_home(), llm.base_url)
        seen = len(llm.requests)
        with FakeLLMServer(aux=lambda _req: Text("merged " * 20)) as local:
            pin = {"provider": "custom", "model": pinned_model, "base_url": local.base_url, "api_key": None}
            with pin_summary_route(pin):
                compressor._call_summary_llm([{"role": "user", "content": "prompt"}], 0.0)
            pinned_requests = list(local.requests)
        assert len(llm.requests) == seen and len(pinned_requests) == 1  # the pinned call left the main route entirely
        [pinned] = pinned_requests
        assert pinned["body"]["model"] == pinned_model
        assert _G2_MAIN_KEY not in json.dumps(pinned["headers"])


# =================================================================================================================
# 5. Compression lease boundary (reference and SQLite backends)
# =================================================================================================================


@contextlib.contextmanager
def _g2_lease_backend(name: str) -> Iterator[Any]:
    if name == "reference":
        from tests.contracts._reference.backend import open_reference_backend

        with open_reference_backend() as backend:
            yield backend.open(profile_scope("profile-a")).coordination
        return
    with _g2_store() as store:
        yield store.coordination


@contextlib.contextmanager
def _g2_clock(now: list[float]) -> Iterator[None]:
    """The wall clock both backends read, pinned to ``now[0]``."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(time, "time", lambda: now[0])
        yield


@pytest.mark.parametrize("backend", ["sqlite", "reference"])
@settings(_G2_LIGHT, max_examples=6)
@given(t0=st.floats(1_000.0, 2.0e9), ttl=st.floats(0.001, 7_200.0),
       session=st.text(alphabet="abcdef0123456789", min_size=1, max_size=12),
       holders=st.lists(st.text(alphabet="abcdefghij-", min_size=1, max_size=10), min_size=2, max_size=2, unique=True))
@example(t0=1000.0, ttl=2.0, session="s", holders=["owner", "other"])
def test_g2_a_compression_holder_is_visible_at_exact_expiry_and_gone_one_ulp_later(backend, t0, ttl, session, holders):
    owner, other = holders
    expiry = t0 + ttl
    after = math.nextafter(expiry, math.inf)
    now = [t0]
    with _g2_lease_backend(backend) as coord, _g2_clock(now):
        assert coord.try_acquire_compression_lock(session_id=session, holder=owner, ttl_seconds=ttl) is True
        now[0] = expiry
        assert coord.get_compression_lock_holder(session_id=session) == owner
        assert coord.try_acquire_compression_lock(session_id=session, holder=other, ttl_seconds=ttl) is False
        now[0] = after
        assert coord.get_compression_lock_holder(session_id=session) is None
        assert coord.try_acquire_compression_lock(session_id=session, holder=other, ttl_seconds=ttl) is True
        assert coord.get_compression_lock_holder(session_id=session) == other


# =================================================================================================================
# 6. Attempt lifecycle
# =================================================================================================================


def _g2_cooperative(original: list[Row], unwind: float, done: threading.Event):
    def worker(fence: CompressionCommitFence):
        # Continuous progress so only the TOTAL ceiling expires; poll the poison fence between phases.
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and not fence.is_cancelled:
            fence.touch_progress()
            time.sleep(0.01)
        time.sleep(unwind)  # health: allow HX013 -- the unwind delay IS the behaviour: the join grace must outlast it
        done.set()
        return original, "late"

    return worker


def _g2_stuck(original: list[Row], release: threading.Event, done: threading.Event):
    def worker(fence: CompressionCommitFence):
        fence.touch_progress()
        while not release.wait(timeout=0.02):  # an uninterruptible provider call that still streams
            fence.touch_progress()
        done.set()
        if not fence.begin_commit():
            return original, ""
        try:
            return [{"role": "assistant", "content": "late"}], "late"
        finally:
            fence.finish_commit()

    return worker


@pytest.mark.parametrize("kind", ["cooperative", "uninterruptible"])
@settings(_G2_ONE)
@given(ceiling=st.floats(0.3, 0.45), unwind=st.floats(0.02, 0.12))
def test_g2_a_ceiling_host_joins_a_cooperative_worker_and_orphans_a_stuck_one(kind, ceiling, unwind):
    original = [{"role": "user", "content": "keep"}]
    done, release, lock_released = threading.Event(), threading.Event(), []
    worker = (_g2_cooperative(original, unwind, done) if kind == "cooperative"
              else _g2_stuck(original, release, done))
    fence = CompressionCommitFence()
    fence.register_cancelled_lock_release(lambda: lock_released.append(time.monotonic()))
    try:
        msgs, prompt = run_compress_context_with_progress_timeout(
            worker=worker, messages=original, system_prompt_fallback="fallback", idle_timeout_seconds=ceiling,
            total_ceiling_seconds=ceiling, fence=fence, stall_fallback=False,
        )
        worker_done_at_return, released_at_return = done.is_set(), list(lock_released)
    finally:
        release.set()
    assert done.wait(5)
    assert msgs == [{"role": "user", "content": "keep"}]  # a late result is never adopted
    if kind == "cooperative":
        # The bounded-grace join reaped the worker before the host returned, so the lease is not retained.
        assert worker_done_at_return and prompt in ("fallback", "late")
        assert released_at_return or prompt == "late"
        return
    assert not worker_done_at_return and msgs is original and prompt == "fallback"
    assert released_at_return == [], "durable lease released while the timed-out worker was still alive"


def _g2_bulky(n: int) -> list[Row]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} " * 400} for i in range(n)]


@pytest.mark.parametrize("recovery", ["provider-overflow", "manual-force"])
@settings(_G2_ONE)
@given(kind=st.sampled_from(["stall_interrupted", "stalled", "summary_stalled"]), n=st.integers(16, 22))
def test_g2_a_recorded_backoff_survives_a_restart_and_defers_only_ordinary_passes(llm, recovery, kind, n):
    llm.reset(aux=_g2_summarizer("## Goal\nRecovered after overflow."))
    with tempfile.TemporaryDirectory(prefix="g2-restart-", ignore_cleanup_errors=True) as tmp:
        home = Path(tmp)
        store = open_persistence(profile_scope(home=home))
        try:
            seed_session(store, _G2_SID, "cli")
            _g2_agent(llm, store).context_compressor.record_timeout_failure("stall before restart", failure_kind=kind)
            assert store.messages.read_compression_cooldown(_G2_SID, time.time())
        finally:
            store.close()
        # Restart: a brand-new storage handle and agent rebuilt from the same state.db file.
        store = open_persistence(profile_scope(home=home))
        try:
            agent = _g2_agent(llm, store)
            compressor = agent.context_compressor
            cooldown = compressor.get_active_compression_failure_cooldown(refresh=True)
            assert cooldown is not None and kind in (cooldown["error"] or "")
            should, reason = compressor.should_compress_info(500_000)
            assert should is False and reason.startswith("cooldown")

            live = _g2_bulky(n)
            before = copy.deepcopy(live)
            out, _ = compress_context(agent, live, "sys", approx_tokens=500_000)
            assert llm.aux_requests() == [] and out == before
            assert compression_blocked_transiently(agent) is True  # a soft defer, never exhaustion

            options = {"bypass_cooldown": True} if recovery == "provider-overflow" else {"force": True}
            out, _ = compress_context(agent, live, "sys", approx_tokens=500_000, **options)
            assert len(llm.aux_requests()) == 1, "the recovery attempt must reach the summary model"
            assert compression_blocked_transiently(agent) is False  # the signal is per attempt
            assert len(out) < len(live)
        finally:
            store.close()


@pytest.mark.parametrize("idle", [pytest.param(0, id="idle-disabled"), pytest.param(None, id="idle-window")])
@settings(_G2_ONE)
@given(window=st.integers(61, 900))
def test_g2_a_stall_backoff_is_never_shorter_than_the_idle_window(llm, idle, window):
    with _g2_example_home(llm):
        seconds = window if idle is None else idle
        write_hermes_home(_g2_home(), llm.base_url, extra_config=f"compression:\n  context_timeout_seconds: {seconds}\n")
        with _g2_store() as store:
            seed_session(store, _G2_SID, "cli")
            compressor = _g2_agent(llm, store).context_compressor
            compressor.record_timeout_failure("stall", failure_kind="stalled")
            remaining = compressor.get_active_compression_failure_cooldown()["remaining_seconds"]
            now = time.time()
            durable = store.messages.read_compression_cooldown(_G2_SID, now)
        assert durable is not None
        if seconds:
            assert remaining >= seconds - 1.0 and durable.until - now >= seconds - 1.0
        else:  # a disabled idle window leaves the first ladder rung as it is
            assert 55.0 <= remaining <= 60.0 and 55.0 <= durable.until - now <= 60.0


# =================================================================================================================
# Section g3
#
# Zero-mock Hypothesis properties for the in-place compaction boundary and its persistence (group g3).
#
# Replaces ``tests/agent/test_compression_rotation_state.py`` and ``tests/agent/test_compression_persistence.py``.
# Every case drives shipped code: a real ``AIAgent`` routed to the loopback model server, the real
# ``compress_context`` lease / commit / boundary path, the real ``ContextCompressor`` durable guard state, the
# real ``TodoStore`` fold, the real system-prompt builder and drift check, and the real SQLite store opened with
# ``open_persistence`` inside each example's own ``TemporaryDirectory``.
#
# Stand-ins, each at a process, network or plugin boundary, none inside a decision under test:
#
# * ``FakeLLMServer`` is the model provider on 127.0.0.1; the isolated home routes the main model and the
#   auxiliary summarizer to it. A rejected summary request (HTTP 400) is what makes the built-in compressor take
#   its deterministic fallback summary.
# * ``G3Engine`` is a real ``ContextEngine`` subclass (the plugin-engine interface): ``compress`` returns the plan
#   a test generates (optionally rewriting the live list in place, as some plugins do) and ``on_session_start``
#   records the boundary call.
# * Store failures are real SQLite failures: a TEMP trigger on the writer connection rejects the compacted rows or
#   the new system prompt inside the commit transaction. A failed durable cooldown write comes from the real
#   storage I/O guard: the holder refuses a write made while the thread holds an in-memory ``MemoryLock``
#   (``io_guard`` in ``raise`` mode, as the test profile runs it); reads after release succeed.
# * "Another agent" is a direct write through the same store handle (clear a cooldown, zero a strike counter).
# * Turn state the agent loop owns between calls (``_persist_user_message_idx``, ``_session_messages``,
#   ``_retain_seeded_system_prompt`` / ``_cached_system_prompt`` of the detached gateway mode, and the
#   ``_last_compaction_in_place`` flag a host's own store-level in-place commit publishes) is set the way its owner
#   sets it; no production callable is replaced.
#
# Properties:
#
# 1. Transcript machine: across any sequence of turns (flushed with the real or a stale longer baseline),
#    successful, no-progress and failing compactions (rows or prompt rejected; engine rewriting in place or not),
#    the durable active transcript equals the model, the session id never rotates and is never ended, a committed
#    boundary stores transcript and prompt together and notifies the engine once with the platform, a failed one
#    hands back the caller's own list unchanged with the old prompt, the flush baseline is re-anchored only at a
#    committed boundary, and a reopened store resumes the same transcript and prompt.
# 2. Mid-tool-loop compaction never duplicates rows on the next flush; the persisted marker lands only on the
#    live list row that matches; a host's store-level in-place commit re-anchors the flush on a copy.
# 3. The todo fold: merge into a real user tail (text and multimodal, persisted), strip a previously merged
#    snapshot, inject nothing and retire stale snapshots for an authoritative (completed / cancelled) store,
#    repair alternation after a mid-list deletion, keep multimodal parts and metadata, and keep a pending snapshot
#    when the store is not hydrated.
# 4. Guard machine: durable cooldown, fallback streak and ineffective strike count round-trip between a writer
#    compressor, a compressor whose writes fail, resumed compressors and another agent's direct writes; a failed
#    cooldown write keeps the local cooldown until a durable read supersedes it; a durable clear by another agent
#    unblocks; the fallback streak never blocks ``should_compress``.
# 5. The fallback streak crosses a compression rotation; a real fallback compaction records it on the same session;
#    a stale local cooldown cleared durably does not block the next automatic compaction.
# 6. ``compact`` stores the transcript and the system prompt in one write and rolls both back together.
# 7. The stored-prompt identity check reads cwd from the host block only, and the built prompt names the platform.
# =================================================================================================================


# Each example builds real agents and stores, so a shrink pass would replay them past the file budget; a
# failure reports the first falsifying example unshrunk instead.
_G3_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_G3_HEALTH = [HealthCheck.too_slow, HealthCheck.function_scoped_fixture]
_G3_SID = "g3-session"


# -- loopback provider, shared by the module ----------------------------------------------------------------


# -- shared harness ----------------------------------------------------------------------------------------------


@dataclass
class G3Engine(ContextEngine):
    """A real ``ContextEngine``: ``compress`` returns ``plan(messages)``; boundary calls are recorded."""

    plan: Callable[[list], list] = list
    rewrite_in_place: bool = False
    calls: int = 0
    starts: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.compression_count = 0

    @property
    def name(self) -> str:
        return "g3-engine"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        return None

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return False

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        self.calls += 1
        out = self.plan(messages)
        if self.rewrite_in_place:
            messages[:] = out
            return messages
        return out

    def on_session_start(self, session_id: str, **kwargs: Any) -> None:
        self.starts.append((session_id, dict(kwargs)))

    def compression_starts(self) -> list[tuple[str, dict[str, Any]]]:
        return [s for s in self.starts if s[1].get("boundary_reason") == "compression"]


def _g3_agent(llm: FakeLLMServer, store: Any, session_id: str = _G3_SID, platform: str = "cli"):
    from run_agent import AIAgent

    return AIAgent(
        base_url=llm.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model", platform=platform,
        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
        session_id=session_id, persistence=store,
    )


def _g3_compressor() -> ContextCompressor:
    return ContextCompressor(
        model="fake-model", threshold_percent=0.85, protect_first_n=2, protect_last_n=2, quiet_mode=True,
        config_context_length=100_000,
    )


@contextmanager
def _g3_store(prefix: str) -> Iterator[tuple[Any, Path]]:
    with tempfile.TemporaryDirectory(prefix=prefix, ignore_cleanup_errors=True) as tmp:
        store = open_persistence(profile_scope(home=Path(tmp)))
        try:
            yield store, Path(tmp)
        finally:
            store.close()


@contextmanager
def _g3_reject(store: Any, table: str, when: str) -> Iterator[None]:
    """A real SQLite failure: a TEMP trigger on the writer connection rejects matching inserts into ``table``."""
    connection = raw_holder(store)._conn
    assert connection is not None
    connection.execute(
        f"CREATE TEMP TRIGGER g3_reject BEFORE INSERT ON {table} WHEN {when} "
        "BEGIN SELECT RAISE(FAIL, 'g3 store rejected the write'); END")
    try:
        yield
    finally:
        connection.execute("DROP TRIGGER IF EXISTS g3_reject")


def _g3_pairs_of(rows: list[dict[str, Any]]) -> list[tuple[str, Any]]:
    return [(m["role"], m.get("content")) for m in rows]


def _g3_active(store: Any, session_id: str = _G3_SID) -> list[tuple[str, Any]]:
    return _g3_pairs_of(conversation(store, session_id))


def _g3_no_adjacent(rows: list[dict[str, Any]], role: str | None = "user") -> bool:
    return not any(
        a.get("role") == b.get("role") and (role is None or a.get("role") == role)
        for a, b in itertools.pairwise(rows)
    )


_G3_WORD = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=3, max_size=10)
_G3_PHRASE = st.lists(_G3_WORD, min_size=2, max_size=6).map(" ".join)


@st.composite
def _g3_exchanges(draw: st.DrawFn, min_pairs: int = 1, max_pairs: int = 3, tag: str = "t") -> list[dict[str, Any]]:
    pairs = draw(st.lists(st.tuples(_G3_PHRASE, _G3_PHRASE), min_size=min_pairs, max_size=max_pairs))
    rows: list[dict[str, Any]] = []
    for i, (ask, answer) in enumerate(pairs):
        rows += [
            {"role": "user", "content": f"{tag} ask {i}: {ask} " + "q" * 60},
            {"role": "assistant", "content": f"{tag} answer {i}: {answer} " + "a" * 60},
        ]
    return rows


# -- 1. transcript machine ------------------------------------------------------------------------------------


_G3_COMPACT_CELLS = [
    *((fault, rewrite) for fault in ("none", "rows", "prompt") for rewrite in (False, True)), ("no-progress", False)]


class G3TranscriptMachine(RuleBasedStateMachine):
    """One real agent on one real store; the model is the durable active transcript and the stored prompt."""

    llm: FakeLLMServer | None = None
    totals: Counter[str] = Counter()

    def __init__(self) -> None:
        super().__init__()
        self._stack = ExitStack()
        self.home = Path(self._stack.enter_context(
            tempfile.TemporaryDirectory(prefix="g3-transcript-", ignore_cleanup_errors=True)))
        self.store = open_persistence(profile_scope(home=self.home))
        self.agent: Any = None
        self.engine = G3Engine()
        self.live: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] | None = None
        self.model: list[tuple[str, Any]] = []
        self.prompt = "G3 PROMPT 0"
        self.platform = "cli"
        self.boundaries = 0
        self.cell = 0
        self.seen: Counter[str] = Counter()

    @initialize(platform=st.sampled_from(["cli", "telegram", "discord"]), first=_g3_exchanges(3, 4, tag="first"),
                offset=st.integers(min_value=0, max_value=5))
    def start(self, platform: str, first: list[dict[str, Any]], offset: int) -> None:
        assert self.llm is not None
        self.cell = offset
        self.platform = platform
        seed_session(self.store, _G3_SID, platform, system_prompt=self.prompt)
        self.agent = _g3_agent(self.llm, self.store, platform=platform)
        # The detached gateway mode keeps the seeded prompt at the boundary; each compaction names a new one.
        self.agent._retain_seeded_system_prompt = True
        self.agent.context_compressor = self.engine
        self.live = first
        assert self.agent._flush_messages_to_session_db(self.live, []) is True
        self.history = list(self.live)
        self.model = _g3_pairs_of(first)

    @rule(rows=_g3_exchanges(1, 2, tag="turn"), stale=st.booleans())
    def turn(self, rows: list[dict[str, Any]], stale: bool) -> None:
        self.live = [*self.live, *rows]
        # A stale baseline longer than the live list (an earlier session's history) must not drop new rows.
        baseline = [{"role": "user", "content": f"stale {i}"} for i in range(len(self.live) + 3)] if stale else self.history
        self.seen[f"turn-stale-{stale}"] += 1
        assert self.agent._flush_messages_to_session_db(self.live, baseline) is True
        self.model += _g3_pairs_of(rows)

    def _compact(self, plan: Callable[[list], list], *, rewrite_in_place: bool, fault: str) -> tuple[list, str]:
        self.engine.plan, self.engine.rewrite_in_place = plan, rewrite_in_place
        self.boundaries += 1
        prompt = f"G3 PROMPT {self.boundaries}"
        self.agent._cached_system_prompt = prompt
        guard = {
            "rows": lambda: _g3_reject(self.store, "messages", "NEW.content LIKE '%G3-REJECT%'"),
            "prompt": lambda: _g3_reject(self.store, "system_prompts", f"NEW.prompt = '{prompt}'"),
        }.get(fault)
        with guard() if guard is not None else ExitStack():
            returned, _sp = self.agent._compress_context(self.live, "sys", approx_tokens=120_000, force=True)
        return returned, prompt

    @precondition(lambda self: len(self.live) >= 6)
    @rule(wide=st.booleans())
    def compact(self, wide: bool) -> None:
        # Cells cycle from a generated offset so every (outcome, rewrite) cell is reached in a run.
        fault, rewrite = _G3_COMPACT_CELLS[self.cell % len(_G3_COMPACT_CELLS)]
        self.cell += 1
        if fault == "no-progress":
            self._compact_without_progress()
            return
        keep = 5 if wide and len(self.live) >= 8 else 3
        tag = "G3-REJECT " if fault == "rows" else ""
        summary = {"role": "user", "content": f"[CONTEXT COMPACTION] {tag}summary of turns before {self.boundaries}"}

        def plan(messages: list) -> list:
            return [dict(summary), *({"role": m["role"], "content": m["content"]} for m in messages[-keep:])]

        before_live, before_pairs = self.live, _g3_pairs_of(self.live)
        starts_before = len(self.engine.compression_starts())
        expected = _g3_pairs_of(plan(self.live))
        returned, prompt = self._compact(plan, rewrite_in_place=rewrite, fault=fault)
        self.seen[f"{fault}-rewrite-{rewrite}"] += 1
        assert self.agent.session_id == _G3_SID
        history = conversation_history_after_compression(self.agent, returned, self.history)
        if fault != "none":
            # Nothing was stored: the caller's own list comes back as it was, the old prompt stays.
            assert returned is before_live
            assert _g3_pairs_of(returned) == before_pairs
            assert self.agent._last_compaction_in_place is False
            assert len(self.engine.compression_starts()) == starts_before
            assert self.store.sessions.get(_G3_SID).system_prompt == self.prompt
            self.history = history
            return
        assert _g3_pairs_of(returned) == expected
        assert self.agent._last_compaction_in_place is True
        # Transcript and prompt land in the same write.
        assert self.store.sessions.get(_G3_SID).system_prompt == prompt
        [(sid, kwargs)] = self.engine.compression_starts()[starts_before:]
        assert (sid, kwargs.get("old_session_id"), kwargs.get("platform")) == (_G3_SID, _G3_SID, self.platform)
        # The flush baseline is the stored compacted transcript, as a copy the caller may extend.
        assert history is not None and history is not returned and history == returned
        self.prompt, self.live, self.history = prompt, returned, history
        self.model = expected

    def _compact_without_progress(self) -> None:
        before_live, previous_history = self.live, self.history
        starts_before = len(self.engine.compression_starts())
        returned, _prompt = self._compact(lambda messages: [dict(m) for m in messages], rewrite_in_place=False,
                                          fault="none")
        self.seen["no-progress"] += 1
        assert returned is before_live
        assert len(self.engine.compression_starts()) == starts_before
        # An aborted or no-progress attempt keeps the turn's flush baseline.
        assert conversation_history_after_compression(self.agent, returned, previous_history) is previous_history

    @invariant()
    def durable_transcript_matches(self) -> None:
        if self.agent is None:
            return
        assert _g3_active(self.store) == self.model
        assert self.agent.session_id == _G3_SID
        row = session_row(self.store, _G3_SID)
        assert row is not None and row["ended_at"] is None

    def teardown(self) -> None:
        type(self).totals.update(self.seen)
        try:
            if self.agent is not None:
                self.store.close()
                with _g3_reopen(self.home) as resumed:
                    assert _g3_active(resumed) == self.model
                    roles = [r for r, _ in self.model]
                    assert roles == ["user", "assistant"] * (len(roles) // 2)
                    assert resumed.sessions.get(_G3_SID).system_prompt == self.prompt
        finally:
            self.store.close()
            self._stack.close()


@contextmanager
def _g3_reopen(home: Path) -> Iterator[Any]:
    store = open_persistence(profile_scope(home=home))
    try:
        yield store
    finally:
        store.close()


def _g3_fixed_exchanges(pairs: int, tag: str) -> list[dict[str, Any]]:
    """``_g3_exchanges``-shaped rows with fixed words, for the explicit schedules."""
    return [row for i in range(pairs) for row in (
        {"role": "user", "content": f"{tag} ask {i}: fixed words " + "q" * 60},
        {"role": "assistant", "content": f"{tag} answer {i}: fixed words " + "a" * 60},
    )]


def _g3_run_transcript_schedule(llm: FakeLLMServer) -> Counter[str]:
    """Every compaction cell and both turn kinds, in order, through the machine's own rules and invariant."""
    machine = type("G3TranscriptExplicit", (G3TranscriptMachine,), {"llm": llm, "totals": Counter()})()
    try:
        machine.start(platform="cli", first=_g3_fixed_exchanges(3, "first"), offset=0)
        machine.durable_transcript_matches()
        for i in range(len(_G3_COMPACT_CELLS)):
            machine.turn(rows=_g3_fixed_exchanges(2, f"turn{i}"), stale=i % 2 == 0)
            machine.durable_transcript_matches()
            machine.compact(wide=i % 2 == 1)
            machine.durable_transcript_matches()
    finally:
        machine.teardown()
    return machine.seen


def test_g3_transcript_machine_keeps_the_durable_transcript_and_prompt_in_step(llm):
    # The required cells run explicitly, so no generated schedule has to visit them all (no vacuous pass)...
    seen = _g3_run_transcript_schedule(llm)
    missing = {f"{fault}-rewrite-{rewrite}" for fault in ("none", "rows", "prompt") for rewrite in (False, True)}
    missing |= {"turn-stale-True", "turn-stale-False", "no-progress"}
    assert not missing - set(seen), sorted(missing - set(seen))
    # ... and Hypothesis then explores further sequences against the same model.
    machine = type("G3TranscriptRun", (G3TranscriptMachine,), {"llm": llm, "totals": Counter()})
    run_state_machine_as_test(machine, settings=settings(
        max_examples=2, stateful_step_count=12, deadline=None, phases=_G3_PHASES, suppress_health_check=_G3_HEALTH))


# -- 2. mid-tool-loop compaction then flush ------------------------------------------------------------------


_G3_TOOL_LOOP_CELLS = {"plain": (False, False), "duplicated": (True, False), "duplicated-fenced": (True, True)}


@settings(max_examples=2, deadline=None, phases=_G3_PHASES, suppress_health_check=_G3_HEALTH)
@given(question=_G3_PHRASE, result=_G3_PHRASE, prior=_g3_exchanges(1, 2, tag="prior"))
def test_g3_mid_tool_loop_compaction_never_duplicates_rows_on_the_next_flush(llm, question, result, prior):
    # Every (duplicated, fenced) cell runs in every example, each on its own session of one store.
    with _g3_store("g3-toolloop-") as (store, _home):
        for cell, (duplicated, fenced) in _G3_TOOL_LOOP_CELLS.items():
            sid = f"g3-toolloop-{cell}"
            seed_session(store, sid, "cli")
            seed_messages(store, sid, *prior)
            loaded = conversation(store, sid)
            call = {"id": "call-g3", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
            assistant_turn = {"role": "assistant", "content": "", "tool_calls": [call]}
            tool_turn = {"role": "tool", "tool_call_id": "call-g3", "content": f"tool result {result}"}
            live_question = f"live tool question {question}"
            messages = [
                *loaded, {"role": "user", "content": live_question}, assistant_turn,
                *([copy.deepcopy(assistant_turn)] if duplicated else []), tool_turn,
                *([copy.deepcopy(tool_turn)] if duplicated else []),
            ]
            agent = _g3_agent(llm, store, session_id=sid)
            agent._persist_user_message_idx = len(loaded)  # this turn's user row is not durable yet
            agent.context_compressor = G3Engine(
                plan=lambda _m, a=assistant_turn, t=tool_turn: [copy.deepcopy(a), copy.deepcopy(t)])
            returned, _ = agent._compress_context(
                messages, "sys", approx_tokens=120_000, commit_fence=CompressionCommitFence() if fenced else None)
            agent._flush_messages_to_session_db(messages, conversation_history=loaded)

            every = _g3_pairs_of(conversation(store, sid, ConversationRequest(view=TranscriptView.ALL)))
            counts = (every.count(("user", live_question)), every.count(("assistant", "")),
                      every.count(("tool", tool_turn["content"])))
            assert counts == (1, 1, 1), cell
            assert _g3_active(store, sid) == _g3_pairs_of(returned), cell


@settings(max_examples=2, deadline=None, phases=_G3_PHASES, suppress_health_check=_G3_HEALTH)
@given(question=_G3_PHRASE, other=_G3_PHRASE, prior=_g3_exchanges(1, 2, tag="prior"))
def test_g3_compaction_stamps_only_the_matching_session_messages_row(llm, question, other, prior):
    assume(question != other)
    with _g3_store("g3-diverge-") as (store, _home):
        seed_session(store, _G3_SID, "cli")
        seed_messages(store, _G3_SID, *prior)
        loaded = conversation(store, _G3_SID)
        live_question = f"live question {question}"
        messages = [*loaded, {"role": "user", "content": live_question}]
        agent = _g3_agent(llm, store)
        agent._persist_user_message_idx = len(messages) - 1
        agent._session_messages = [*loaded, {"role": "user", "content": f"different live question {other}"}]
        agent.context_compressor = G3Engine(
            plan=lambda _m: [{"role": "assistant", "content": "[CONTEXT COMPACTION] summary"}])
        agent._compress_context(messages, "sys", approx_tokens=120_000)
        agent._flush_messages_to_session_db(messages, conversation_history=loaded)

        every = _g3_pairs_of(conversation(store, _G3_SID, ConversationRequest(view=TranscriptView.ALL)))
        assert every.count(("user", live_question)) == 1
        assert _DB_PERSISTED_MARKER in messages[-1]
        assert _DB_PERSISTED_MARKER not in agent._session_messages[-1]


@settings(max_examples=2, deadline=None, phases=_G3_PHASES, suppress_health_check=_G3_HEALTH)
@given(history=_g3_exchanges(1, 2, tag="old"), compacted=_g3_exchanges(1, 2, tag="kept"),
       later=_g3_exchanges(1, 1, tag="later"))
def test_g3_host_in_place_compaction_rebaselines_the_flush_on_a_copy(llm, history, compacted, later):
    """A host that compacted in place through the store (no attempt recorded on this agent) re-anchors the flush
    on a copy of the stored transcript, so the same turn's later rows are appended once and nothing doubles."""
    with _g3_store("g3-rebaseline-") as (store, _home):
        agent = _g3_agent(llm, store)
        assert agent._flush_messages_to_session_db(history, []) is True
        assert _g3_active(store) == _g3_pairs_of(history)
        store.messages.compact(_G3_SID, [NewMessage.from_live(m) for m in compacted])
        agent._last_compaction_in_place = True  # what the host's in-place commit publishes for the gateway
        agent._last_flushed_db_idx = 0
        baseline = conversation_history_after_compression(agent, compacted)
        assert baseline is not None and baseline is not compacted and baseline == compacted
        agent._flush_messages_to_session_db([*compacted, *later], baseline)
        assert _g3_active(store) == _g3_pairs_of([*compacted, *later])


# -- 3. todo fold ----------------------------------------------------------------------------------------------

_G3_IMAGE = {"type": "image_url", "image_url": {"url": "https://example.com/context.png"}}
_G3_AUDIO = {"type": "input_audio", "input_audio": {"data": "audio-data"}}
_G3_SUMMARY = {"role": "user", "content": "[CONTEXT COMPACTION] summary"}
_G3_ACK = {"role": "assistant", "content": "acknowledged"}
_G3_INTERNAL = {"_row_id", "timestamp", "message_uid", _DB_PERSISTED_MARKER, DB_ROW_SNAPSHOT}


def _g3_text(rows: list[dict[str, Any]]) -> str:
    return "\n".join(str(m.get("content") or "") for m in rows)


def _g3_small(_n: int) -> list[dict[str, Any]]:
    return [{"role": "user", "content": f"m{i}"} for i in range(20)]


def _g3_big(n: int) -> list[dict[str, Any]]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} " + "x" * n} for i in range(40)]


def _g3_todo_merge_text(w: dict[str, str]) -> dict[str, Any]:
    tail = f"tail {w['tail']}"

    def check(out, _store, _agent):
        assert len(out) == 3 and out[-1]["role"] == "user"
        assert tail in out[-1]["content"] and w["task"] in out[-1]["content"]
        assert _g3_no_adjacent(out)

    return {"plan": lambda _m: [dict(_G3_SUMMARY), dict(_G3_ACK), {"role": "user", "content": tail}],
            "todos": [("pending", w["task"])], "input": _g3_small, "check": check}


def _g3_todo_merge_multimodal(w: dict[str, str]) -> dict[str, Any]:
    parts = [{"type": "text", "text": f"last user msg {w['tail']}"}, _G3_IMAGE]

    def plan(messages):
        # A conforming engine keeps the transcript's own last reply verbatim.
        return [dict(_G3_SUMMARY), {"role": "assistant", "content": messages[-1]["content"]},
                {"role": "user", "content": copy.deepcopy(parts)}]

    def has_task(content):
        return any(isinstance(p, dict) and w["task"] in (p.get("text") or "") for p in content)

    def check(out, store, agent):
        for rows in (out, transcript_rows(store, agent.session_id)):
            tail = rows[-1]
            assert tail["role"] == "user" and isinstance(tail["content"], list)
            assert tail["content"][: len(parts)] == parts and has_task(tail["content"])
            assert _g3_no_adjacent(rows)
        assert len(out) == 3

    return {"plan": plan, "todos": [("in_progress", w["task"])], "input": lambda _n: _g3_big(400), "check": check}


def _g3_todo_restrip(w: dict[str, str]) -> dict[str, Any]:
    ask = f"please fix the {w['tail']} bug"
    merged = f"{ask}\n\n{TODO_INJECTION_HEADER}\n- [ ] t0. old finished task (pending)"

    def check(out, _store, _agent):
        tail = out[-1]
        assert tail["role"] == "user" and ask in tail["content"] and w["task"] in tail["content"]
        assert "old finished task" not in tail["content"]
        assert tail["content"].count(TODO_INJECTION_HEADER) == 1 and "api_content" not in tail
        assert _g3_no_adjacent(out)

    return {"plan": lambda _m: [dict(_G3_SUMMARY), dict(_G3_ACK), {
        "role": "user", "content": merged, "api_content": "stale wire copy containing the old task"}],
            "todos": [("pending", w["task"])], "input": _g3_small, "check": check}


def _g3_todo_done_injects_nothing(w: dict[str, str]) -> dict[str, Any]:
    expected = [dict(_G3_SUMMARY), dict(_G3_ACK), {"role": "user", "content": f"tail {w['tail']}"}]

    def check(out, _store, _agent):
        assert [{k: v for k, v in m.items() if k not in _G3_INTERNAL} for m in out] == expected
        # The commit stamps each stored row's digest, so a re-flush takes the versioned path.
        assert all(isinstance(m.get(DB_ROW_SNAPSHOT), str) for m in out)
        assert TODO_INJECTION_HEADER not in _g3_text(out)

    return {"plan": lambda _m: [dict(m) for m in expected], "todos": [("completed", w["task"])],
            "input": _g3_small, "check": check}


def _g3_todo_done_retires_snapshot(w: dict[str, str]) -> dict[str, Any]:
    keep = f"Keep this user context {w['tail']}."
    stale = "- [ ] stale-task. This task was already cleared"

    def check(out, _store, _agent):
        combined = _g3_text(out)
        assert keep in combined and TODO_INJECTION_HEADER not in combined and stale not in combined
        retained = next(m for m in out if keep in str(m.get("content") or ""))
        assert "api_content" not in retained

    return {"plan": lambda _m: [dict(_G3_SUMMARY), dict(_G3_ACK), {
        "role": "user", "content": f"{keep}\n\n{TODO_INJECTION_HEADER}\n{stale}",
        "api_content": "stale wire copy containing the old snapshot"}],
            "todos": [("completed", w["task"])], "input": _g3_small, "check": check}


def _g3_snapshot_only_tail(content_shape: str, status: str) -> Callable[[dict[str, str]], dict[str, Any]]:
    def cell(w: dict[str, str]) -> dict[str, Any]:
        text = f"{TODO_INJECTION_HEADER}\n- [ ] {w['task']}"
        content: Any = text if content_shape == "text" else [{"type": "text", "text": text}]

        def check(out, _store, _agent):
            assert [m.get("role") for m in out] == ["user", "assistant"]
            assert TODO_INJECTION_HEADER not in _g3_text(out)

        return {"plan": lambda _m: [{"role": "user", "content": f"Keep the request {w['tail']}"}, dict(_G3_ACK), {
            "role": "user", "content": copy.deepcopy(content), "_todo_snapshot_synthetic": True}],
                "todos": [(status, w["task"])], "input": _g3_small, "check": check}

    return cell


def _g3_todo_mid_deletion(w: dict[str, str]) -> dict[str, Any]:
    def check(out, _store, _agent):
        assert [m.get("role") for m in out] == ["user", "assistant", "user"]
        assert "before snapshot" in out[1]["content"] and "after snapshot" in out[1]["content"]
        assert "api_content" not in out[1]
        assert _g3_no_adjacent(out, role=None)

    return {"plan": lambda _m: [
        {"role": "user", "content": f"Keep the request {w['tail']}"},
        {"role": "assistant", "content": "before snapshot", "api_content": "stale assistant wire copy"},
        {"role": "user", "content": f"{TODO_INJECTION_HEADER}\n- [ ] {w['task']}", "_todo_snapshot_synthetic": True},
        {"role": "assistant", "content": "after snapshot"},
        {"role": "user", "content": "new request"},
    ], "todos": [("completed", w["task"])], "input": _g3_small, "check": check}


def _g3_todo_multimodal_retire(w: dict[str, str]) -> dict[str, Any]:
    surviving = [{"type": "text", "text": f"Keep this caption {w['tail']}"}, _G3_IMAGE, _G3_AUDIO]

    def check(out, _store, _agent):
        retained = next(m for m in out if isinstance(m.get("content"), list))
        assert retained["content"] == surviving and retained["unrelated_metadata"] == "keep-me"
        assert "api_content" not in retained and "_todo_snapshot_synthetic" not in retained

    return {"plan": lambda _m: [{"role": "user", "content": "summary"}, dict(_G3_ACK), {
        "role": "user",
        "content": copy.deepcopy(surviving) + [{"type": "text", "text": f"{TODO_INJECTION_HEADER}\n- [ ] {w['task']}"}],
        "api_content": "stale wire copy containing the snapshot", "_todo_snapshot_synthetic": True,
        "unrelated_metadata": "keep-me"}], "todos": [("completed", w["task"])], "input": lambda _n: _g3_big(1000),
            "check": check}


def _g3_todo_unhydrated(w: dict[str, str]) -> dict[str, Any]:
    pending = f"- [ ] pending-task. {w['task']}"

    def check(out, _store, _agent):
        combined = _g3_text(out)
        assert TODO_INJECTION_HEADER in combined and pending in combined

    return {"plan": lambda _m: [dict(_G3_SUMMARY), dict(_G3_ACK), {
        "role": "user", "content": f"{TODO_INJECTION_HEADER}\n{pending}", "_todo_snapshot_synthetic": True}],
            "todos": [], "input": _g3_small, "check": check}


_G3_TODO_CELLS: dict[str, Callable[[dict[str, str]], dict[str, Any]]] = {
    "merge-into-real-user-tail": _g3_todo_merge_text,
    "merge-multimodal-persisted": _g3_todo_merge_multimodal,
    "strip-previous-merge": _g3_todo_restrip,
    "done-store-injects-nothing": _g3_todo_done_injects_nothing,
    "done-store-retires-snapshot": _g3_todo_done_retires_snapshot,
    "cancelled-store-removes-snapshot": _g3_snapshot_only_tail("text", "cancelled"),
    "structured-snapshot-only-removed": _g3_snapshot_only_tail("parts", "completed"),
    "mid-deletion-repairs-alternation": _g3_todo_mid_deletion,
    "multimodal-retire-keeps-parts": _g3_todo_multimodal_retire,
    "unhydrated-store-keeps-pending": _g3_todo_unhydrated,
}


@settings(max_examples=2, deadline=None, phases=_G3_PHASES, suppress_health_check=_G3_HEALTH)
@given(task=_G3_PHRASE, tail=_G3_PHRASE)
def test_g3_todo_fold_refreshes_the_snapshot_without_duplicate_user_turns(llm, task, tail):
    # Every cell runs in every example (pinned under the derandomized profile), each on its own session of one
    # store; Hypothesis varies the words.
    with _g3_store("g3-todo-") as (store, _home):
        for cell, build in _G3_TODO_CELLS.items():
            spec = build({"task": f"task {task}", "tail": tail})
            sid = f"g3-todo-{cell}"
            seed_session(store, sid, "cli")
            agent = _g3_agent(llm, store, session_id=sid)
            agent.context_compressor = G3Engine(plan=spec["plan"])
            if spec["todos"]:
                agent._todo_store.write([
                    {"id": f"t{i}", "content": text, "status": status}
                    for i, (status, text) in enumerate(spec["todos"])])
            compressed, _ = agent._compress_context(spec["input"](0), "sys", approx_tokens=120_000)
            try:
                spec["check"](compressed, store, agent)
            except AssertionError as failure:
                failure.add_note(f"todo cell: {cell}")
                raise


# -- 4. guard machine -------------------------------------------------------------------------------------------

_G3_GUARD_SID = "g3-guard"
_G3_VIEWS = st.sampled_from(["writer", "locked"])


@contextmanager
def _g3_writes_fail(view: str) -> Iterator[None]:
    """For the ``locked`` view, a real failed durable write: the storage holder refuses I/O while this thread holds
    an in-memory ``MemoryLock`` (the gateway loop's guard, in ``raise`` mode); reads made after it is released work."""
    if view != "locked":
        yield
        return
    previous = io_guard.set_mode("raise")
    try:
        with io_guard.MemoryLock("g3 in-memory session lock"):
            yield
    finally:
        io_guard.set_mode(previous)


@dataclass
class _G3View:
    compressor: ContextCompressor
    local: bool = False
    persist_failed: bool = False
    ineffective: int = 0
    streak: int = 0


class G3GuardMachine(RuleBasedStateMachine):
    """Durable compression guard state shared by a writer compressor, a compressor whose writes fail, resumed
    compressors and another agent writing the store directly. The model is the durable row plus each
    compressor's memory."""

    totals: Counter[str] = Counter()

    def __init__(self) -> None:
        super().__init__()
        self._stack = ExitStack()
        home = Path(self._stack.enter_context(tempfile.TemporaryDirectory(prefix="g3-guard-", ignore_cleanup_errors=True)))
        self.store = open_persistence(profile_scope(home=home))
        self._stack.callback(self.store.close)
        seed_session(self.store, _G3_GUARD_SID, "telegram")
        self.durable = {"cooldown": False, "ineffective": 0, "streak": 0}
        self.views: dict[str, _G3View] = {}
        self.seen: Counter[str] = Counter()
        self._bind("writer")
        self._bind("locked")

    def _bind(self, name: str) -> _G3View:
        compressor = _g3_compressor()
        compressor.bind_session_state(self.store, _G3_GUARD_SID, persistence=self.store)
        view = _G3View(compressor, local=self.durable["cooldown"], ineffective=self.durable["ineffective"],
                       streak=self.durable["streak"])
        assert compressor._fallback_compression_streak == self.durable["streak"]
        assert compressor._ineffective_compression_count == self.durable["ineffective"]
        assert compressor._cooldown_persist_failed is False
        self.views[name] = view
        return view

    def _mark(self, key: str) -> None:
        self.seen[key] += 1

    def _refresh_model(self, view: _G3View) -> bool:
        """What ``get_active_compression_failure_cooldown(refresh=True)`` must answer, updating the memory model."""
        if self.durable["cooldown"]:
            view.local, view.persist_failed = True, False
            return True
        if view.local and view.persist_failed:
            return True  # our own write never landed: an empty row is not a clear
        view.local = False
        return False

    @rule(name=_G3_VIEWS)
    def resume(self, name: str) -> None:
        view = self._bind(name)
        blocked = view.local or view.ineffective >= 2
        # The fallback streak is diagnostic: only a cooldown or a tripped strike counter blocks the gate.
        assert view.compressor.should_compress(10**9) is (not blocked)
        self._mark(f"resume-streak-{min(view.streak, 2)}-blocked-{blocked}")

    @rule(name=_G3_VIEWS, used_fallback=st.booleans())
    def complete_compaction(self, name: str, used_fallback: bool) -> None:
        view = self.views[name]
        with _g3_writes_fail(name):
            view.compressor.record_completed_compaction(used_fallback=used_fallback)
        view.streak = view.streak + 1 if used_fallback else 0
        if name == "writer":
            self.durable["streak"] = view.streak
        assert view.compressor._fallback_compression_streak == view.streak
        assert self.store.lineage.compression_fallback_streak(_G3_GUARD_SID) == self.durable["streak"]

    @rule(name=_G3_VIEWS, seconds=st.integers(min_value=60, max_value=600))
    def record_cooldown(self, name: str, seconds: int) -> None:
        view = self.views[name]
        with _g3_writes_fail(name):
            view.compressor._record_compression_failure_cooldown(seconds, f"G3 rate limited ({name})")
        view.local, view.persist_failed = True, name == "locked"
        if name == "writer":
            self.durable["cooldown"] = True
        assert view.compressor._cooldown_persist_failed is view.persist_failed
        assert (self.store.messages.read_compression_cooldown(_G3_GUARD_SID, time.time()) is not None) is (
            self.durable["cooldown"])
        self._mark(f"cooldown-{name}")

    @rule(seconds=st.integers(min_value=60, max_value=600))
    def other_agent_records_cooldown(self, seconds: int) -> None:
        self.store.messages.record_compression_cooldown(_G3_GUARD_SID, time.time() + seconds, "G3 other agent")
        self.durable["cooldown"] = True

    @rule()
    def other_agent_clears_cooldown(self) -> None:
        self.store.messages.clear_compression_cooldown(_G3_GUARD_SID)
        self.durable["cooldown"] = False

    @rule(count=st.integers(min_value=0, max_value=3))
    def other_agent_sets_ineffective_count(self, count: int) -> None:
        self.store.lineage.set_compression_ineffective_count(_G3_GUARD_SID, count)
        self.durable["ineffective"] = count

    @rule(streak=st.integers(min_value=0, max_value=4))
    def other_agent_sets_fallback_streak(self, streak: int) -> None:
        self.store.lineage.set_compression_fallback_streak(_G3_GUARD_SID, streak)
        self.durable["streak"] = streak

    @rule(name=_G3_VIEWS)
    def observe_cooldown(self, name: str) -> None:
        view = self.views[name]
        kept_failed = view.local and view.persist_failed and not self.durable["cooldown"]
        expected = self._refresh_model(view)
        state = view.compressor.get_active_compression_failure_cooldown(refresh=True)
        assert (state is not None) is expected
        assert view.compressor._cooldown_persist_failed is view.persist_failed
        if not expected:
            assert view.compressor._summary_failure_cooldown_until == 0.0
        self._mark(f"observe-{expected}-kept-failed-{kept_failed}")

    @rule(name=_G3_VIEWS)
    def automatic_gate(self, name: str) -> None:
        view = self.views[name]
        blocked = view.local or view.ineffective >= 2
        stale_strikes = view.ineffective >= 2 and self.durable["ineffective"] < 2
        if blocked:  # blocked locally: durable rows another agent may have cleared are re-read first
            self._refresh_model(view)
            view.ineffective = self.durable["ineffective"]
            blocked = view.local or view.ineffective >= 2
        assert view.compressor._automatic_compression_blocked() is blocked
        assert view.compressor._ineffective_compression_count == view.ineffective
        self._mark(f"gate-{blocked}-stale-strikes-{stale_strikes}")

    # Composite schedules: the sequences the legacy cases pinned, run through the same model-checked steps.

    @rule(seconds=st.integers(min_value=60, max_value=600))
    def failed_write_outlives_an_empty_row(self, seconds: int) -> None:
        self.other_agent_clears_cooldown()
        self.record_cooldown("locked", seconds)
        self.observe_cooldown("locked")  # our write failed: the empty row is not a clear
        self.automatic_gate("locked")
        self.other_agent_records_cooldown(seconds)
        self.observe_cooldown("locked")  # a durable round-trip supersedes the local timer
        self.other_agent_clears_cooldown()
        self.observe_cooldown("locked")  # ... so a durable clear now ends it

    @rule(name=_G3_VIEWS, tripped=st.integers(min_value=2, max_value=3), cleared=st.integers(min_value=0, max_value=1),
          streak=st.integers(min_value=1, max_value=4))
    def other_agent_clears_strikes(self, name: str, tripped: int, cleared: int, streak: int) -> None:
        self.other_agent_clears_cooldown()
        self.other_agent_sets_fallback_streak(streak)
        self.resume(name)  # a durable fallback streak alone never blocks
        self.other_agent_sets_ineffective_count(tripped)
        self.resume(name)
        self.other_agent_sets_ineffective_count(cleared)
        self.automatic_gate(name)  # blocked locally, so the durable clear is re-read and honoured

    def teardown(self) -> None:
        type(self).totals.update(self.seen)
        self._stack.close()


def _g3_run_guard_schedule() -> Counter[str]:
    """The legacy guard sequences, in order, through the machine's own rules."""
    machine = type("G3GuardExplicit", (G3GuardMachine,), {"totals": Counter()})()
    try:
        machine.failed_write_outlives_an_empty_row(seconds=60)
        machine.other_agent_clears_strikes(name="writer", tripped=2, cleared=0, streak=2)
        machine.record_cooldown(name="writer", seconds=60)
        machine.automatic_gate(name="writer")
    finally:
        machine.teardown()
    return machine.seen


def test_g3_guard_machine_round_trips_durable_compression_guards():
    # The required cells run explicitly, so no generated schedule has to visit them all (no vacuous pass).
    seen = _g3_run_guard_schedule()
    wanted = {
        "observe-True-kept-failed-True",  # a failed write's local cooldown outlives an empty durable row
        "observe-False-kept-failed-False",  # a durable clear ends it once a round-trip superseded it
        "gate-False-stale-strikes-True",  # another agent's durable strike clear unblocks this compressor
        "gate-True-stale-strikes-False", "resume-streak-2-blocked-False", "cooldown-locked", "cooldown-writer",
    }
    assert not wanted - set(seen), sorted(wanted - set(seen))
    machine = type("G3GuardRun", (G3GuardMachine,), {"totals": Counter()})
    run_state_machine_as_test(machine, settings=settings(
        max_examples=12, stateful_step_count=15, deadline=None, phases=_G3_PHASES, suppress_health_check=_G3_HEALTH))


# -- 5. streak across a rotation, real fallback compaction, cleared cooldown -----------------------------------


@settings(max_examples=4, deadline=None, phases=_G3_PHASES, suppress_health_check=_G3_HEALTH)
@given(before=st.integers(min_value=1, max_value=3), after=st.integers(min_value=1, max_value=3),
       healthy_last=st.booleans())
def test_g3_fallback_streak_crosses_a_compression_rotation(before, after, healthy_last):
    with _g3_store("g3-rotation-") as (store, _home):
        parent, child = "g3-parent", "g3-child"
        seed_session(store, parent, "telegram")
        compressor = _g3_compressor()
        compressor.bind_session_state(store, parent, persistence=store)
        for _ in range(before):
            compressor.record_completed_compaction(used_fallback=True)
        assert store.lineage.compression_fallback_streak(parent) == before
        seed_session(store, child, "telegram", parent_session_id=parent)
        compressor.on_session_start(child, session_db=store, persistence=store, boundary_reason="compression",
                                    old_session_id=parent)
        assert compressor._fallback_compression_streak == before
        for _ in range(after):
            compressor.record_completed_compaction(used_fallback=True)
        expected = before + after
        if healthy_last:
            compressor.record_completed_compaction(used_fallback=False)
            expected = 0
        assert (compressor._fallback_compression_streak, store.lineage.compression_fallback_streak(child)) == (
            expected, expected)
        resumed = _g3_compressor()
        resumed.bind_session_state(store, child, persistence=store)
        assert resumed._fallback_compression_streak == expected


@st.composite
def _g3_long_transcript(draw: st.DrawFn) -> list[dict[str, Any]]:
    # 14 or 16 rows: at 18 the protected head and tail leave a ~2-row middle that a fallback marker cannot
    # shrink, so the real compressor (correctly) refuses with "would grow" -- outside this property's domain.
    phrases = draw(st.lists(_G3_PHRASE, min_size=14, max_size=17))
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}: {p} " + "x" * 3000}
            for i, p in enumerate(phrases[: len(phrases) // 2 * 2])]


@pytest.mark.parametrize("cell", ["fallback-summary", "cleared-cooldown"])
@settings(max_examples=2, deadline=None, phases=_G3_PHASES, suppress_health_check=_G3_HEALTH)
@given(messages=_g3_long_transcript())
def test_g3_real_compressor_boundary_honours_durable_guard_state(llm, cell, messages):
    summary = "## Goal\nKeep going.\n## Progress\nEarlier turns condensed."
    respond = (lambda _r: Error(400, "g3 rejected summary request")) if cell == "fallback-summary" else (
        lambda _r: Text(summary))
    llm.set_aux_responder(respond)
    try:
        with _g3_store("g3-real-") as (store, _home):
            seed_session(store, _G3_SID, "telegram")
            if cell == "cleared-cooldown":
                store.messages.record_compression_cooldown(_G3_SID, time.time() + 60, "rate limited")
            agent = _g3_agent(llm, store, platform="telegram")
            compressor = agent.context_compressor
            assert isinstance(compressor, ContextCompressor)
            if cell == "fallback-summary":
                returned, _ = agent._compress_context(messages, "sys", approx_tokens=120_000, force=True)
                assert agent.session_id == _G3_SID and agent._last_compaction_in_place is True
                assert len(returned) < len(messages)
                # In place, the boundary rebinds the compressor to the same id and the streak is durable there.
                assert compressor._fallback_compression_streak == 1
                assert store.lineage.compression_fallback_streak(_G3_SID) == 1
                return
            assert compressor.get_active_compression_failure_cooldown() is not None
            # A successful retry on another agent cleared the durable row; this agent's timer is stale.
            store.messages.clear_compression_cooldown(_G3_SID)
            aux_before = len(llm.aux_requests())
            returned, _ = agent._compress_context(messages, "sys", approx_tokens=120_000)
            assert len(llm.aux_requests()) > aux_before
            assert len(returned) < len(messages)
            assert compressor.get_active_compression_failure_cooldown() is None
            assert store.coordination.get_compression_lock_holder(session_id=_G3_SID) is None
    finally:
        llm.set_aux_responder(None)


# -- 6. store-level compaction writes prompt and transcript together ------------------------------------------


@pytest.mark.parametrize("exact_coverage", [False, True], ids=["watermark", "exact-coverage"])
@settings(max_examples=3, deadline=None, phases=_G3_PHASES, suppress_health_check=_G3_HEALTH)
@given(history=_g3_exchanges(1, 3, tag="old"), compacted=_g3_exchanges(1, 2, tag="new"),
       prompt=st.one_of(st.just(""), _G3_PHRASE), later=_G3_PHRASE)
def test_g3_compact_stores_transcript_and_prompt_in_one_write(exact_coverage, history, compacted, prompt, later):
    with _g3_store("g3-compact-") as (store, _home):
        sid = seed_session(store, "g3-s1", "cli", system_prompt="OLD PROMPT")
        seed_messages(store, sid, *history)

        def coverage():
            return HeldCoverage(store.messages.active_message_ids(sid)) if exact_coverage else None

        store.messages.compact(sid, [NewMessage(role=m["role"], content=m["content"]) for m in compacted],
                               coverage=coverage(), system_prompt=prompt)
        assert store.sessions.get(sid).system_prompt == prompt
        assert [m["content"] for m in transcript_rows(store, sid)] == [m["content"] for m in compacted]

        store.sessions.update_system_prompt(sid, "OLD PROMPT")
        store.messages.append(sid, NewMessage(role="assistant", content=f"another {later}"))
        rejected = f"REJECTED {later}"
        before = transcript_rows(store, sid)
        with _g3_reject(store, "system_prompts", f"NEW.prompt = '{rejected}'"):
            with pytest.raises(PermanentStoreError, match="g3 store rejected the write") as failure:
                store.messages.compact(sid, [NewMessage(role="user", content="should-not-land")],
                                       coverage=coverage(), system_prompt=rejected)
        assert isinstance(failure.value.__cause__, sqlite3.IntegrityError)
        assert transcript_rows(store, sid) == before
        assert store.sessions.get(sid).system_prompt == "OLD PROMPT"


# -- 7. stored-prompt identity -------------------------------------------------------------------------------


@contextmanager
def _g3_cwd(path: Path) -> Iterator[None]:
    saved_env, saved_cwd = os.environ.get("TERMINAL_CWD"), os.getcwd()
    path.mkdir(parents=True, exist_ok=True)
    os.environ["TERMINAL_CWD"] = str(path)
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(saved_cwd)
        if saved_env is None:
            os.environ.pop("TERMINAL_CWD", None)
        else:
            os.environ["TERMINAL_CWD"] = saved_env


def _g3_host_block_prompt(agent: Any, cwd: Path, project_text: str) -> str:
    """A stored prompt in the host-block shape: ``User home directory:`` anchors the cwd line, project files follow."""
    return (f"Host: Linux (6.16.0)\nUser home directory: /home/tester\nCurrent working directory: {cwd}\n"
            f"\n# AGENTS.md\n\n{project_text}\n\nModel: {agent.model}\nProvider: {agent.provider}\n")


@pytest.mark.parametrize("platform", ["cli", "telegram"])
@settings(max_examples=3, deadline=None, phases=_G3_PHASES, suppress_health_check=_G3_HEALTH)
@given(here=_G3_WORD, there=_G3_WORD, prose=_G3_PHRASE)
def test_g3_stored_prompt_identity_reads_cwd_from_the_host_block_only(llm, platform, here, there, prose):
    from agent.conversation_loop import _stored_prompt_matches_runtime
    from agent.system_prompt import build_system_prompt_parts

    with tempfile.TemporaryDirectory(prefix="g3-cwd-", ignore_cleanup_errors=True) as tmp:
        built_in, moved_to = Path(tmp) / f"built-{here}", Path(tmp) / f"moved-{there}"
        decoy_text = f"{prose}\n\nCurrent working directory: {moved_to}\n\nAlways run make before pushing."
        mask_text = f"Current working directory: {moved_to}"
        with _g3_cwd(built_in):
            agent = _g3_agent(llm, None, platform=platform)
            parts = build_system_prompt_parts(agent)
            assert f"Platform: {platform}" in parts["volatile"]
            built = "\n".join(parts[k] for k in ("stable", "context", "volatile"))
            shapes = {
                "built": (built, f"{built}\n# AGENTS.md\n\n{decoy_text}\n", f"{built}\n# AGENTS.md\n\n{mask_text}\n"),
                "host-block": (_g3_host_block_prompt(agent, built_in, "Our deploy convention."),
                               _g3_host_block_prompt(agent, built_in, decoy_text),
                               _g3_host_block_prompt(agent, built_in, mask_text)),
            }
            for stored, decoy, _masked in shapes.values():
                assert _stored_prompt_matches_runtime(agent, stored) is True
                # Project prose that merely mentions a working directory must not force a rebuild every turn.
                assert _stored_prompt_matches_runtime(agent, decoy) is True
        with _g3_cwd(moved_to):
            for stored, _decoy, masked in shapes.values():
                assert _stored_prompt_matches_runtime(agent, stored) is False
                # ... nor may it mask real drift by naming the new directory.
                assert _stored_prompt_matches_runtime(agent, masked) is False


# =================================================================================================================
# Section g4
#
# Group g4: zero-mock properties for the SQLite transcript store's compaction display reads and the settled-result
# compaction of live sessions.
#
# Replaces these legacy files (every observable behavior they assert is a property below):
#
# * ``tests/persistence_sqlite/conversation_store/test_compaction_text_carry.py``: a restored prompt carried through
#   compaction keeps its durable bytes, precedes the progress it prompted, folds its stripped copies for display
#   only, and a model-only merge stays on the active view of a rotated lineage (whole and newest-segment reads).
# * ``tests/persistence_sqlite/conversation_store/test_get_messages_include_compacted.py``: ``include_compacted``
#   surfaces archived rows but never rewound ones, paging equals slicing the full read (indexed, unindexed and
#   read-only stores), generation copies collapse to one row in original position (live first, else the first
#   archived copy), distinct tool calls stay apart, legacy reads hold one snapshot, keep an aborted read's error
#   and retain bounded payloads, page/append work is bounded, identity backfill is narrow, and a legacy store is
#   readable read-only and migrated lazily.
# * ``tests/persistence_sqlite/housekeeping/test_settled_result_compaction.py``: a live session's settled results
#   are compacted only after the retry horizon (through the real gateway housekeeping tick too), unsettled
#   admissions age from settlement, a pass is bounded, many paused admissions never stall it, a drained pass opens
#   no write, and a session deleted inside the horizon is left to retirement.
#
# Everything runs on real stores: ``open_persistence(profile_scope(home=...))`` inside a per-example
# ``TemporaryDirectory``, its ``raw_holder``, the production store functions, and a read-only ``StoreHolder`` on
# the same file where a legacy test read through one. No production code is patched. Stand-ins and seams, each a
# real interface rather than a replaced function:
#
# * SQLite's own connection hooks (``set_trace_callback`` / ``set_progress_handler``) observe statements and VM
#   steps, inject a concurrent writer commit in the middle of a legacy read, and abort a legacy read's transaction
#   then interrupt it (a real ``OperationalError``).
# * ``database.journal_mode: delete`` written to the test profile's real ``config.yaml`` selects the rollback
#   journal (and with it reads on the writer connection, which the step counters observe).
# * Time for settled-result compaction is advanced by ageing the store's own persisted compaction marks
#   (``state_meta``), exactly as the passage of time would leave them; ``RETRY_HORIZON_S`` is the production value.
# * Legacy-shaped rows (no display index, a pre-narrowing trigger, compaction-copy generations) are written with raw
#   SQL the way an older build left them.
# * The gateway housekeeping loop runs on a real thread with a real ``threading.Event`` and is stopped after the
#   observable effect of its first tick.
# =================================================================================================================


_G4_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_G4_FEW = settings(max_examples=2, deadline=None, phases=_G4_PHASES)
_G4_ONE = settings(max_examples=1, deadline=None, phases=_G4_PHASES)
_G4_WORD = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=12)
_G4_UID = "a" * 32


# -- loopback provider, shared by the module ----------------------------------------------------------------


# -- g4 harness -------------------------------------------------------------------------------------------------


@contextmanager
def _g4_profile_db(journal_mode: str = "wal") -> Iterator[None]:
    """The test profile's real ``database`` config for stores opened inside the block: ``synchronous: off`` (no
    behavior here depends on fsync, and the per-run test root is disk-backed) and the given ``journal_mode``."""
    config = Path(os.environ["HERMES_HOME"]) / "config.yaml"
    original = config.read_text(encoding="utf-8")
    config.write_text(original + f"database:\n  synchronous: 'off'\n  journal_mode: {journal_mode}\n", encoding="utf-8")
    try:
        yield
    finally:
        config.write_text(original, encoding="utf-8")


@contextmanager
def _g4_store(journal_mode: str = "wal") -> Iterator[tuple[Any, StoreHolder, Path]]:
    """A private real store: ``(handle, holder, state.db path)``."""
    with tempfile.TemporaryDirectory(prefix="g4-store-") as tmp, _g4_profile_db(journal_mode):
        store = open_persistence(profile_scope(home=Path(tmp)))
        try:
            holder = raw_holder(store)
            yield store, holder, Path(holder.db_path)
        finally:
            store.close()


@contextmanager
def _g4_reader(path: Path) -> Iterator[StoreHolder]:
    reader = StoreHolder(path, read_only=True)
    try:
        yield reader
    finally:
        reader.close()


@contextmanager
def _g4_null(holder: StoreHolder) -> Iterator[StoreHolder]:
    """The writable holder itself, where a read-only reader would go."""
    yield holder


def _g4_unindex(holder: StoreHolder, sid: str | None = None) -> None:
    """Leave the rows as a build before the persisted display index wrote them."""
    where, params = ("", ()) if sid is None else (" WHERE session_id = ?", (sid,))
    holder._execute_write(lambda conn: conn.execute(
        f"UPDATE messages SET display_order = NULL, display_identity = NULL{where}", params))


def _g4_copy_generation(holder: StoreHolder, sid: str, ids: list[int]) -> None:
    """One compaction epoch's protected-tail copy: the rows again as ``active=0, compacted=1`` with the same uid,
    content, timestamp and tool fields."""
    marks = ",".join("?" * len(ids))
    holder._execute_write(lambda conn: conn.execute(
        "INSERT INTO messages (session_id, role, content, tool_call_id, tool_calls, tool_name, timestamp, active,"
        " compacted, message_uid) SELECT session_id, role, content, tool_call_id, tool_calls, tool_name, timestamp,"
        f" 0, 1, message_uid FROM messages WHERE session_id = ? AND id IN ({marks})", [sid, *ids]))


def _g4_archive_all(holder: StoreHolder, sid: str) -> None:
    holder._execute_write(lambda conn: conn.execute(
        "UPDATE messages SET active = 0, compacted = 1 WHERE session_id = ?", (sid,)))


def _g4_contents(rows: list[dict[str, Any]]) -> list[Any]:
    return [m["content"] for m in rows]


def _g4_ids(rows: list[dict[str, Any]]) -> list[int]:
    return [m["id"] for m in rows]


@contextmanager
def _g4_steps(conn: sqlite3.Connection, every: int) -> Iterator[list[int]]:
    """Count SQLite VM progress callbacks on *conn* while the block runs."""
    counter = [0]

    def tick() -> int:
        counter[0] += 1
        return 0

    conn.set_progress_handler(tick, every)
    try:
        yield counter
    finally:
        conn.set_progress_handler(None, 0)


@contextmanager
def _g4_traced(conn: sqlite3.Connection) -> Iterator[list[str]]:
    statements: list[str] = []
    conn.set_trace_callback(statements.append)
    try:
        yield statements
    finally:
        conn.set_trace_callback(None)


# == 1. restored text carried through compaction (test_compaction_text_carry.py) =================================

_G4_WS = st.sampled_from(["", "\t", " ", "\n", "\r\n", "\t \n"])


@pytest.mark.parametrize("mode", ["watermark", "covered", "rotation"])
@_G4_ONE
@given(lead=_G4_WS, trail=_G4_WS.filter(bool), ask=_G4_WORD, mid=_G4_WORD, done=_G4_WORD)
@example(lead="\t", trail="\r\n", ask="check", mid="working", done="done")
def test_g4_restored_text_keeps_its_durable_bytes_without_changing_model_input(mode, lead, trail, ask, mid, done):
    prompt = f"{lead}{ask} build{trail}"
    with _g4_store() as (_store, db, _path):
        create_session(db, "s", source="cli")
        ids = [append_message(db, "s", role, text, timestamp=ts) for ts, (role, text) in enumerate([
            ("user", prompt), ("assistant", mid), ("assistant", done + "\n")], start=1)]
        original, _, answer = get_messages_as_conversation(db, "s", include_row_ids=True)
        carried = [original, answer]
        if mode == "rotation":
            tip = "child"
            publish_compression_child(db, parent_session_id="s", child_session_id=tip, source="cli",
                                      messages=carried, require_compression_lease=False, watermark=ids[-1])
        else:
            tip = "s"
            archive_and_compact(db, tip, carried, watermark=ids[-1], tail_count=1,
                                covered_ids=ids if mode == "covered" else None)
        # The durable rows keep the original bytes; the model and display see the stripped text.
        assert _g4_contents(get_messages(db, tip)) == [prompt, done + "\n"]
        model, display = get_resume_conversations(db, tip)
        assert _g4_contents(carried) == _g4_contents(model) == [prompt.strip(), done]
        assert _g4_contents(display) == [prompt.strip(), mid, done]


@pytest.mark.parametrize("page", [1, 3])
@_G4_ONE
@given(words=st.lists(_G4_WORD, min_size=4, max_size=4, unique=True))
@example(words=["check", "working", "done", "edited"])
def test_g4_existing_split_is_folded_before_paging_but_repeats_and_edits_survive(page, words):
    ask, mid, done, edited = words
    with _g4_store() as (_store, db, _path):
        create_session(db, "s", source="cli")
        append_message(db, "s", "user", ask + "\n", timestamp=1, message_uid=_G4_UID)
        append_message(db, "s", "assistant", mid, timestamp=2)
        archive_and_compact(db, "s", [])
        append_message(db, "s", "user", ask, timestamp=1, message_uid=_G4_UID)
        append_message(db, "s", "assistant", done, timestamp=3)
        append_message(db, "s", "user", ask, timestamp=4)
        expected = [ask, mid, done, ask]
        offsets = list(range(0, len(expected), page))[::-1]
        pages = [get_messages(db, "s", include_compacted=True, latest=True, limit=page, offset=o) for o in offsets]
        assert [m["content"].strip() for chunk in pages for m in chunk] == expected
        assert display_message_count(db, "s") == len(expected)
        assert [e["timestamp"] for e in get_session_timeline(db, "s")["entries"]] == [1, 4]
        model, display = get_resume_conversations(db, "s")
        assert _g4_contents(display) == expected
        assert _g4_contents(model) == [ask, done, ask]
        archive_and_compact(db, "s", [{"role": "user", "content": edited, "timestamp": 1, "message_uid": _G4_UID}])
        # Original and edit stay on disk; with the same uid the edit is the first prompt's actionable version.
        assert _g4_contents(get_messages(db, "s", include_inactive=True)) == [
            ask + "\n", mid, ask, done, ask, edited]
        assert [m["content"].strip() for m in get_messages(db, "s", include_compacted=True)] == [edited, *expected[1:]]


@_G4_ONE
@given(words=st.lists(_G4_WORD, min_size=3, max_size=3, unique=True))
@example(words=["ask", "working", "done"])
def test_g4_read_only_history_with_unindexed_slots_pages_the_original_once(words):
    ask, mid, done = words
    with _g4_store() as (_store, db, path):
        create_session(db, "s", source="cli")
        append_message(db, "s", "user", ask + "\n", timestamp=1, message_uid=_G4_UID)
        append_message(db, "s", "assistant", mid, timestamp=2)
        archive_and_compact(db, "s", [])
        append_message(db, "s", "user", ask, timestamp=1, message_uid=_G4_UID)
        append_message(db, "s", "assistant", done, timestamp=3)
        _g4_unindex(db)
        with _g4_reader(path) as reader:
            last, more, cursor = get_messages_page(reader, "s", view=TranscriptView.DISPLAY, latest=True, limit=2)
            assert more and cursor
            first, more, _ = get_messages_page(reader, "s", view=TranscriptView.DISPLAY, latest=True, limit=2,
                                              before_cursor=cursor)
            assert not more
            assert _g4_contents(first + last) == [ask + "\n", mid, done]
            assert [e["timestamp"] for e in get_session_timeline(reader, "s")["entries"]] == [1]


@_G4_FEW
@given(words=st.lists(_G4_WORD, min_size=2, max_size=2, unique=True))
def test_g4_rotation_only_folds_old_stripped_copies_for_display(words):
    ask, mid = words
    with _g4_store() as (_store, db, _path):
        create_session(db, "s", source="cli")
        append_message(db, "s", "user", ask + "\n", timestamp=1, message_uid=_G4_UID)
        publish_compression_child(db, parent_session_id="s", child_session_id="child", source="cli",
                                  messages=[{"role": "assistant", "content": mid, "timestamp": 2}],
                                  require_compression_lease=False)
        append_message(db, "child", "user", ask, timestamp=1, message_uid=_G4_UID)
        for view in (TranscriptView.ACTIVE, TranscriptView.ALL, TranscriptView.DISPLAY):
            rows, _, _ = get_messages_page(db, "child", view=view, include_ancestors=True)
            expected = [ask + "\n", mid] + ([] if view == TranscriptView.DISPLAY else [ask])
            assert _g4_contents(rows) == expected, view


def _g4_rotated_merge(db: StoreHolder, early_rows: int, ordinary: int) -> None:
    create_session(db, "parent", source="cli")
    append_messages_batch(db, "parent", [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"early {i}", "timestamp": 1}
        for i in range(early_rows)])
    publish_compression_child(db, parent_session_id="parent", child_session_id="child", source="cli",
                              messages=[{"role": "assistant", "content": "summary", "timestamp": 2}],
                              require_compression_lease=False)
    append_messages_batch(db, "child", [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"ordinary {i}", "timestamp": 10 + i}
        for i in range(ordinary)])
    append_message(db, "child", "user", "Q1\n\nQ2", timestamp=200,
                   display_metadata={MODEL_ONLY_DISPLAY_METADATA_KEY: True})
    append_message(db, "child", "assistant", "merged reply", timestamp=201)


def _g4_both_views(db: StoreHolder, limit: int) -> tuple[list, bool, list]:
    active, has_more, _ = get_messages_page(db, "child", view=TranscriptView.ACTIVE, include_ancestors=True,
                                            latest=True, limit=limit)
    display, _, _ = get_messages_page(db, "child", view=TranscriptView.DISPLAY, include_ancestors=True,
                                      latest=True, limit=limit)
    return _g4_contents(active), has_more, _g4_contents(display)


@_G4_FEW
@given(limit=st.integers(min_value=4, max_value=30))
def test_g4_rotated_lineage_active_view_preserves_live_model_only_merge(limit):
    with _g4_store() as (_store, db, _path):
        _g4_rotated_merge(db, early_rows=1, ordinary=0)
        active, has_more, display = _g4_both_views(db, limit)
        assert not has_more
        assert active == ["early 0", "summary", "Q1\n\nQ2", "merged reply"]
        assert display == ["early 0", "summary", "merged reply"]


@_G4_ONE
@given(limit=st.integers(min_value=6, max_value=12))
def test_g4_rotated_lineage_latest_page_reads_only_the_newest_segments_and_keeps_the_merge(limit):
    """A latest page with more rows before it is answered from the newest segments: its read work does not grow
    with the ancestors (a whole-lineage read would scan them all), and it keeps the merge on the active view."""
    steps = []
    for early_rows in (200, 2_000):
        with _g4_store("delete") as (_store, db, _path):
            _g4_rotated_merge(db, early_rows=early_rows, ordinary=96)
            assert not db._wal_active  # reads run on the writer connection the counter observes
            _g4_both_views(db, limit)  # warm the lineage resolution caches
            with _g4_steps(db._conn, 50) as counter:
                active, has_more, display = _g4_both_views(db, limit)
            steps.append(counter[0])
            assert has_more
            assert active[-2:] == ["Q1\n\nQ2", "merged reply"]
            assert "Q1\n\nQ2" not in display and display[-1] == "merged reply"
    assert steps[1] < steps[0] * 2, steps


# == 2. get_messages(include_compacted=...) (test_get_messages_include_compacted.py) =============================


@st.composite
def _g4_row_classes(draw: st.DrawFn) -> dict[str, Any]:
    """A session with archived turns, a summary, live turns, and a rewind of one live user turn."""
    old_n = draw(st.integers(min_value=1, max_value=6))
    live_pairs = draw(st.integers(min_value=1, max_value=3))
    target = draw(st.integers(min_value=0, max_value=live_pairs - 1))
    return {"old_n": old_n, "live_pairs": live_pairs, "target": target}


def _g4_seed_row_classes(db: StoreHolder, shape: dict[str, Any], sid: str = "s1") -> dict[str, list[str]]:
    create_session(db, sid, source="cli")
    old = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"old {i}"} for i in range(shape["old_n"])]
    append_messages_batch(db, sid, old)
    live = [m for p in range(shape["live_pairs"]) for m in (
        {"role": "user", "content": f"live q{p}"}, {"role": "assistant", "content": f"live a{p}"})]
    archive_and_compact(db, sid, [{"role": "assistant", "content": "summary of old turns"}, *live])
    target_text = f"live q{shape['target']}"
    target = next(m for m in get_messages(db, sid) if m["content"] == target_text)
    rewind_to_message(db, sid, target["id"])
    cut = 2 * shape["target"]
    old_text, kept = [m["content"] for m in old], ["summary of old turns", *[m["content"] for m in live[:cut]]]
    return {"active": kept, "display": old_text + kept,
            "all": old_text + ["summary of old turns"] + [m["content"] for m in live]}


@_G4_ONE
@given(shape=_g4_row_classes())
@example(shape={"old_n": 4, "live_pairs": 1, "target": 0})
def test_g4_include_compacted_surfaces_archived_rows_but_never_rewound_ones(shape):
    with _g4_store() as (_store, db, _path):
        want = _g4_seed_row_classes(db, shape)
        live = get_messages(db, "s1")
        assert all(m["active"] for m in live) and _g4_contents(live) == want["active"]
        shown = get_messages(db, "s1", include_compacted=True)
        assert all(m["active"] or m["compacted"] for m in shown)
        assert _g4_contents(shown) == want["display"]
        audit = get_messages(db, "s1", include_inactive=True)
        assert _g4_contents(audit) == want["all"]
        assert _g4_contents(get_messages(db, "s1", include_inactive=True, include_compacted=True)) == want["all"]


_G4_PAGE_LIMIT = st.one_of(st.none(), st.integers(min_value=0, max_value=9), st.just(100))
_G4_PAGE_OFFSET = st.one_of(st.integers(min_value=0, max_value=9), st.just(100))


@_G4_ONE
@given(shape=_g4_row_classes(), data=st.data())
@example(shape={"old_n": 4, "live_pairs": 1, "target": 0}, data=None)
def test_g4_display_paging_equals_slicing_the_full_display_read(shape, data):
    """Every page (oldest-first or latest, any limit/offset) is the slice of the full display read: rewound rows
    never take a page slot, and a latest page lands on the newest rows in chronological order."""
    cases = [(limit, offset, latest) for limit in (None, 1, 3) for offset in (0, 2) for latest in (False, True)]
    if data is not None:
        cases += [(data.draw(_G4_PAGE_LIMIT), data.draw(_G4_PAGE_OFFSET), data.draw(st.booleans())) for _ in range(3)]
    with _g4_store() as (_store, db, _path):
        _g4_seed_row_classes(db, shape)
        full = _g4_ids(get_messages(db, "s1", include_compacted=True))
        for limit, offset, latest in cases:
            page = _g4_ids(get_messages(db, "s1", include_compacted=True, limit=limit, offset=offset, latest=latest))
            if latest:
                end = max(0, len(full) - offset)
                start = 0 if limit is None else max(0, end - limit)
                assert page == full[start:end], (limit, offset, latest)
            else:
                assert page == full[offset:][:limit], (limit, offset, latest)


@pytest.mark.parametrize("read_only", [False, True], ids=["writable", "read-only"])
@_G4_ONE
@given(shape=_g4_row_classes(), data=st.data())
@example(shape={"old_n": 4, "live_pairs": 1, "target": 0}, data=None)
def test_g4_unindexed_audit_paging_keeps_rewound_rows_and_slices_like_a_list(read_only, shape, data):
    grid = [(3, 1), (0, 0), (None, 2), (3, 100), (-1, 0), (3, -1)]
    cases = [(limit, offset, latest) for limit, offset in grid for latest in (False, True)]
    if data is not None:
        cases = [(data.draw(st.one_of(st.none(), st.integers(min_value=-2, max_value=8))),
                  data.draw(st.integers(min_value=-2, max_value=9)), data.draw(st.booleans())) for _ in range(6)]
    with _g4_store() as (_store, db, path):
        _g4_seed_row_classes(db, shape)
        expected = get_messages(db, "s1", include_inactive=True)
        _g4_unindex(db)
        reader_cm = _g4_reader(path) if read_only else _g4_null(db)
        with reader_cm as reader:
            assert get_messages(reader, "s1", include_compacted=True, include_inactive=True) == expected
            for limit, offset, latest in cases:
                page = get_messages(reader, "s1", include_compacted=True, include_inactive=True,
                                    limit=limit, offset=offset, latest=latest)
                want = expected[::-1][offset:][:limit][::-1] if latest else expected[offset:][:limit]
                assert page == want, (limit, offset, latest)


@_G4_ONE
@given(payloads=st.integers(min_value=6, max_value=8))
def test_g4_legacy_page_retains_only_bounded_payloads(payloads):
    """Read-only first (the file stays legacy), then the writable read that also backfills the index."""
    payload_size = 2_000_000
    with _g4_store() as (_store, db, path):
        sid = "legacy-large"
        create_session(db, sid, source="desktop")
        append_messages_batch(db, sid, [{"role": "assistant", "content": f"small-{i}"} for i in range(1_001)],
                              chunk_rows=500)
        first_id = get_messages(db, sid, limit=1)[0]["id"]
        _g4_copy_generation(db, sid, [first_id])
        append_messages_batch(db, sid, [
            {"role": "assistant", "content": chr(65 + i) * payload_size} for i in range(payloads)])
        _g4_unindex(db, sid)
        newest = chr(65 + payloads - 1) * payload_size
        for read_only in (True, False):
            with (_g4_reader(path) if read_only else _g4_null(db)) as reader:
                tracemalloc.start()
                try:
                    page = get_messages(reader, sid, include_compacted=True, latest=True, limit=1)
                    _, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                assert page[0]["content"] == newest
                assert peak < payload_size * 5, (read_only, peak)
        missing = db._read_one(
            "SELECT COUNT(*) FROM messages WHERE display_order IS NULL OR display_identity IS NULL")
        assert missing is not None and missing[0] == 0
        assert [row[0] for row in db._read_all(
            "SELECT display_order FROM messages WHERE content = ? ORDER BY id", ("small-0",))] == [
            first_id, first_id]


@pytest.mark.parametrize("journal_mode", [pytest.param("wal", marks=pytest.mark.requires_wal), "delete"])
@_G4_ONE
@given(text=_G4_WORD)
def test_g4_legacy_page_keeps_one_snapshot_while_a_rewind_commits(journal_mode, text):
    """A writer commit landing in the middle of a legacy page read is invisible to it (WAL); under the rollback
    journal the writer cannot commit until the read releases its snapshot. The read leaves no open transaction."""
    with _g4_store(journal_mode) as (_store, writer, path):
        assert writer._read_one("PRAGMA journal_mode")[0] == journal_mode
        create_session(writer, "snapshot", source="desktop")
        append_message(writer, "snapshot", "assistant", text)
        _g4_unindex(writer)
        writer._conn.execute("PRAGMA busy_timeout = 0")

        def rewind() -> None:
            writer._execute_write(lambda conn: conn.execute(
                "UPDATE messages SET content = 'rewound', active = 0, compacted = 0"), patience_s=0)

        with _g4_reader(path) as reader:
            conn = reader._conn
            assert conn is not None
            outcome: list[str] = []
            with _g4_traced(conn) as statements:
                def mid_scan() -> int:
                    if not outcome and statements and statements[-1].lstrip().startswith("SELECT id, role"):
                        try:
                            rewind()
                            outcome.append("committed")
                        except sqlite3.OperationalError as exc:
                            outcome.append(str(exc))
                    return 0

                conn.set_progress_handler(mid_scan, 1)
                try:
                    page = get_messages(reader, "snapshot", include_compacted=True, latest=True, limit=1)
                finally:
                    conn.set_progress_handler(None, 0)
            assert outcome, "the writer ran in the middle of the scan"
            if journal_mode == "wal":
                assert outcome == ["committed"]
            else:
                assert "locked" in outcome[0]
            assert [(row["active"], row["content"]) for row in page] == [(1, text)]
            assert not conn.in_transaction
            if journal_mode == "delete":
                rewind()
            assert get_messages(reader, "snapshot", include_compacted=True) == []


@_G4_ONE
@given(text=_G4_WORD)
def test_g4_legacy_page_preserves_an_aborted_reads_error(text):
    """A legacy read whose transaction was already aborted when its statement failed raises that failure (not a
    ROLLBACK error), leaves no transaction open, and the next read works."""
    with _g4_store() as (_store, writer, path):
        create_session(writer, "error", source="desktop")
        append_message(writer, "error", "assistant", text)
        _g4_unindex(writer)
        with _g4_reader(path) as reader:
            conn = reader._conn
            assert conn is not None
            aborted: list[str] = []
            with _g4_traced(conn) as statements:
                def abort_then_fail() -> int:
                    if not aborted and statements and statements[-1].lstrip().startswith("SELECT id, role"):
                        conn.execute("ROLLBACK")
                        aborted.append("rolled back")
                        return 1  # interrupt the statement: a real OperationalError
                    return 0

                conn.set_progress_handler(abort_then_fail, 1)
                try:
                    with pytest.raises(sqlite3.OperationalError, match="interrupted"):
                        get_messages(reader, "error", include_compacted=True, limit=1)
                finally:
                    conn.set_progress_handler(None, 0)
            assert aborted == ["rolled back"]
            assert not conn.in_transaction
            assert get_messages(reader, "error", include_compacted=True)[0]["content"] == text


@_G4_ONE
@given(limit=st.integers(min_value=60, max_value=120))
def test_g4_display_paging_and_append_work_is_bounded(limit):
    """Page and identity-lookup work scale with the page, not the transcript: 10x rows do not cost 10x VM steps."""
    with _g4_store("delete") as (_store, db, _path):
        assert not db._wal_active  # reads run on the writer connection the counter observes
        for sid, count in (("small", 150), ("large", 1_500)):
            create_session(db, sid, source="desktop")
            append_messages_batch(db, sid, [{"role": "assistant", "content": f"row-{i}"} for i in range(count)],
                                  chunk_rows=500)
        reads = []
        for sid in ("small", "large"):
            with _g4_steps(db._conn, 100) as counter:
                page = get_messages(db, sid, include_compacted=True, latest=True, limit=limit)
            assert len(page) == limit
            reads.append(counter[0])
        assert reads[1] < reads[0] * 3, reads

        def seed(sid: str, count: int) -> None:
            create_session(db, sid, source="desktop")
            db._execute_write(lambda conn: conn.executemany(
                "INSERT INTO messages (session_id, role, content, timestamp, display_order) "
                "VALUES (?, 'assistant', ?, ?, ?)",
                [(sid, f"row-{index}", 100_000.0, index + 1) for index in range(count)]))

        seed("write-small", 600)
        seed("write-large", 6_000)
        appends = []
        for sid in ("write-small", "write-large"):
            with _g4_steps(db._conn, 10) as counter:
                append_message(db, sid, role="user", content="fresh", timestamp=100_000.0)
            appends.append(counter[0])
        assert appends[1] < appends[0] * 3, appends


@_G4_FEW
@given(ask=_G4_WORD, work=_G4_WORD, answer=_G4_WORD)
def test_g4_composite_handoff_keeps_live_turn_identity_and_first_position(ask, work, answer):
    sid = "composite"
    with _g4_store() as (_store, db, path):
        create_session(db, sid, source="desktop")
        original_id = append_message(db, sid, role="user", content=f"live {ask}", timestamp=100.0)
        later_id = append_message(db, sid, role="assistant", content=f"later {answer}", timestamp=200.0)
        _g4_archive_all(db, sid)
        carrier = (f"{_MERGED_PRIOR_CONTEXT_HEADER}\nlive {ask}\n\n{_MERGED_SUMMARY_DELIMITER}\n\n{SUMMARY_PREFIX}\n\n"
                   f"{HISTORICAL_TASK_HEADING}\n{work}\n\n{_SUMMARY_END_MARKER}")
        uid = db._read_one("SELECT message_uid FROM messages WHERE id = ?", (original_id,))[0]
        carrier_id = append_message(db, sid, role="user", content=carrier, timestamp=100.0, message_uid=uid)
        # Rows written before display_order existed: the lazy backfill uses the normalized user-turn key.
        db._execute_write(lambda conn: conn.execute("UPDATE messages SET display_order = NULL WHERE session_id = ?",
                                                    (sid,)))
        for read_only in (True, False):  # read-only first: the writable read backfills the index
            with (_g4_reader(path) if read_only else _g4_null(db)) as reader:
                shown = get_messages(reader, sid, include_compacted=True)
            assert _g4_ids(shown) == [carrier_id, later_id], read_only
            assert shown[0]["content"] == carrier and original_id not in _g4_ids(shown)
            assert not {"display_identity", "display_order"} & set(shown[0])
            json.dumps(shown)
        # SQLite stores -0.0 and 0.0 as one value: one hashed identity; equal hashes still keep both live turns.
        first_id = append_message(db, sid, role="assistant", content="same", timestamp=-0.0)
        newest_id = append_message(db, sid, role="assistant", content="same", timestamp=0.0)
        assert db._read_one("SELECT COUNT(DISTINCT display_identity) FROM messages WHERE id IN (?, ?)",
                            (first_id, newest_id))[0] == 1
        assert [m["id"] for m in get_messages(db, sid, include_compacted=True) if m["content"] == "same"] == [
            first_id, newest_id]


@_G4_FEW
@given(rows=st.integers(min_value=2, max_value=5), data=st.data())
def test_g4_reopen_replaces_a_wide_identity_trigger_and_reactions_keep_display_identity(rows, data):
    with tempfile.TemporaryDirectory(prefix="g4-trigger-") as tmp, _g4_profile_db():
        scope = profile_scope(home=Path(tmp))
        with open_persistence(scope) as first:
            path = Path(raw_holder(first).db_path)
        conn = sqlite3.connect(path)
        conn.execute("DROP TRIGGER IF EXISTS messages_display_identity_update")
        conn.execute(
            "CREATE TRIGGER messages_display_identity_update AFTER UPDATE OF role, content, timestamp, "
            "tool_call_id, tool_calls, tool_name, display_kind, display_metadata ON messages "
            "BEGIN UPDATE messages SET display_identity = NULL, display_order = NULL WHERE id = new.id; END")
        conn.commit()
        conn.close()
        with open_persistence(scope) as store:
            db = raw_holder(store)
            trigger_sql = db._conn.execute(
                "SELECT sql FROM sqlite_master WHERE name = 'messages_display_identity_update'").fetchone()[0]
            assert "display_metadata" not in trigger_sql and "display_kind" in trigger_sql
            sid = "metadata"
            create_session(db, sid, source="desktop")
            row_ids = [append_message(db, sid, role="assistant", content=f"row-{i}", timestamp=100.0)
                       for i in range(rows)]
            snapshot = "SELECT id, display_order, display_identity FROM messages WHERE session_id = ? ORDER BY id"
            before = db._conn.execute(snapshot, (sid,)).fetchall()
            target = data.draw(st.sampled_from(row_ids))
            changes = db._conn.total_changes
            set_message_reaction(db, sid, target, data.draw(st.sampled_from(["👍", "🎉", "x"])), author="user")
            # The reacted row and its session's transcript_revision, nothing else.
            assert db._conn.total_changes - changes == 2
            assert db._conn.execute(snapshot, (sid,)).fetchall() == before
            changes = db._conn.total_changes
            get_messages(db, sid, include_compacted=True)
            assert db._conn.total_changes == changes


@_G4_FEW
@given(others=st.integers(min_value=1, max_value=4))
def test_g4_display_backfill_rewrites_only_the_changed_identity_group(others):
    sid = "identity-update"
    with _g4_store() as (_store, db, _path):
        create_session(db, sid, source="desktop")
        first = append_message(db, sid, role="assistant", content="same", timestamp=100.0)
        append_message(db, sid, role="assistant", content="same", timestamp=100.0)
        unaffected = [append_message(db, sid, role="assistant", content=f"other {i}", timestamp=100.0)
                      for i in range(others)]
        cols = "SELECT display_order, display_identity FROM messages WHERE id = ?"
        before = [db._conn.execute(cols, (row,)).fetchone() for row in unaffected]
        db._execute_write(lambda conn: conn.execute("UPDATE messages SET content = ? WHERE id = ?",
                                                    ('"changed"', first)))
        changes = db._conn.total_changes
        get_messages(db, sid, include_compacted=True)
        assert db._conn.total_changes - changes == 2
        assert db._conn.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id = ? AND (display_order IS NULL OR display_identity IS NULL)",
            (sid,)).fetchone()[0] == 0
        assert [db._conn.execute(cols, (row,)).fetchone() for row in unaffected] == before


@_G4_FEW
@given(copies=st.integers(min_value=2, max_value=4))
def test_g4_legacy_store_is_readable_read_only_then_lazily_migrated(copies):
    with tempfile.TemporaryDirectory(prefix="g4-legacy-") as tmp, _g4_profile_db():
        scope = profile_scope(home=Path(tmp))
        with open_persistence(scope) as store:
            writer = raw_holder(store)
            path = Path(writer.db_path)
            create_session(writer, "legacy", source="desktop")
            ids = [append_message(writer, "legacy", role="assistant", content="same", timestamp=1.0)
                   for _ in range(copies)]
            missing = writer._read_one(
                "SELECT COUNT(*) FROM messages WHERE display_order IS NULL OR display_identity IS NULL")
            assert missing is not None and missing[0] == 0
        conn = sqlite3.connect(path)
        for trigger in ("messages_display_order_insert", "messages_display_visibility_update",
                        "messages_display_identity_update", "messages_display_identity_delete"):
            conn.execute(f"DROP TRIGGER IF EXISTS {trigger}")
        for index in ("idx_messages_display_page", "idx_messages_display_backfill", "idx_messages_display_identity",
                      "idx_messages_session_id"):
            conn.execute(f"DROP INDEX IF EXISTS {index}")
        columns = {row[1] for row in conn.execute("PRAGMA table_info(messages)")}
        for column in ("display_order", "display_identity"):
            if column in columns:
                conn.execute(f"ALTER TABLE messages DROP COLUMN {column}")
        conn.commit()
        conn.close()
        with _g4_reader(path) as reader:
            legacy = get_messages(reader, "legacy", include_compacted=True)
            assert _g4_ids(legacy) == ids
            json.dumps(legacy)
            assert "display_order" not in {row[1] for row in reader._conn.execute("PRAGMA table_info(messages)")}
        with open_persistence(scope) as store:
            migrated = raw_holder(store)
            assert _g4_ids(get_messages(migrated, "legacy", include_compacted=True)) == ids
            columns = {row[1] for row in migrated._conn.execute("PRAGMA table_info(messages)")}
            assert {"display_order", "display_identity"} <= columns
            assert migrated._conn.execute(
                "SELECT COUNT(*) FROM messages WHERE display_order IS NULL OR display_identity IS NULL").fetchone()[0] == 0


@st.composite
def _g4_generations(draw: st.DrawFn) -> dict[str, Any]:
    n = draw(st.integers(min_value=1, max_value=5))
    roles = draw(st.lists(st.sampled_from(["user", "assistant"]), min_size=n, max_size=n))
    copied = draw(st.lists(st.integers(min_value=0, max_value=n - 1), min_size=1, max_size=n, unique=True))
    later = draw(st.integers(min_value=0, max_value=2))
    return {"roles": roles, "copied": sorted(copied), "later": later}


@_G4_ONE
@given(gen=_g4_generations(), archive_first=st.booleans(), data=st.data())
@example(gen={"roles": ["assistant", "assistant"], "copied": [0, 1], "later": 1}, archive_first=True, data=None)
def test_g4_generation_copies_show_once_in_original_position_before_paging(gen, archive_first, data):
    """Compaction copies of messages collapse to one row at the original's position (even when the copy lands
    after a newer message), whether the original is live or archived, and paging runs over the deduped set."""
    sid = "s1"
    with _g4_store() as (_store, db, _path):
        create_session(db, sid, source="cli")
        originals = [{"role": role, "content": f"msg {i}", "timestamp": 100.0 * (i + 1)}
                     for i, role in enumerate(gen["roles"])]
        append_messages_batch(db, sid, originals)
        ids = _g4_ids(get_messages(db, sid))
        if archive_first:
            _g4_archive_all(db, sid)
        newer = [append_message(db, sid, role="user", content=f"newer {k}", timestamp=10_000.0 + k)
                 for k in range(gen["later"])]
        _g4_copy_generation(db, sid, [ids[i] for i in gen["copied"]])
        shown = get_messages(db, sid, include_compacted=True)
        assert _g4_contents(shown) == [m["content"] for m in originals] + [f"newer {k}" for k in range(gen["later"])]
        assert _g4_ids(shown) == ids + newer  # live row wins, else the first archived generation
        full = _g4_ids(shown)
        pages = [(2, 2), (1, len(full) - 1), (3, 0)] if data is None else [
            (data.draw(st.integers(min_value=1, max_value=4)), data.draw(st.integers(min_value=0, max_value=6)))]
        for limit, offset in pages:
            assert _g4_ids(get_messages(db, sid, include_compacted=True, limit=limit, offset=offset)) == \
                full[offset:offset + limit]


@_G4_FEW
@given(original_live=st.booleans())
def test_g4_dedupe_prefers_the_live_row_then_the_first_archived_generation(original_live):
    sid = "s1"
    with _g4_store() as (_store, db, _path):
        create_session(db, sid, source="cli")
        append_messages_batch(db, sid, [{"role": "user", "content": "dup q"}])
        gen1 = _g4_ids(get_messages(db, sid))
        _g4_copy_generation(db, sid, gen1)
        shown = get_messages(db, sid, include_compacted=True)
        assert len(shown) == 1 and shown[0]["active"] == 1 and shown[0]["id"] == gen1[0]
        if not original_live:
            _g4_archive_all(db, sid)
            _g4_copy_generation(db, sid, gen1)
            audit = _g4_ids(get_messages(db, sid, include_inactive=True))
            assert len(audit) == 3 and audit[-1] > gen1[0]
            shown = get_messages(db, sid, include_compacted=True)
            assert _g4_ids(shown) == gen1


@_G4_ONE
@given(calls=st.lists(st.text(alphabet="abcdef0123456789-", min_size=1, max_size=8), min_size=1, max_size=4,
                      unique=True), copy=st.booleans())
@example(calls=["call-1", "call-2"], copy=False)
@example(calls=["call-1"], copy=True)
def test_g4_distinct_tool_calls_stay_apart_and_their_copies_collapse(calls, copy):
    sid = "s1"
    with _g4_store() as (_store, db, _path):
        create_session(db, sid, source="cli")

        def seed(conn: sqlite3.Connection) -> None:
            for cid in calls:
                conn.execute(
                    "INSERT INTO messages (session_id, role, content, tool_call_id, tool_name, timestamp, active,"
                    " compacted) VALUES (?, 'tool', 'identical result', ?, 'search', 1700000000.0, 1, 0)", (sid, cid))

        db._execute_write(seed)
        if copy:
            _g4_copy_generation(db, sid, _g4_ids(get_messages(db, sid)))
        shown = get_messages(db, sid, include_compacted=True)
        assert [m["tool_call_id"] for m in shown] == calls


# == 3. settled-result compaction (test_settled_result_compaction.py) ============================================

_G4_T0, _G4_DAY = 1_800_000_000.0, 86400.0
_G4_TRANSCRIPT_FIELDS = ("last_reasoning", "tools", "_turn_user_row")


class G4Clock:
    """Virtual time for the compaction's persisted marks: moving to ``at`` ages every stored mark (and every
    tracked settlement time) by the difference, which is what that much wall time would do to them."""

    def __init__(self, holder: StoreHolder) -> None:
        self.holder, self.now = holder, _G4_T0

    def at(self, when: float) -> None:
        delta, self.now = when - self.now, when
        if not delta:
            return

        def age(conn: sqlite3.Connection) -> None:
            row = conn.execute("SELECT value FROM state_meta WHERE key=?", (_settled_results.STATE_KEY,)).fetchone()
            if row is None:
                return
            state = json.loads(row[0])
            state["marks"] = [[at - delta, top] for at, top in state["marks"]]
            state["waiting"] = {key: None if at is None else at - delta for key, at in state["waiting"].items()}
            conn.execute("UPDATE state_meta SET value=? WHERE key=?", (json.dumps(state), _settled_results.STATE_KEY))

        self.holder._execute_write(age)


@contextmanager
def _g4_owner() -> Iterator[tuple[Any, StoreHolder, int, G4Clock]]:
    with _g4_store() as (store, holder, _path):
        yield store, holder, begin_runtime_epoch(holder, instance_id="owner"), G4Clock(holder)


def _g4_args(sid: str, request: str) -> dict[str, Any]:
    return dict(principal_id="api", session_id=sid, request_id=request, payload={"text": f"ask {request}"})


def _g4_admit(store: Any, holder: StoreHolder, epoch: int, sid: str, request: str) -> dict[str, Any]:
    if get_session(holder, sid) is None:
        store.sessions.create(NewSession(session_id=sid, source="api_server"))
    admit_session_input(holder, epoch=epoch, **_g4_args(sid, request))
    return claim_session_input(holder, epoch=epoch, session_id=sid)


def _g4_settle(store: Any, holder: StoreHolder, epoch: int, sid: str, request: str) -> str:
    reply, bulk = f"reply to {request}", "weighing " * 40
    row = _g4_admit(store, holder, epoch, sid, request)
    retain_result(store, epoch=epoch, row=row, result={
        "result": {"final_response": reply, "completed": True, "last_reasoning": bulk,
                   "messages": [{"role": "user", "content": f"ask {request}"},
                                {"role": "assistant", "content": None, "reasoning": bulk},
                                {"role": "assistant", "content": reply}]},
        "usage": {"input_tokens": 7, "output_tokens": 3}, "session_usage": {"input_tokens": 70}})
    return row["admission_id"]


def _g4_stored(store: Any, admission_id: str) -> Any:
    return store.state_meta.get(RESULT_PREFIX + admission_id)


def _g4_is_compact(store: Any, admission_id: str) -> bool:
    value = json.loads(_g4_stored(store, admission_id))["result"]
    return value["messages"] == [] and not any(field in value for field in _G4_TRANSCRIPT_FIELDS)


def _g4_compact(store: Any, clock: G4Clock, at: float | None = None, **bounds: int) -> int:
    if at is not None:
        clock.at(at)
    if not bounds:
        return store.maintenance.compact_settled_results()
    return clock.holder._execute_write(lambda conn: _settled_results.compact_settled_results(conn, **bounds))


def _g4_assert_drained(store: Any, clock: G4Clock) -> None:
    """A pass with nothing due compacts nothing and opens no write transaction."""
    clock.at(clock.now + 60)
    with _g4_traced(clock.holder._conn) as statements:
        assert store.maintenance.compact_settled_results() == 0
    assert not [s for s in statements if s.lstrip().upper().startswith(("BEGIN", "INSERT", "UPDATE", "DELETE"))]


def _g4_state(holder: StoreHolder) -> dict[str, Any] | None:
    row = holder._read_one("SELECT value FROM state_meta WHERE key=?", (_settled_results.STATE_KEY,))
    return None if row is None else json.loads(row[0])


def _g4_housekeeping_tick(until: Any) -> None:
    """One tick of the real gateway housekeeping loop on its own thread, stopped once ``until()`` holds."""
    from gateway.run import _start_gateway_housekeeping

    stop = threading.Event()
    worker = threading.Thread(target=_start_gateway_housekeeping, args=(stop,), kwargs={"interval": 3600},
                              daemon=True)
    worker.start()
    try:
        deadline = time.monotonic() + 20
        while not until():
            assert time.monotonic() < deadline, "the housekeeping tick never compacted"
            time.sleep(0.02)
    finally:
        stop.set()
        worker.join(30)
    assert not worker.is_alive()


@_G4_ONE
@given(request=_G4_WORD, early=st.integers(min_value=60, max_value=3_000))
def test_g4_a_retry_replays_byte_identically_inside_the_horizon_and_keeps_its_reply_after(request, early):
    with _g4_owner() as (store, holder, epoch, clock):
        admission_id = _g4_settle(store, holder, epoch, "live", request)
        raw, before = _g4_stored(store, admission_id), admission_result(store, admission_id)
        _g4_housekeeping_tick(lambda: _g4_state(holder) is not None)  # the gateway tick records the first mark
        assert _g4_compact(store, clock, _G4_T0 + RETRY_HORIZON_S - early) == 0
        assert _g4_stored(store, admission_id) == raw and admission_result(store, admission_id) == before
        clock.at(_G4_T0 + RETRY_HORIZON_S + 1)
        _g4_housekeeping_tick(lambda: _g4_is_compact(store, admission_id))
        kept = {k: v for k, v in before["result"].items() if k not in ("messages", *_G4_TRANSCRIPT_FIELDS)}
        assert admission_result(store, admission_id) == {**before, "result": {**kept, "messages": []}}
        assert kept["final_response"] == f"reply to {request}" and kept["completed"] is True
        assert get_session(holder, "live")
        replay, _ = admit_session_input(holder, epoch=epoch, **_g4_args("live", request))
        assert (replay["admission_id"], replay["status"], replay["outcome"]) == (admission_id, "terminal", "completed")


@pytest.mark.parametrize(("status", "outcome"), [("started", None), ("queued", None), ("unknown", None),
                                                 ("terminal", "steering")])
@_G4_ONE
@given(held_until=st.integers(min_value=1, max_value=3), settle_gap=st.integers(min_value=1, max_value=2))
def test_g4_an_unsettled_admission_is_never_compacted_and_ages_from_settlement(status, outcome, held_until,
                                                                               settle_gap):
    with _g4_owner() as (store, holder, epoch, clock):
        held = _g4_settle(store, holder, epoch, "held", "r1")
        done = _g4_settle(store, holder, epoch, "done", "r2")

        def set_row(*values: Any) -> None:
            holder._execute_write(lambda conn: conn.execute(
                "UPDATE session_admissions SET status=?, outcome=? WHERE admission_id=?", (*values, held)))

        set_row(status, outcome)
        raw = _g4_stored(store, held)
        held_at, settled_at = held_until * _G4_DAY, (held_until + settle_gap) * _G4_DAY
        assert _g4_compact(store, clock) == 0
        assert _g4_compact(store, clock, _G4_T0 + held_at) == 0
        set_row("terminal", "completed")
        assert _g4_compact(store, clock, _G4_T0 + settled_at) == 0
        assert _g4_compact(store, clock, _G4_T0 + RETRY_HORIZON_S + held_at) == 1
        assert _g4_is_compact(store, done) and _g4_stored(store, held) == raw, "settled later: inside the horizon"
        assert _g4_compact(store, clock, _G4_T0 + RETRY_HORIZON_S + settled_at) == 1 and _g4_is_compact(store, held)
        _g4_assert_drained(store, clock)


@_G4_ONE
@given(settled_n=st.integers(min_value=1, max_value=5))
def test_g4_more_than_256_long_lived_unknown_admissions_do_not_stall_compaction(settled_n):
    with _g4_owner() as (store, holder, epoch, clock):
        for n in range(257):
            _g4_admit(store, holder, epoch, f"paused-{n}", f"u{n}")
        holder._execute_write(lambda conn: conn.execute("UPDATE session_admissions SET status='unknown'"))
        settled = [_g4_settle(store, holder, epoch, "live", f"r{n}") for n in range(settled_n)]
        assert _g4_compact(store, clock) == 0
        assert _g4_compact(store, clock, _G4_T0 + RETRY_HORIZON_S + 1) == settled_n
        assert all(_g4_is_compact(store, aid) for aid in settled)
        _g4_assert_drained(store, clock)


@_G4_ONE
@given(total=st.integers(min_value=3, max_value=6), data=st.data())
@example(total=5, data=None)
def test_g4_a_pass_is_bounded_and_one_settled_after_a_mark_waits_for_the_next(total, data):
    first = 2 if data is None else data.draw(st.integers(min_value=1, max_value=total - 2))
    with _g4_owner() as (store, holder, epoch, clock):
        ids = [_g4_settle(store, holder, epoch, f"s{n % 2}", f"r{n}") for n in range(total)]
        assert _g4_compact(store, clock) == 0
        late = _g4_settle(store, holder, epoch, "s0", "late")
        clock.at(_G4_T0 + RETRY_HORIZON_S + 1)
        passes = [_g4_compact(store, clock, max_rows=first), _g4_compact(store, clock, max_chars=1),
                  _g4_compact(store, clock)]
        assert passes == [first, 1, total - first - 1]
        assert all(_g4_is_compact(store, aid) for aid in ids) and not _g4_is_compact(store, late)
        _g4_assert_drained(store, clock)
        assert _g4_compact(store, clock, _G4_T0 + 2 * RETRY_HORIZON_S + 2) == 1 and _g4_is_compact(store, late)
        # Cancelled waiting rows without saved results also spend the max_rows pass budget.
        for n in range(5):
            _g4_admit(store, holder, epoch, f"cancel-{n}", f"c{n}")
        assert _g4_compact(store, clock, _G4_T0 + 3 * RETRY_HORIZON_S) == 0
        holder._execute_write(lambda conn: conn.execute(
            "UPDATE session_admissions SET status='terminal', outcome='cancelled' WHERE status!='terminal'"))
        assert _g4_compact(store, clock, _G4_T0 + 3 * RETRY_HORIZON_S + 3600) == 0
        assert _g4_compact(store, clock, _G4_T0 + 4 * RETRY_HORIZON_S + 3601, max_rows=2) == 0
        state = _g4_state(holder)
        assert state is not None and len(state["waiting"]) == 3


@_G4_ONE
@given(request=_G4_WORD)
def test_g4_a_session_deleted_inside_the_horizon_is_left_to_retirement(request):
    with _g4_owner() as (store, holder, epoch, clock), tempfile.TemporaryDirectory(prefix="g4-media-") as media:
        gone, kept = _g4_settle(store, holder, epoch, "gone", request), _g4_settle(store, holder, epoch, "kept", "r2")
        assert _g4_compact(store, clock) == 0
        snap = get_session(holder, "gone")
        mutate_runtime_session(holder, epoch=epoch, principal_id="human", session_id="gone", request_id="del",
                               operation="delete", payload={}, expected_revision=snap["runtime_revision"],
                               expected_generation=snap["runtime_generation"], media_root=media)
        retired = _g4_stored(store, gone)
        assert _g4_compact(store, clock, _G4_T0 + RETRY_HORIZON_S + 1) == 1
        assert _g4_stored(store, gone) == retired and _g4_is_compact(store, kept)
