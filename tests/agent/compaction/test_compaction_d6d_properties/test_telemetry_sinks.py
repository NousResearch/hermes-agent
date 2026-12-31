"""Zero-mock properties for compaction telemetry: the attempt log line, ``hermes.compaction`` v1 Relay marks, the
``post_compaction`` plugin hook and the shared-metrics compression row, read from their REAL sinks.

Every example runs a real ``AIAgent`` (loopback ``FakeLLMServer`` routing) bound to a private real store
(``open_persistence`` in its own ``TemporaryDirectory``) inside a real NeMo Relay turn
(``SESSION_COORDINATOR.acquire_conversation`` + ``begin_turn``). The sinks:

* attempt records: the ``context compression attempt telemetry: {json}`` INFO line, captured by a log handler;
* Relay marks: the real Relay ATOF file sink (``HERMES_NEMO_RELAY_PLUGINS_TOML`` -> ``events.jsonl``);
* shared metrics: ``telemetry.shared_metrics.enabled: true`` in the profile config, so the real shared-metrics
  runtime emits its ``hermes.compression`` process mark into the same Relay (and its store);
* ``post_compaction``: a real user plugin in ``$HERMES_HOME/plugins`` (enabled in config.yaml, loaded by
  ``discover_plugins(force=True)``) with a recording callback and a callback that always raises.

Properties:

1. Hermes route, every reachable exit (llm summary, deterministic fallback, aborted summary, empty engine
   transcript, gate blocked by a really recorded cooldown, overflow blocked by a real structural backoff while a
   cooldown is active, stale snapshot and cancelled commit fence after a commit, pool saturation after a bypassed
   attempt, ownership lost to a real compression child, unreadable ownership row, split failure after the archive
   (caller-owned or in-place engine list), partial ``verbatim_tail`` commit): each attempt logs exactly ONE record
   with a fresh attempt id and emits exactly ONE mark carrying that id; the mark is ``compaction`` iff the history
   was rewritten, else ``compaction.attempt``; the v1 field set and closed enums hold; ``tokens_reclaimed ==
   before - after`` when rewritten and ``None`` otherwise; no sink ever carries transcript, summary or focus text;
   ``post_compaction`` fires once per ``compaction`` mark with matching numbers, and a raising callback never
   changes the result; the shared-metrics row is counted once for a hermes-route attempt and never for a
   bypassed exit (gate, ownership, saturation), with the coarse trigger and fill bucket.
2. A persistence-detached fork (``_persist_disabled``) still compacts and prunes but publishes nothing.
3. Codex app-server route (native skip, committed, failed, raising compact, refused required checkpoint) and a
   Codex-native compaction Hermes only observed: one record and one ``provider_native`` mark per exit, no shared
   row, the original exception re-raised.
4. A committed proactive tool-result prune publishes one ``prune_tool_results`` compaction.
5. Publishing never raises into its caller: with no Relay target and no hook nothing is built; a record that
   cannot be built logs WARNING (with traceback) once, then DEBUG.
6. ``compression_fields`` keeps every precise automatic trigger in the coarse ``auto`` bucket.

Stand-ins (each an input or a boundary, never a patched production function):

* ``FakeLLMServer`` loopback for the agent's routing; no request reaches it (the summary call is overridden).
* ``_C5Compressor``: a ``ContextCompressor`` subclass overriding only ``_call_summary_llm`` (summary text, or a
  raise for the failure paths) and, when a cell asks, ``compress`` (empty result / in-place rewrite of the input).
* ``_C5CodexTransport``: the Codex app-server session transport (``compact_thread`` / ``close``) returning real
  ``TurnResult`` values or raising; set as ``_codex_session`` on a real agent with ``api_mode`` and
  ``codex_app_server_auto_compaction`` set on that one instance (the app-server subprocess is not spawned).
* ``_C5FrozenRow``: a caller-supplied ``verbatim_tail`` row that refuses new keys, so the post-archive
  ``stamp_db_persisted_markers`` bookkeeping write really fails after the in-place archive committed.
* An unreadable ownership row is a real corrupt ``sessions.started_at`` cell written with ``sqlite3``.
* Pool saturation holds every real admission slot through ``_try_admit_compression_job`` (released after); the
  bypassed attempt before it calls ``compress_context`` directly, on the thread that then meets the full pool
  (``AIAgent._compress_context`` runs attempts on a pool worker, whose thread-local metric state is its own).
* ``_persist_disabled`` and ``tail_token_budget`` are set on one real instance.
* Cold-state resets: ``relay_runtime._reset_for_tests`` / ``relay_shared_metrics._reset_for_tests`` around each
  example's Relay world, ``plugins._reset_plugin_managers_for_tests`` after each test, and ``display._warned``.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import sqlite3
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from hypothesis import Phase, example, given, settings
from hypothesis import strategies as st

from agent import relay_runtime
from agent.compaction import conversation_compression as cc
from agent.compaction.context_compressor import _DB_PERSISTED_MARKER, ContextCompressor
from agent.compaction.conversation_compression import CompressionCommitFence
from agent.compaction.persistence.store import CompressionCheckpointUnavailable
from agent.compaction.ui import display
from agent.model_metadata import estimate_messages_tokens_rough
from agent.transports.codex_app_server_session import TurnResult
from hermes_cli import plugins
from hermes_cli.observability import relay_shared_metrics
from hermes_cli.observability.shared_metrics_fields import compression_fields
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fakes.fake_llm_provider import FakeLLMServer, write_hermes_home
from tests.fixtures.storage_seed import seed_session

_C5_SID = "c5-session"
_C5_SECRET = "TOPSECRET_TRANSCRIPT_TEXT"
_C5_SUMMARY = "SANITIZED SUMMARY 5e1f"
_C5_FOCUS = "FOCUS_TOPIC_SENTINEL"
_C5_PREFIX = "context compression attempt telemetry: "
_C5_MARKS = ("compaction", "compaction.attempt")
_C5_V1_FIELDS = {
    "harness", "kind", "scope", "official", "method", "trigger", "trigger_class", "overflow_reason", "outcome",
    "failure_class", "attempt_id", "session_id", "tokens_before", "tokens_after", "tokens_reclaimed",
    "token_count_method", "messages_before", "messages_after", "items_dropped", "context_limit", "threshold_tokens",
    "protected_head_tokens", "middle_window_tokens", "protected_tail_tokens", "duration_ms",
    "summary_generation_ms", "aux_call_duration_ms", "queue_wait_ms", "commit_ms", "summarizer_provider",
    "summarizer_model", "tool_results_pruned", "reasoning_items_pruned", "summary_input_omitted_chars",
    "compression_count", "in_place", "session_rotated", "split_status", "cache_break", "has_focus_topic",
}
_C5_AUTO = ("pre_api", "post_tool", "idle", "turn_start_threshold", "engine_preflight", "gateway_hygiene")
_C5_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_C5_PLUGIN = '''import json, os


def _record(**kw):
    with open(os.path.join(os.environ["HERMES_HOME"], "c5-hooks.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(kw) + "\\n")


def _boom(**_kw):
    raise RuntimeError("observer plugin bug")


def register(ctx):
    ctx.register_hook("post_compaction", _record)
    ctx.register_hook("post_compaction", _boom)
'''
_C5_ATOF = '''version = 1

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
'''


# -- boundary implementations ----------------------------------------------------------------------------------


class _C5Compressor(ContextCompressor):
    """The shipped compressor; only the summary-model call (and, per cell, ``compress``) is answered locally."""

    summary: str | None = _C5_SUMMARY
    engine: Callable[[ContextCompressor, list], list] | None = None
    summary_calls: int = 0

    def _call_summary_llm(self, messages, prompt_started_at, data_use=frozenset()):
        self.summary_calls += 1
        if self.summary is None:
            raise RuntimeError(f"summary provider down {_C5_SECRET}")
        return self.summary

    def compress(self, messages, *args, **kwargs):
        if self.engine is None:
            return super().compress(messages, *args, **kwargs)
        return self.engine(self, messages)


def _c5_in_place_engine(comp: ContextCompressor, messages: list) -> list:
    """An engine that rewrites the caller's list itself and hands that same list back."""
    messages[:] = ContextCompressor.compress(comp, list(messages))
    return messages


class _C5FrozenRow(dict):
    """A caller's kept-tail row whose persisted flag is read-only: the post-archive marker stamp fails on it."""

    def __setitem__(self, key, value):
        if key == _DB_PERSISTED_MARKER:
            raise TypeError("read-only persisted flag")
        super().__setitem__(key, value)


class _C5CodexTransport:
    def __init__(self, result: TurnResult | BaseException) -> None:
        self.result = result

    def compact_thread(self) -> TurnResult:
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result

    def close(self) -> None:
        return None


# -- world: real store, real agent, real Relay turn, real sinks ------------------------------------------------


@pytest.fixture(scope="module")
def llm() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


@pytest.fixture(autouse=True)
def _c5_profile(llm: FakeLLMServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The test's HERMES_HOME: loopback routing, shared metrics on, the observer plugin enabled and loaded."""
    home = Path(os.environ["HERMES_HOME"])
    plugin = home / "plugins" / "c5obs"
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.yaml").write_text("name: c5obs\nversion: 0.1.0\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(_C5_PLUGIN, encoding="utf-8")
    write_hermes_home(home, llm.base_url, extra_config="plugins:\n  enabled:\n    - c5obs\n")
    config = home / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8").replace("    enabled: false\n", "    enabled: true\n", 1),
                      encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    plugins.discover_plugins(force=True)
    try:
        yield home
    finally:
        plugins._reset_plugin_managers_for_tests()


class _C5Log(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@contextmanager
def _c5_capture(name: str, level: int) -> Iterator[_C5Log]:
    logger, handler = logging.getLogger(name), _C5Log()
    previous = logger.level
    logger.setLevel(level)
    logger.addHandler(handler)
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous)


@dataclass
class _C5World:
    llm: FakeLLMServer
    store: Any
    db_path: Path
    agents: list[Any] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)
    marks: list[dict[str, Any]] = field(default_factory=list)
    metrics: list[dict[str, Any]] = field(default_factory=list)
    hooks: list[dict[str, Any]] = field(default_factory=list)

    def agent(self, **compressor_kwargs: Any) -> tuple[Any, _C5Compressor]:
        from run_agent import AIAgent

        agent = AIAgent(
            base_url=self.llm.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
            quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
            session_id=_C5_SID, persistence=self.store,
        )
        comp = _C5Compressor(
            model="fake-model", provider="custom", base_url=self.llm.base_url, api_key="sk-fake-e2e",
            threshold_percent=0.5, quiet_mode=True, config_context_length=100_000, **compressor_kwargs,
        )
        comp.tail_token_budget = 10
        comp.bind_session_state(session_db=self.store, session_id=_C5_SID, persistence=self.store)
        agent.context_compressor = comp
        self.agents.append(agent)
        return agent, comp


@contextmanager
def _c5_world(llm: FakeLLMServer) -> Iterator[_C5World]:
    """One example's private store + Relay turn; the sinks are read back after the Relay host shuts down."""
    home = Path(os.environ["HERMES_HOME"])
    hooks = home / "c5-hooks.jsonl"
    hooks.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="c5-") as tmp:
        atof = Path(tmp) / "atof"
        atof.mkdir()
        toml = Path(tmp) / "plugins.toml"
        toml.write_text(_C5_ATOF.format(out=json.dumps(str(atof))), encoding="utf-8")
        previous_toml = os.environ.get(relay_runtime.RELAY_PLUGINS_CONFIG_ENV)
        os.environ[relay_runtime.RELAY_PLUGINS_CONFIG_ENV] = str(toml)
        relay_shared_metrics._reset_for_tests()
        relay_runtime._reset_for_tests()
        store = open_persistence(profile_scope(home=Path(tmp) / "home"))
        seed_session(store, _C5_SID, "cli")
        world = _C5World(llm, store, Path(tmp) / "home" / "state.db")
        coordinator, profile = relay_runtime.SESSION_COORDINATOR, relay_runtime.current_profile_key()
        try:
            lease = coordinator.acquire_conversation(profile_key=profile, session_id=_C5_SID, platform="cli")
            turn = coordinator.begin_turn(lease, turn_id="c5-turn", task_id="c5-task")
            with _c5_capture("agent.compaction.conversation_compression", logging.INFO) as log:
                try:
                    yield world
                finally:
                    coordinator.end_turn(turn, outcome="success")
                    coordinator.finalize_conversation(profile_key=profile, session_id=_C5_SID)
            world.records = [json.loads(r.getMessage().split(_C5_PREFIX, 1)[1])
                             for r in log.records if _C5_PREFIX in r.getMessage()]
        finally:
            for agent in world.agents:
                agent.close()
            relay_shared_metrics._reset_for_tests()
            relay_runtime._reset_for_tests()
            store.close()
            if previous_toml is None:
                os.environ.pop(relay_runtime.RELAY_PLUGINS_CONFIG_ENV, None)
            else:
                os.environ[relay_runtime.RELAY_PLUGINS_CONFIG_ENV] = previous_toml
        events = [json.loads(line) for line in (atof / "events.jsonl").read_text(encoding="utf-8").splitlines()
                  if line.strip()]
        world.marks = [e for e in events if e.get("kind") == "mark" and e.get("name") in _C5_MARKS]
        world.metrics = [e["data"] for e in events if e.get("kind") == "mark" and e.get("name") == "hermes.compression"]
    world.hooks = [json.loads(line) for line in hooks.read_text(encoding="utf-8").splitlines()] if hooks.exists() else []


# -- generators ------------------------------------------------------------------------------------------------

_c5_words = st.lists(st.sampled_from(("deploy", "cache", "router", "schema", "retry", "parser", "build")),
                     min_size=200, max_size=300).map(" ".join)


@st.composite
def _c5_transcripts(draw: st.DrawFn) -> list[dict[str, Any]]:
    filler = draw(_c5_words)
    rows = [{"role": "system", "content": "system prompt"}]
    for i in range(draw(st.integers(10, 12))):
        rows += [{"role": "user", "content": f"user {i} {_C5_SECRET} {filler}"},
                 {"role": "assistant", "content": f"reply {i} {_C5_SECRET} {filler}"}]
    return rows


def _c5_fixed() -> list[dict[str, Any]]:
    filler = " ".join(["context"] * 200)
    return [{"role": "system", "content": "system prompt"}] + [
        {"role": role, "content": f"{role} {i} {_C5_SECRET} {filler}"} for i in range(10) for role in ("user", "assistant")]


def _c5_short() -> list[dict[str, Any]]:
    return [{"role": "system", "content": "system prompt"}, {"role": "user", "content": f"hi {_C5_SECRET}"},
            {"role": "assistant", "content": f"hello {_C5_SECRET}"}]


def _c5_bucket(tokens: int) -> str:
    fill = 100 * tokens / 100_000
    return next((name for edge, name in ((50, "lt_50"), (75, "50_to_75"), (90, "75_to_90"), (100, "90_to_100"))
                 if fill < edge), "gte_100")


# -- 1. hermes route: one record, one mark, one hook per rewrite, one shared row per counted attempt -----------

# Expected per attempt: (commit_status, failure_class, method, mark outcome, shared row (outcome, class) or None).
_COMMIT = ("committed", None, "llm_summary", "committed", ("success", "none"))
_FALLBACK = ("committed", "summary_generation_failed", "deterministic_fallback", "committed",
             ("success", "summary_generation_failed"))
_BLOCKED_COOLDOWN = ("blocked", "blocked:cooldown", "none", "blocked", None)
_SPLIT_FAILED = ("aborted", "session_split_failed", "llm_summary", "committed", ("failed", "session_split_failed"))
_C5_CELLS: dict[str, list[tuple]] = {
    "summary": [_COMMIT],
    "fallback": [_FALLBACK],
    "abort": [("aborted", "summary_generation_aborted", "none", "failed", ("failed", "summary_generation_aborted"))],
    "empty": [("aborted", "empty_transcript", "none", "failed", ("failed", "empty_transcript"))],
    "cooldown": [_FALLBACK, _BLOCKED_COOLDOWN],
    "structural": [_FALLBACK, ("aborted", "insufficient_messages", "none", "skipped", ("skipped", "insufficient_messages")),
                   ("blocked", "blocked:structural_backoff", "none", "blocked", None)],
    "stale": [_COMMIT, ("aborted", "snapshot_stale", "none", "skipped", ("skipped", "snapshot_stale"))],
    "fence": [_COMMIT, ("aborted", "commit_fence_cancelled", "none", "aborted", ("failed", "commit_fence_cancelled"))],
    "pool": [_FALLBACK, _BLOCKED_COOLDOWN, ("aborted", "pool_saturated", "none", "failed", None)],
    "owner_lost": [("skipped", "session_ownership_lost", "none", "skipped", None)],
    "owner_unreadable": [("aborted", "session_ownership_unreadable", "none", "failed", None)],
    "split_failed": [_SPLIT_FAILED],
    "in_place_split_failed": [_SPLIT_FAILED],
    "here": [_COMMIT],
}


def _c5_run_cell(cell: str, w: _C5World, msgs: list, trigger: str | None, reason: str | None, approx: int,
                 focus: str | None) -> tuple[Any, _C5Compressor, list[tuple[list, list]]]:
    """Play the cell; returns the agent, its compressor and ``(input, returned)`` per attempt."""
    agent, comp = w.agent(abort_on_summary_failure=cell == "abort")
    auto = {"trigger": trigger, "overflow_reason": reason, "bypass_cooldown": trigger == "overflow"}
    runs: list[tuple[list, list]] = []

    def run(messages: list, **kw: Any) -> list:
        out, _prompt = agent._compress_context(messages, "sys", approx_tokens=approx, **kw)
        runs.append((messages, out))
        return out

    if cell in ("fallback", "cooldown", "structural", "pool", "abort"):
        comp.summary = None
    if cell == "empty":
        comp.engine = lambda _comp, _messages: []
    if cell == "owner_lost":
        assert w.store.coordination.try_acquire_compression_lock(session_id=_C5_SID, holder="older", ttl_seconds=60)
        w.store.lineage.publish_compression_child(
            _C5_SID, CompressionChild(session_id="c5-child", source="cli"),
            [NewMessage.from_live({"role": "user", "content": "continued elsewhere"})], compression_lock_holder="older")
        w.store.coordination.release_compression_lock(session_id=_C5_SID, holder="older")
    if cell == "owner_unreadable":
        with sqlite3.connect(w.db_path) as db:
            db.execute("UPDATE sessions SET started_at = 'not-a-time' WHERE id = ?", (_C5_SID,))
    if cell in ("split_failed", "here"):
        head, tail = msgs[:-4], msgs[-4:]
        run(head, force=True, verbatim_tail=[_C5FrozenRow(m) for m in tail] if cell == "split_failed" else tail)
        return agent, comp, runs
    if cell == "in_place_split_failed":
        comp.engine = _c5_in_place_engine
        head, tail = msgs[:-4], msgs[-4:]
        run(head, force=True, verbatim_tail=[_C5FrozenRow(m) for m in tail], commit_fence=CompressionCommitFence())
        return agent, comp, runs
    run(list(msgs), focus_topic=focus, **auto)
    if cell in ("cooldown", "pool"):
        calls = comp.summary_calls
        blocked_input = list(msgs)
        if cell == "pool":  # on the thread that then meets the saturated pool (the agent wrapper uses a worker)
            runs.append((blocked_input, cc.compress_context(agent, blocked_input, "sys", approx_tokens=approx,
                                                            trigger="post_tool")[0]))
        else:
            run(blocked_input, trigger="post_tool")
        assert runs[-1][1] is blocked_input and comp.summary_calls == calls
    if cell == "structural":
        run(_c5_short(), trigger="overflow", bypass_cooldown=True)
        blocked_input = list(msgs)
        assert run(blocked_input, trigger="overflow", bypass_cooldown=True) is blocked_input
        assert agent._compression_blocked_transient
    if cell == "stale":
        run(list(msgs), trigger="post_tool", snapshot_is_current=lambda: False)
    if cell == "fence":
        fence = CompressionCommitFence()
        assert fence.cancel_before_commit()
        run(list(msgs), trigger="post_tool", commit_fence=fence)
    if cell == "pool":
        held = 0
        try:
            while cc._try_admit_compression_job():
                held += 1
            out = cc.run_compress_context_with_progress_timeout(
                worker=lambda _fence: pytest.fail("a refused job must not run"), messages=list(msgs),
                system_prompt_fallback="sys", idle_timeout_seconds=5.0, total_ceiling_seconds=5.0,
                telemetry_agent=agent)[0]
        finally:
            for _ in range(held):
                cc._release_compression_admission()
        runs.append((msgs, out))
    return agent, comp, runs


def _c5_clean(blob: Any) -> None:
    raw = json.dumps(blob)
    assert _C5_SECRET not in raw and _C5_SUMMARY not in raw and _C5_FOCUS not in raw and "provider down" not in raw


def _c5_check_marks_and_hooks(w: _C5World, live_session_id: str, *, scope: str = "history") -> None:
    """Records, marks and hook calls agree one to one (records were already checked per attempt)."""
    assert [m["data"]["attempt_id"] for m in w.marks] == [r["attempt_id"] for r in w.records]
    rewrites = []
    for record, mark in zip(w.records, w.marks, strict=True):
        data, rewritten = mark["data"], record["commit_status"] == "committed" or record.get("history_rewritten") is True
        _c5_clean(mark)
        assert set(data) == _C5_V1_FIELDS and mark["data_schema"] == {"name": "hermes.compaction", "version": "1"}
        assert mark["name"] == ("compaction" if rewritten else "compaction.attempt")
        assert (data["outcome"] == "committed") is rewritten and data["scope"] == scope and data["official"] is True
        assert (data["session_id"], data["method"]) == (record["session_id"], record["method"])
        failure = record.get("failure_class") or "none"
        assert data["failure_class"] == (failure.split(":", 1)[0] if failure.startswith("exception:") else failure)
        assert data["kind"] == ("summarize" if scope == "history" else "provider_native")
        if scope == "history":
            assert data["tokens_reclaimed"] == (data["tokens_before"] - data["tokens_after"] if rewritten else None)
            assert data["cache_break"] is rewritten
        else:
            assert (data["tokens_before"], data["tokens_reclaimed"], data["cache_break"]) == (None, None, None)
        if data["split_status"] == "in_place_committed":
            assert (data["in_place"], data["session_rotated"]) == (True, False)
        elif data["split_status"] == "failed_not_indexed":
            assert (data["in_place"], data["session_rotated"]) == (None, None)
        if rewritten:
            rewrites.append(data)
    assert [(h["session_id"], h["old_session_id"], h["kind"], h["reason"], h["before_tokens"], h["after_tokens"],
             h["messages_removed"]) for h in w.hooks] == [
        (live_session_id, "", d["kind"], d["trigger"], d["tokens_before"], d["tokens_after"],
         None if d["messages_before"] is None else d["messages_before"] - d["messages_after"]) for d in rewrites]


# Each cell pins its first attempt's trigger (unlabelled, overflow with a classified reason, precise labels).
_C5_CELL_TRIGGERS = dict(zip(_C5_CELLS, [
    (None, None), ("overflow", "context_overflow"), ("pre_api", None), ("post_tool", None), ("idle", None),
    ("turn_start_threshold", None), ("overflow", "payload_too_large"), ("engine_preflight", None),
    ("gateway_hygiene", None), ("pre_api", None), ("post_tool", None), (None, None), (None, None), (None, None),
]))


@pytest.mark.parametrize(("cell", "trigger", "reason"), [(c, *t) for c, t in _C5_CELL_TRIGGERS.items()])
@settings(max_examples=1, deadline=None, phases=_C5_PHASES)
@example(msgs=_c5_fixed(), approx=80_000, focus=f"focus on {_C5_FOCUS}")
@given(
    msgs=_c5_transcripts(), approx=st.integers(55_000, 99_000),
    focus=st.none() | st.text("abcdef ", max_size=12).map(lambda s: f"{s} {_C5_FOCUS}"),
)
def test_every_hermes_attempt_publishes_one_content_free_record_per_sink(
    llm, cell, trigger, reason, msgs, approx, focus,
):
    msgs = copy.deepcopy(msgs)  # the explicit example's rows are shared by every cell
    expected = _C5_CELLS[cell]
    with _c5_world(llm) as w:
        agent, comp, runs = _c5_run_cell(cell, w, msgs, trigger, reason, approx, focus)
        live = agent.session_id

    assert len(w.records) == len(expected) == len(runs)
    assert len({r["attempt_id"] for r in w.records}) == len(w.records)
    first_trigger = "manual" if cell in ("split_failed", "in_place_split_failed", "here") else trigger or "auto"
    assert [m["data"]["outcome"] for m in w.marks] == [outcome for _s, _f, _m, outcome, _r in expected]
    for i, (record, (status, failure, method, _outcome, _row), (given_msgs, returned)) in enumerate(
            zip(w.records, expected, runs, strict=True)):
        _c5_clean(record)
        assert (record["commit_status"], record.get("failure_class"), record["method"]) == (status, failure, method), {
            k: record.get(k) for k in ("commit_status", "failure_class", "method", "split_status", "trigger_source")}
        assert record["session_id"] == _C5_SID and record["route"] == "hermes"
        rewritten = status == "committed" or record.get("history_rewritten") is True
        assert record.get("tokens_reclaimed") == (record["tokens_before"] - record["tokens_after"] if rewritten else None)
        if not rewritten:
            assert returned == given_msgs if cell != "owner_lost" else returned != given_msgs
            assert record.get("tokens_before") is None and record["fallback_used"] is False
        if i == 0 and failure != "pool_saturated":
            assert record["trigger_source"] == first_trigger
        if status == "blocked":
            assert record["current_estimated_tokens"] == approx
    if cell == "pool":
        assert w.records[-1]["trigger_source"] == "unknown"
        assert w.records[-1]["attempt_id"] != agent._compression_attempt_id
    if expected[0][0] == "committed" and cell not in ("here",):
        first = w.records[0]
        assert first["messages_before"] == len(runs[0][0]) and first["messages_after"] < first["messages_before"]
        assert first["token_count_method"] == "estimate_rough" and first["middle_window_tokens"] is not None
        assert first["items_dropped"] == (0 if first["method"] == "llm_summary" else first["items_dropped"])
        if first["method"] == "deterministic_fallback":
            assert first["items_dropped"] > 0
        assert w.marks[0]["data"]["has_focus_topic"] is bool(focus)
        assert w.marks[0]["data"]["trigger"] == (trigger or "unknown")
        assert w.marks[0]["data"]["trigger_class"] == {"overflow": "overflow"}.get(trigger, "auto")
        assert w.marks[0]["data"]["overflow_reason"] == reason
        assert w.marks[0]["data"]["compression_count"] == 1
    if cell == "here":
        head, out = runs[0]
        assert w.records[0]["messages_before"] == len(head) + 4 and w.records[0]["messages_after"] == len(out)
        assert w.records[0]["tokens_after"] == estimate_messages_tokens_rough(out)
    if cell in ("split_failed", "in_place_split_failed"):
        data = w.marks[0]["data"]
        assert (data["outcome"], data["failure_class"], data["split_status"]) == (
            "committed", "session_split_failed", "failed_not_indexed")
        head, out = runs[0]
        assert len(out) < len(head) + 4 and data["messages_after"] == len(out)
        if cell == "in_place_split_failed":
            assert out is head
    if cell == "owner_lost":
        assert live == "c5-child"
    if cell.startswith("owner"):
        assert comp.summary_calls == 0
    if cell != "pool":
        assert w.records[-1]["attempt_id"] == agent._compression_attempt_id
    _c5_check_marks_and_hooks(w, live)
    shared = [(row["outcome"], row["failure_class"]) for row in w.metrics]
    assert shared == [row for *_x, row in expected if row is not None]
    expected_trigger = {"overflow": "overflow", "manual": "manual"}.get(first_trigger, "auto")
    for row in w.metrics:
        assert row["trigger"] in (expected_trigger, "auto", "overflow")
        assert row["context_fill_bucket"] == _c5_bucket(approx)
    if w.metrics:
        assert w.metrics[0]["trigger"] == expected_trigger


# -- 2. a persistence-detached fork publishes nothing ----------------------------------------------------------


def _c5_prune_messages() -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}]
    for i in range(8):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}",
                     "content": (chr(65 + i) + _C5_SECRET) * 600 if i < 3 else "ok"})
    msgs.append({"role": "user", "content": "ask"})
    return msgs


def _c5_prune(agent: Any, comp: _C5Compressor) -> tuple[list, list]:
    """The post-tool caller with the attempt budget spent, so it takes the proactive tool-result prune."""
    from agent.compaction.turn.preflight_flow import TurnCompactionGuard, compress_after_tool_results

    comp.last_prompt_tokens = 120_000
    msgs = _c5_prune_messages()
    verdict = compress_after_tool_results(
        agent, messages=msgs, system_message="sys", user_message="ask", active_system_prompt="sys",
        conversation_history=None, compression_attempts=3, max_compression_attempts=3, effective_task_id="task",
        final_response=None, turn_exit_reason=None, current_turn_user_idx=len(msgs) - 1,
        turn_compaction_guard=TurnCompactionGuard(),
    )
    return msgs, verdict.messages


_C5_PRUNE_KW = {"proactive_prune_tokens": 48_000, "proactive_prune_min_result_chars": 8_000,
                "proactive_prune_min_reclaim_tokens": 4096, "protect_first_n": 2, "protect_last_n": 4}


@pytest.mark.parametrize("detached", [False, True], ids=["live", "detached-fork"])
@settings(max_examples=1, deadline=None, phases=_C5_PHASES)
@given(msgs=_c5_transcripts())
def test_prune_publishes_one_record_and_a_detached_fork_publishes_nothing(llm, detached, msgs):
    with _c5_world(llm) as w:
        agent, comp = w.agent(**_C5_PRUNE_KW)
        agent._persist_disabled = detached
        before, pruned = _c5_prune(agent, comp)
        compressed = agent._compress_context(list(msgs), "sys", approx_tokens=80_000, trigger="pre_api")[0] \
            if detached else None

    assert pruned is not before
    if detached:
        assert len(compressed) < len(msgs)
        assert (w.marks, w.hooks) == ([], [])
        return
    [mark] = w.marks
    data = mark["data"]
    _c5_clean(mark)
    assert (mark["name"], data["session_id"], data["kind"], data["method"], data["trigger"]) == (
        "compaction", _C5_SID, "prune_tool_results", "deterministic_prune", "proactive_prune")
    assert data["tool_results_pruned"] > 0 and data["tokens_reclaimed"] == data["tokens_before"] - data["tokens_after"] > 0
    assert data["messages_before"] == data["messages_after"] == len(before) and data["official"] is False
    assert [(h["kind"], h["reason"], h["messages_removed"]) for h in w.hooks] == [
        ("prune_tool_results", "proactive_prune", 0)]


# -- 3. codex app-server route ---------------------------------------------------------------------------------

_C5_CODEX = {
    "native-skip": ("native", False, TurnResult(thread_id="t1"), ("skipped", "codex_auto_native", "none")),
    "committed": ("hermes", True, TurnResult(thread_id="t1", turn_id="c1"), ("committed", None, "provider")),
    "failed": ("hermes", True, TurnResult(thread_id="t1", error=f"boom {_C5_SECRET}"),
               ("failed", "codex_compaction_failed", "none")),
    "detached": ("hermes", True, TurnResult(thread_id="t1"), ("aborted", "codex_session_changed", "none")),
    "raises": ("hermes", True, RuntimeError(f"boom {_C5_SECRET}"), ("aborted", "exception:RuntimeError", "none")),
    "checkpoint": ("hermes", True, TurnResult(thread_id="t1"),
                   ("aborted", "exception:CompressionCheckpointUnavailable", "none")),
}


@pytest.mark.parametrize("exit_", list(_C5_CODEX))
@settings(max_examples=1, deadline=None, phases=_C5_PHASES)
@given(approx=st.integers(1_000, 200_000))
def test_codex_route_logs_and_marks_one_provider_record_per_exit(llm, exit_, approx):
    mode, force, result, (status, failure, method) = _C5_CODEX[exit_]
    raised: BaseException | None = None
    with _c5_world(llm) as w:
        agent, _comp = w.agent()
        agent.api_mode, agent.codex_app_server_auto_compaction = "codex_app_server", mode
        agent._codex_session = _C5CodexTransport(result)
        agent.compression_checkpoint_required = exit_ == "checkpoint"
        if exit_ == "detached":
            agent.status_callback = lambda *_: agent._close_codex_session()
        msgs = [{"role": "user", "content": _C5_SECRET}]
        try:
            assert agent._compress_context(msgs, "system", approx_tokens=approx, force=force)[0] is msgs
        except (RuntimeError, CompressionCheckpointUnavailable) as exc:
            raised = exc
        attempt_id = agent._compression_attempt_id

    if exit_ in ("raises", "checkpoint"):
        assert raised is result if exit_ == "raises" else isinstance(raised, CompressionCheckpointUnavailable)
    else:
        assert raised is None
    [record] = w.records
    _c5_clean(record)
    assert "boom" not in json.dumps(record)
    assert (record["commit_status"], record.get("failure_class"), record["method"]) == (status, failure, method)
    assert (record["route"], record["attempt_id"], record["trigger_source"]) == (
        "codex_app_server", attempt_id, "manual" if force else "auto")
    assert record["current_estimated_tokens"] == approx
    [mark] = w.marks
    assert "boom" not in json.dumps(mark)
    data = mark["data"]
    assert (data["kind"], data["scope"], data["official"], data["cache_break"]) == ("provider_native", "provider", True, None)
    assert mark["name"] == ("compaction" if status == "committed" else "compaction.attempt")
    assert data["outcome"] == {"aborted": "failed"}.get(status, status)
    _c5_check_marks_and_hooks(w, _C5_SID, scope="provider")
    assert w.metrics == []


def test_codex_native_compaction_observed_by_hermes_is_an_unofficial_provider_compaction(llm):
    from agent.codex_runtime import _record_codex_app_server_compaction

    with _c5_world(llm) as w:
        agent, comp = w.agent()
        agent.api_mode, agent.codex_app_server_auto_compaction = "codex_app_server", "native"
        assert _record_codex_app_server_compaction(agent, TurnResult(thread_id="t1", turn_id="n1", compacted=True))

    assert w.records == []
    [mark] = w.marks
    data = mark["data"]
    assert (mark["name"], data["kind"], data["official"], data["trigger"], data["trigger_class"]) == (
        "compaction", "provider_native", False, "provider", "provider")
    assert data["compression_count"] == 1 == comp.compression_count
    assert [(h["kind"], h["reason"]) for h in w.hooks] == [("provider_native", "provider")]


# -- 5. publishing never raises into its caller ----------------------------------------------------------------


def test_publishing_never_raises_and_builds_nothing_without_a_consumer(llm):
    """Rows the estimator cannot price make the record unbuildable: with no Relay target and no hook nothing is
    built (no failure logged); with a consumer the failure is logged WARNING with its traceback once, then DEBUG."""
    from run_agent import AIAgent

    unpriceable: Any = None  # neither countable nor priceable: building the prune record raises
    agent = AIAgent(base_url=llm.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
                    session_id=_C5_SID)
    warned = display._warned
    display._warned = False  # cold-state reset: the process-wide "first publish failure" latch
    try:
        # No consumer: shared metrics off, the observer plugin not enabled, no Relay host.
        write_hermes_home(Path(os.environ["HERMES_HOME"]), llm.base_url)
        plugins.discover_plugins(force=True)
        with _c5_capture("agent.compaction.ui.display", logging.DEBUG) as log:
            display.publish_prune(agent, unpriceable, unpriceable, 1)
            assert [r for r in log.records if r.getMessage() == "compaction event publish failed"] == []
            with _c5_world(llm):  # a live Relay target consumes the record
                for _ in range(2):
                    display.publish_prune(agent, unpriceable, unpriceable, 1)
        failures = [r for r in log.records if r.getMessage() == "compaction event publish failed"]
        assert [r.levelno for r in failures] == [logging.WARNING, logging.DEBUG]
        assert failures[0].exc_info is not None
    finally:
        display._warned = warned
        agent.close()


# -- 6. shared-metric trigger buckets --------------------------------------------------------------------------


@settings(max_examples=20, deadline=None)
@given(trigger=st.sampled_from((*_C5_AUTO, "cache_expiry")), tokens=st.integers(0, 300_000))
def test_precise_automatic_triggers_keep_the_coarse_shared_metric_bucket(trigger, tokens):
    fields = compression_fields(trigger=trigger, outcome="success", tokens_before=tokens, context_length=100_000)
    assert (fields["trigger"], fields["outcome"], fields["context_fill_bucket"]) == ("auto", "success", _c5_bucket(tokens))
