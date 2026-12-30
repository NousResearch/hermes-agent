"""Live compressor config, the manual-compress history fence and compaction shared metrics, zero-mock.

Replaces ``tests/tui_gateway/test_compression_config_hot_reload.py``,
``tests/tui_gateway/test_manual_compress_history_fence.py``,
``tests/hermes_cli/test_shared_metrics_compression_outcome.py`` and
``tests/hermes_cli/test_shared_metrics_prepared_compaction.py``.

What runs for real (no ``unittest.mock``, no patched production function, no source reading):

* the TUI live reload (``server._sync_agent_compression_with_config``) reading a real ``config.yaml`` bound
  through ``set_hermes_home_override``, onto a real ``ContextCompressor``; ``config_context_length_for_runtime``
  and the model-metadata resolver (a ``custom_providers`` per-model ``context_length``) run unpatched;
* the proactive prune's archive step writing to the real ``$HERMES_HOME/cache/pruned`` (made unwritable by a
  file standing where the directory belongs), its no-op warning read from the real ``agent.context_compressor``
  logger through a ``logging.Handler``;
* the TUI manual-compress choke point (``server._compress_session_history`` -> ``compress_now``) on a real
  ``AIAgent`` whose real ``ContextCompressor`` summarises against the loopback ``FakeLLMServer``, on a real
  SQLite store per example, its compression lease and ``snapshot_stale`` telemetry line read back for real;
* shared metrics switched on in the profile's ``config.yaml``: ``begin/finish_compression_attempt`` and every
  prepared-compaction producer record through the real relay runtime into the profile's real
  ``SharedMetricsStore`` (drained with ``shutdown_runtimes``), read back with ``counter_snapshot``, exported
  packages validated against ``hermes.shared_metrics.v4.schema.json``;
* the prepared-compaction pass (``PreparedCompaction``, its ``compaction-prepare`` thread, splice, discard,
  wait timeout) on a real ``ContextCompressor`` subclass, and its auth-failure pass against the loopback.

Stand-ins, each at a boundary the property does not judge:

* ``BoundarySummarizer._generate_summary`` is the summary model call (the LLM boundary); its ``gate`` holds a
  background pass the way a slow provider stream does and ends it the way the aux client ends a cancelled stream.
* ``PrepHost`` carries the turn-loop agent attributes ``maybe_prepare`` reads (no model client is needed for a pass
  whose summary call is the boundary above).
* ``FakeLLMServer`` answers the auxiliary summary call (scripted ``Text``; ``Error(401)`` for a denied key).
* The interleavings use real host hooks: the agent's ``status_callback`` (the "compacting" status precedes lease
  admission) lands the guarded concurrent edit, and the host hard-cancel check installed with
  ``aux_interrupt_protection(cancel_check=...)`` (polled by a compaction waiting on a pass) lands a session
  boundary between the pass publishing and the waiter reading it.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import os
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, example, given, settings
from hypothesis import strategies as st

from agent.compaction.context_compressor import ContextCompressor, _estimate_msg_budget_tokens
from agent.compaction.host_defaults import CompactionHostDefaults
from agent.compaction.modes import prepared as pc
from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_cli.observability import shared_metrics_contract as contract
from hermes_cli.observability import shared_metrics_events as events
from hermes_cli.observability.relay_shared_metrics import shutdown_runtimes
from hermes_cli.observability.shared_metrics import SharedMetricsStore
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.fakes.fake_llm_provider import Error, FakeLLMServer, Text, write_hermes_home
from tests.waiting import wait_until
from tui_gateway import server

_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_FEW = settings(max_examples=3, deadline=None, phases=_PHASES, suppress_health_check=[HealthCheck.too_slow])
_SCHEMA = Path(__file__).resolve().parents[4] / "hermes_cli" / "observability" / "schemas" / \
    "hermes.shared_metrics.v4.schema.json"
_RESOURCE = {"architecture": "x86_64", "hermes_version": "test", "install_method": "git", "os_family": "linux"}


@pytest.fixture(scope="module")
def llm() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


def _metrics_on(home: Path) -> None:
    """Opt the profile into shared-metrics collection, as ``telemetry.shared_metrics.enabled: true`` does."""
    cfg = home / "config.yaml"
    cfg.write_text(cfg.read_text(encoding="utf-8").replace("    enabled: false", "    enabled: true"), "utf-8")


@contextlib.contextmanager
def _home(llm_url: str = "http://127.0.0.1:9/v1", *, metrics: bool = False) -> Iterator[Path]:
    """A fresh profile home routed to the loopback (``write_hermes_home``), optionally with shared metrics on,
    bound as this context's Hermes home; its relay runtime is drained on exit."""
    with tempfile.TemporaryDirectory(prefix="r5c-home-") as tmp:
        home = write_hermes_home(Path(tmp), llm_url)
        if metrics:
            _metrics_on(home)
        token = set_hermes_home_override(str(home))
        try:
            yield home
        finally:
            if metrics:
                shutdown_runtimes()
            reset_hermes_home_override(token)


def _counts(home: Path, metric: str) -> Counter:
    """Drain every relay runtime, then read *home*'s store: ``{dimension tuple: count}`` for *metric*."""
    shutdown_runtimes()
    token = set_hermes_home_override(str(home))
    try:
        rows = SharedMetricsStore().counter_snapshot()
    finally:
        reset_hermes_home_override(token)
    out: Counter = Counter()
    for row in rows:
        if row["metric_name"] == metric:
            out[tuple(sorted(row["dimensions"].items()))] += row["value"]
    return out


class _Tap(logging.Handler):
    def __init__(self, level: int) -> None:
        super().__init__(level=level)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@contextlib.contextmanager
def _tap(name: str, level: int = logging.INFO) -> Iterator[_Tap]:
    logger = logging.getLogger(name)
    tap, before = _Tap(level), logger.level
    logger.addHandler(tap)
    logger.setLevel(level)
    try:
        yield tap
    finally:
        logger.removeHandler(tap)
        logger.setLevel(before)


# ── live compression config: unset semantics ───────────────────────────────────────────────────────

_MODEL = "unset-test-model"


class LiveAgent:
    """The ``AIAgent`` attributes the live reload reads and writes, around a real ``ContextCompressor``."""

    def __init__(self, compressor: ContextCompressor) -> None:
        self.api_mode, self.base_url, self.model, self.provider = None, "", _MODEL, ""
        self.context_compressor = compressor
        self.compression_enabled = True
        self.compression_checkpoint_required = False
        self.compression_idle_compact_after_seconds = 0
        self.codex_responses_native_compaction = False
        self._native_compaction_rejected = False
        self.runtime_capabilities, self.capabilities = None, {}
        self.codex_responses_compact_threshold = 200_000


def _sync(session: dict, model: dict, compression: dict) -> None:
    """Write *model* / *compression* as the profile's real ``config.yaml`` and run the next turn's sync."""
    cfg = {"model": model, "compression": compression}
    with tempfile.TemporaryDirectory(prefix="r5c-cfg-") as tmp:
        Path(tmp, "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")  # JSON is YAML
        token = set_hermes_home_override(tmp)
        try:
            loaded = server._load_cfg()
            assert loaded.get("model") == model and loaded.get("compression") == compression, loaded
            server._sync_agent_compression_with_config("r5c-sid", session)
        finally:
            reset_hermes_home_override(token)


_DEFAULT_CAP = DEFAULT_CONFIG["compression"]["threshold_tokens"]
_DEFAULT_PCT = DEFAULT_CONFIG["compression"]["threshold"]


def _capped(trigger: int) -> int:
    return min(trigger, _DEFAULT_CAP) if _DEFAULT_CAP else trigger


@settings(max_examples=8, deadline=None)
@given(window=st.sampled_from([1_000_000, 1_048_576, 2_000_000]), pct=st.floats(min_value=0.55, max_value=0.95),
       cap=st.one_of(st.none(), st.integers(min_value=60_000, max_value=900_000)))
@example(window=1_000_000, pct=0.85, cap=_DEFAULT_CAP)
def test_absent_threshold_tokens_keeps_the_default_cap_on_a_large_pinned_window(window, pct, cap):
    """A config.yaml without ``compression.threshold_tokens`` (and without ``threshold``) leaves a live session on
    a large pinned window with DEFAULT_CONFIG's cap and the default ratio, as a fresh build installs, whatever the
    session was built with. The pin is the configured default route's, so the real scoping keeps it."""
    compressor = ContextCompressor(model=_MODEL, threshold_percent=pct, config_context_length=window,
                                   threshold_tokens_cap=cap, quiet_mode=True)
    session = {"agent": LiveAgent(compressor), "session_key": "r5c-cap"}
    _sync(session, {"default": _MODEL, "context_length": window}, {})
    assert compressor.context_length == window
    assert compressor.threshold_tokens_cap == _DEFAULT_CAP
    assert compressor.threshold_tokens == _capped(int(window * _DEFAULT_PCT))


@settings(max_examples=8, deadline=None)
@given(pinned=st.integers(min_value=520_000, max_value=900_000),
       catalog=st.integers(min_value=520_000, max_value=2_000_000))
def test_removing_context_length_reinfers_the_window_from_model_metadata(pinned, catalog):
    """Removing ``model.context_length`` drops the pin and re-infers the window from the model metadata (here the
    route's per-model ``context_length``), and the trigger follows the re-inferred window."""
    url = "http://127.0.0.1:9/v1"
    compressor = ContextCompressor(
        model=_MODEL, config_context_length=pinned, quiet_mode=True, base_url=url, provider="custom",
        custom_providers=[{"name": "r5c", "base_url": url, "models": {_MODEL: {"context_length": catalog}}}])
    session = {"agent": LiveAgent(compressor), "session_key": "r5c-ctx"}
    assert compressor.context_length == pinned
    _sync(session, {}, {})
    assert compressor._config_context_length is None
    assert compressor.context_length == catalog
    assert compressor.threshold_tokens == _capped(int(catalog * _DEFAULT_PCT))


_CODEX = ("openai-codex", "codex_responses", "https://chatgpt.com/backend-api/codex")
_OPENAI = ("openai", "chat_completions", "https://api.openai.com/v1")


def _route(agent: LiveAgent, route: tuple[str, str, str], model: str = _MODEL) -> None:
    agent.provider, agent.api_mode, agent.base_url = route
    agent.model = model


@settings(max_examples=8, deadline=None)
@given(native=st.sampled_from(["absent", True, False, "auto"]), before=st.sampled_from([True, False]))
@example(native="absent", before=False)  # removal restores the route default
@example(native=False, before=True)
def test_codex_native_compaction_follows_config_and_removal_restores_the_route_default(native, before):
    """``compression.codex_responses_native`` is adopted live; removing it (or ``auto``) restores the route default:
    on for the official Codex backend, off for plain OpenAI."""
    from agent.compaction.modes.native import native_compaction_context_management

    compressor = ContextCompressor(model=_MODEL, config_context_length=600_000, quiet_mode=True)
    session = {"agent": LiveAgent(compressor), "session_key": "r5c-native"}
    agent = session["agent"]
    _route(agent, _CODEX)
    _sync(session, {}, {"codex_responses_native": before})
    compression = {} if native == "absent" else {"codex_responses_native": native}
    _sync(session, {}, compression)
    on_codex = native_compaction_context_management(agent, is_codex_backend=True)
    assert bool(on_codex) is (native is not False)
    if native in ("absent", "auto"):
        _route(agent, _OPENAI, "gpt-5.6")
        assert native_compaction_context_management(agent, is_codex_backend=False) is None


@settings(max_examples=6, deadline=None)
@given(stale=st.integers(min_value=50_000, max_value=250_000), explicit_null=st.booleans())
def test_removing_the_codex_native_threshold_follows_the_local_trigger(stale, explicit_null):
    """Removing ``codex_responses_compact_threshold`` (absent or ``null``) resets the agent to the derived value
    without logging about the key, and the native payload's threshold lies strictly between Hermes' own trigger
    and the window (Hermes asks for the checkpoint first)."""
    from agent.compaction.modes.native import native_compaction_context_management

    compressor = ContextCompressor(model=_MODEL, config_context_length=600_000, quiet_mode=True)
    session = {"agent": LiveAgent(compressor), "session_key": "r5c-threshold"}
    agent = session["agent"]
    _route(agent, _CODEX)
    _sync(session, {}, {"codex_responses_native": True, "codex_responses_compact_threshold": stale})
    assert agent.codex_responses_compact_threshold == stale
    removed = {"codex_responses_compact_threshold": None} if explicit_null else {}
    with _tap("agent", logging.DEBUG) as tap:
        _sync(session, {}, {"codex_responses_native": True, **removed})
    assert agent.codex_responses_compact_threshold is None
    assert not any("codex_responses_compact_threshold" in r.getMessage() for r in tap.records)
    payload = native_compaction_context_management(agent, is_codex_backend=True)
    assert compressor.threshold_tokens < payload[0]["compact_threshold"] < compressor.context_length


# ── proactive prune: a post-archive no-op names its reason ─────────────────────────────────────────


def _round(i: int, content: str) -> list[dict[str, Any]]:
    cid = f"call_{i}"
    call = {"name": "read_file", "arguments": json.dumps({"path": f"f{i}.py"})}
    return [{"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": call}]},
            {"role": "tool", "tool_call_id": cid, "content": content}]


@settings(max_examples=6, deadline=None)
@given(rounds=st.integers(min_value=7, max_value=10), size=st.integers(min_value=10_000, max_value=20_000),
       write_fails=st.booleans(), current=st.integers(min_value=500_001, max_value=950_000))
@example(rounds=8, size=12_000, write_fails=True, current=600_000)
@example(rounds=8, size=12_000, write_fails=False, current=600_000)
def test_a_post_archive_prune_no_op_names_the_actual_reason(rounds, size, write_fails, current):
    """The bare stub exactly meets the reclaim gate. If its archive write fails the result stays whole and the
    over-threshold warning says ``prune:archive_write_failed``; if it succeeds, the archive pointer pushes the
    reclaim below the gate and the warning says ``prune:reclaim_below_minimum`` (and the archive is discarded).
    Either way the input object comes back unchanged, and exactly one warning is logged."""
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "read"}]
    for i in range(rounds):
        messages += _round(i, "original output\n" + "x" * size if i == 0 else "ok")
    messages.append({"role": "user", "content": "continue"})
    snapshot = json.dumps(messages)
    with tempfile.TemporaryDirectory(prefix="r5c-prune-") as home:
        pruned_dir = Path(home, "cache", "pruned")
        if write_fails:
            pruned_dir.parent.mkdir(parents=True)
            pruned_dir.write_text("a file where the archive directory belongs", encoding="utf-8")
        token = set_hermes_home_override(home)
        try:
            compressor = ContextCompressor(
                model="test", quiet_mode=True, protect_first_n=2, protect_last_n=4, config_context_length=1_000_000,
                proactive_prune_tokens=1_000, proactive_prune_min_result_chars=1_000,
                proactive_prune_min_reclaim_tokens=1_000)
            candidate, count = compressor._prune_old_tool_results(
                messages, protect_tail_count=compressor.protect_last_n, protect_tail_tokens=None,
                min_prune_chars=compressor.proactive_prune_min_result_chars)
            assert count == 1
            before = sum(map(_estimate_msg_budget_tokens, messages))
            compressor.proactive_prune_min_reclaim_tokens = before - sum(map(_estimate_msg_budget_tokens, candidate))
            with _tap("agent.context_compressor", logging.WARNING) as tap:
                result, count = compressor.prune_tool_results_only(messages, current_tokens=current)
            leftovers = [] if write_fails else list(pruned_dir.glob("*")) if pruned_dir.is_dir() else []
        finally:
            reset_hermes_home_override(token)
    assert result is messages and count == 0 and json.dumps(messages) == snapshot
    reason = "prune:archive_write_failed" if write_fails else "prune:reclaim_below_minimum"
    [warning] = [r.getMessage() for r in tap.records if "reclamation did not run" in r.getMessage()]
    assert f"did not run: {reason} (message-token estimate {before:,}," in warning
    assert f"~{current:,} of" in warning
    assert leftovers == []


# ── shared metrics: hermes.compression.count outcome mapping ───────────────────────────────────────

# Independent oracle: the committed-fallback classes that keep their name, the attempts that never failed.
_FALLBACK_KEPT = ("summary_generation_failed", "feasibility_skip", "stall_deterministic_fallback",
                  "summary_overload_degraded", "aux_model_fallback")
_SKIPPED = ("lock_contended", "no_compressible_window", "snapshot_stale", "attempt_superseded",
            "explicit_interrupt", "insufficient_messages", "empty_post_handoff_window")
_FAILED_KEPT = ("summary_auth_failure", "summary_network_failure", "session_split_failed", "would_grow", "exception",
                "rollback")
_UNKNOWN = st.from_regex(r"plugin_[a-z]{3,8}", fullmatch=True)


def _expected(status: str, failure_class: str | None) -> tuple[str, str]:
    committed = status == "committed"
    if failure_class is None:
        return ("success", "none") if committed else ("failed", "other")
    if failure_class == "summary_model_benched":  # a benched summary model is a pre-LLM skip when it commits
        return ("success", "feasibility_skip") if committed else ("failed", "other")
    if failure_class in _SKIPPED:
        return ("success", failure_class) if committed else ("skipped", failure_class)
    if failure_class in _FALLBACK_KEPT + _FAILED_KEPT:
        return ("success" if committed else "failed", failure_class)
    if ":" in failure_class:
        return _expected(status, failure_class.split(":", 1)[0])
    return ("success" if committed else "failed", "other")


_CLASSES = st.one_of(st.none(), st.sampled_from(("summary_model_benched", *_FALLBACK_KEPT, *_SKIPPED,
                                                 *_FAILED_KEPT)),
                     _UNKNOWN, st.sampled_from(("exception:KeyError", "rollback:PluginError")))
_ATTEMPTS = st.lists(st.tuples(st.sampled_from(["committed", "aborted"]), _CLASSES,
                               st.sampled_from(["auto", "manual"])), min_size=1, max_size=12)


@_FEW
@given(attempts=_ATTEMPTS)
@example(attempts=[("committed", c, "auto") for c in (None, "summary_model_benched", "plugin_specific_fallback",
                                                     *_FALLBACK_KEPT)]
         + [("aborted", c, "auto") for c in ("lock_contended", "summary_auth_failure", "summary_model_benched")])
def test_every_finished_attempt_counts_once_with_its_outcome_and_class(attempts):
    """Each begun-then-finished attempt lands as one ``hermes.compression.count`` row in the profile's real store:
    a commit is ``success`` and keeps its fallback class (a benched summary model reads ``feasibility_skip``, a
    class outside the closed set ``other``); an abort is ``skipped`` for the classes that never failed and
    ``failed`` otherwise. Every row validates against the contract, and a finish without a begin counts nothing."""
    with _home(metrics=True) as home:
        events.finish_compression_attempt("committed", None, 100_000)  # nothing pending: not counted
        for status, failure_class, trigger in attempts:
            events.begin_compression_attempt(trigger, 80_000)
            events.finish_compression_attempt(status, failure_class, 100_000)
        counts = _counts(home, contract.COMPRESSION_METRIC)
    expected: Counter = Counter()
    for status, failure_class, trigger in attempts:
        outcome, cls = _expected(status, failure_class)
        expected[tuple(sorted({"trigger": trigger, "outcome": outcome, "failure_class": cls,
                               "context_fill_bucket": "75_to_90"}.items()))] += 1
    assert counts == expected
    for dims in counts:
        assert contract.counter_dimensions_are_valid(contract.COMPRESSION_METRIC, dict(dims)), dims


def _validated_metrics(store: SharedMetricsStore, jsonschema: Any) -> list[dict[str, Any]]:
    validator = jsonschema.Draft202012Validator(json.loads(_SCHEMA.read_text(encoding="utf-8")))
    metrics = []
    for path in store.create_and_export_package():
        package = json.loads(Path(path).read_text(encoding="utf-8"))
        validator.validate(package)
        metrics += package["metrics"]
    return metrics


@settings(max_examples=3, deadline=None)
@given(failure_class=st.sampled_from(_FALLBACK_KEPT + ("summary_model_benched",)))
def test_a_committed_fallback_row_packages_against_the_v4_schema(failure_class):
    jsonschema = pytest.importorskip("jsonschema")
    from hermes_cli.observability.shared_metrics_fields import compression_fields

    with tempfile.TemporaryDirectory(prefix="r5c-pkg-") as tmp:
        store = SharedMetricsStore(Path(tmp) / "metrics.sqlite3", Path(tmp) / "outbox")
        fields = compression_fields(trigger="auto", outcome="success", tokens_before=80_000, context_length=100_000,
                                    failure_class=failure_class)
        store.record_counter(contract.COMPRESSION_METRIC, fields, _RESOURCE)
        [row] = [m for m in _validated_metrics(store, jsonschema) if m["name"] == contract.COMPRESSION_METRIC]
    assert row["dimensions"]["failure_class"] == _expected("committed", failure_class)[1]


# ── shared metrics: prepared compaction ────────────────────────────────────────────────────────────

_TRUTHY = ("1", "true", "yes", "on")


def _prepare_state(value: Any) -> str:
    if value is None:
        return "on"  # absent reads on, as the agent's default
    if isinstance(value, str):
        return "on" if value.strip().lower() in _TRUTHY else "off"
    return "on" if value else "off"


_PREPARE_VALUES = st.one_of(
    st.none(), st.booleans(), st.integers(min_value=0, max_value=2),
    st.sampled_from(["yes", "on", "true", "1", " On ", "false", "no", "off", "0", "", "maybe"]))


@settings(max_examples=15, deadline=None)
@given(value=_PREPARE_VALUES, absent=st.booleans())
def test_the_install_snapshot_reports_prepare_ahead_as_the_agent_reads_it(value, absent):
    from hermes_cli.observability.shared_metrics_snapshot import collect_install_snapshot

    with tempfile.TemporaryDirectory(prefix="r5c-snap-") as tmp:
        token = set_hermes_home_override(tmp)
        try:
            cfg = {} if absent else {"compression": {"prepare_ahead": value}}
            state = collect_install_snapshot(cfg)["compression_prepare_ahead"]
        finally:
            reset_hermes_home_override(token)
    assert state == ("on" if absent else _prepare_state(value))


def test_older_snapshots_without_the_field_still_package():
    jsonschema = pytest.importorskip("jsonschema")
    from hermes_cli.observability.shared_metrics_snapshot import collect_install_snapshot

    with tempfile.TemporaryDirectory(prefix="r5c-old-") as tmp:
        token = set_hermes_home_override(tmp)
        try:
            current = collect_install_snapshot({})
        finally:
            reset_hermes_home_override(token)
        store = SharedMetricsStore(Path(tmp) / "metrics.sqlite3", Path(tmp) / "outbox")
        # A pre-upgrade row also predates the later group chat counts, hosting and experiment fields.
        before_upgrade = {k: v for k, v in current.items() if k not in {"compression_prepare_ahead", "hosting"}
                          and not k.startswith(("group_chat_", "experiment_"))}
        store.record_counter(contract.INSTALL_SNAPSHOT_METRIC, before_upgrade, _RESOURCE)
        store.record_counter(contract.INSTALL_SNAPSHOT_METRIC, current, _RESOURCE)
        snapshots = [m["dimensions"] for m in _validated_metrics(store, jsonschema)
                     if m["name"] == contract.INSTALL_SNAPSHOT_METRIC]
    assert sorted(d.get("compression_prepare_ahead", "absent") for d in snapshots) == ["absent", "on"]


class BoundarySummarizer(ContextCompressor):
    """A real compressor whose summary model call is the boundary (see the module docstring)."""

    gate: threading.Event | None = None

    def _generate_summary(self, turns_to_summarize, focus_topic=None, memory_context="", bypass_cooldown=False):
        if threading.current_thread().name == "compaction-prepare" and self.gate is not None:
            from agent.auxiliary_client import AuxiliaryExplicitCancellation, _aux_interrupt_cancel_requested

            wait_until(lambda: self.gate.is_set() or _aux_interrupt_cancel_requested(), what="pass released")
            if not self.gate.is_set():
                raise AuxiliaryExplicitCancellation()  # how the aux client ends a cancelled summary stream
        body = f"Summary of {len(turns_to_summarize)} turns."
        self._previous_summary = body
        return self._with_summary_prefix(body)


class PrepHost(CompactionHostDefaults):
    """The turn-loop agent attributes ``maybe_prepare`` and the attempt telemetry read."""

    def __init__(self, compressor: ContextCompressor, session_id: str = "S1") -> None:
        self.context_compressor, self.session_id = compressor, session_id
        self.compression_enabled, self.api_mode, self.platform = True, "chat_completions", None
        self._delegate_depth, self._persist_disabled, self._native_compaction_rejected = 0, False, False


def _prep_compressor(cls: type = BoundarySummarizer, **route: Any) -> ContextCompressor:
    cc = cls(model=route.pop("model", "test/model"), protect_first_n=3, protect_last_n=5, quiet_mode=True,
             config_context_length=40_960, **route)
    cc.threshold_tokens, cc.tail_token_budget = 20_000, 2_500
    cc._session_id = "S1"
    cc.prepared_compaction = pc.PreparedCompaction()  # what agent_init installs for compression.prepare_ahead
    return cc


def _messages(n: int, tag: str = "m") -> list[dict[str, Any]]:
    return [{"role": "system", "content": "sys"}] + [
        {"role": ("user", "assistant")[i % 2], "content": f"{tag}{i} " + "z" * 1_200} for i in range(n)]


def _run_pass(cc: ContextCompressor, msgs: list, origin: str) -> None:
    cc.last_prompt_tokens = 19_500
    thread = pc.maybe_prepare(PrepHost(cc), msgs, origin=origin)
    assert thread is not None and thread.name == "compaction-prepare"
    thread.join(5.0)
    assert not thread.is_alive()


def _row(event: str, origin: str = "none", reason: str = "none", failure_class: str = "none",
         wait_bucket: str = "none") -> tuple:
    return tuple(sorted({"event": event, "origin": origin, "reason": reason, "failure_class": failure_class,
                         "wait_bucket": wait_bucket}.items()))


def _pass_rows(origin: str) -> list[tuple]:
    o = origin.replace("-", "_")
    return [_row("pass_started", o), _row("pass_completed", o)]


def _splice(cc, msgs):
    cc.compress(msgs + _messages(4, "new")[1:], current_tokens=cc.threshold_tokens + 1)
    cc.prepared_compaction.consumed()  # the commit, which counts the summary as used
    return [_row("used")]


def _memory(cc, msgs):
    cc.compress(msgs, current_tokens=cc.threshold_tokens + 1, memory_context="provider note")
    return [_row("auto_disabled", reason="provider_context"), _row("discarded", reason="provider_context")]


def _moved(cc, msgs):
    cc._session_id = "S2"
    cc.compress(msgs, current_tokens=cc.threshold_tokens + 1)
    return [_row("discarded", reason="other_session")]


def _reset(cc, _msgs):
    cc.on_session_reset()
    return [_row("discarded", reason="user_reset")]


_OUTCOMES = {"splice": _splice, "memory": _memory, "moved": _moved, "reset": _reset}


@contextlib.contextmanager
def _bystander_env() -> Iterator[Path]:
    """The process-level HERMES_HOME (what a thread that lost the profile scope would resolve), metrics on."""
    outer = os.environ["HERMES_HOME"]
    with tempfile.TemporaryDirectory(prefix="r5c-env-") as tmp:
        home = write_hermes_home(Path(tmp), "http://127.0.0.1:9/v1")
        _metrics_on(home)
        os.environ["HERMES_HOME"] = str(home)
        try:
            yield home
        finally:
            shutdown_runtimes()
            os.environ["HERMES_HOME"] = outer


@_FEW
@given(plan=st.lists(st.tuples(st.sampled_from(sorted(_OUTCOMES)), st.sampled_from(["tool-batch", "turn-end"])),
                     min_size=1, max_size=4))
@example(plan=[("splice", "tool-batch"), ("memory", "turn-end"), ("moved", "tool-batch"), ("reset", "tool-batch")])
def test_pass_and_splice_outcomes_are_counted_in_the_owning_profile(plan):
    """Every pass (started on the caller, completed on the ``compaction-prepare`` thread) and every splice
    outcome lands as one closed-enum row in the profile that owns the compressor, never in the process-level
    home, even for rows the background thread records after ``maybe_prepare`` returned."""
    expected: Counter = Counter()
    with _bystander_env() as bystander, _home(metrics=True) as owner:
        for outcome, origin in plan:
            cc, msgs = _prep_compressor(), _messages(30)
            _run_pass(cc, msgs, origin)
            expected.update(_pass_rows(origin))
            expected.update(_OUTCOMES[outcome](cc, msgs))
        owned = _counts(owner, contract.PREPARED_COMPACTION_METRIC)
    assert owned == expected
    assert _counts(bystander, contract.PREPARED_COMPACTION_METRIC) == Counter()
    for dims in owned:
        assert contract.counter_dimensions_are_valid(contract.PREPARED_COMPACTION_METRIC, dict(dims)), dims


def _rows_in(home: Path) -> list[dict[str, str]]:
    """Every prepared-compaction count *home* recorded, one dict per increment (drains the runtime: read once)."""
    counts = _counts(home, contract.PREPARED_COMPACTION_METRIC)
    for dims in counts:
        assert contract.counter_dimensions_are_valid(contract.PREPARED_COMPACTION_METRIC, dict(dims)), dims
    return [dict(dims) for dims, n in sorted(counts.items()) for _ in range(n)]


def _discards(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [r for r in rows if r["event"] == "discarded"]


def _held_pass(origin: str) -> tuple[ContextCompressor, threading.Thread]:
    cc = _prep_compressor()
    cc.gate, cc.last_prompt_tokens = threading.Event(), 19_500
    thread = pc.maybe_prepare(PrepHost(cc), _messages(30), origin=origin)
    assert thread is not None
    return cc, thread


def _wait_timeout(origin: str, _llm: FakeLLMServer) -> None:
    from agent.auxiliary_client import aux_stream_deadline

    slow, running = _held_pass(origin)
    with aux_stream_deadline(time.monotonic() + 0.2):
        slow.compress(_messages(30), current_tokens=slow.threshold_tokens + 1)
    running.join(5.0)


def _spliced_not_committed(origin: str, _llm: FakeLLMServer) -> None:
    from agent.compaction.ui.telemetry import _emit_compression_attempt_telemetry

    spliced, msgs = _prep_compressor(), _messages(30)
    _run_pass(spliced, msgs, origin)
    spliced.compress(msgs, current_tokens=spliced.threshold_tokens + 1)
    attempt = spliced._last_compression_telemetry
    assert attempt["prepared_summary"] is True
    # A pre-commit cancel restores the previous attempt's telemetry (no prepared_summary) before the record.
    spliced._last_compression_telemetry = spliced._active_compression_telemetry = {"attempt_id": "previous"}
    _emit_compression_attempt_telemetry(
        PrepHost(spliced), started_at=time.monotonic(), commit_status="aborted", split_status="aborted",
        failure_class="session_split_failed",
        attempt_seed={"attempt_id": attempt["attempt_id"], "session_id": "S1", "trigger_source": "auto"})


def _boundary_wakes_waiter(origin: str, _llm: FakeLLMServer) -> None:
    woken, running = _held_pass(origin)
    # The boundary arrives from another thread of the same profile (its context copied, as host threads carry it).
    timer = threading.Timer(0.2, contextvars.copy_context().run,
                            args=(woken.prepared_compaction.discard, "session reset"))
    timer.start()
    woken.compress(_messages(30), current_tokens=woken.threshold_tokens + 1)
    woken.gate.set()
    running.join(5.0)
    timer.join(5.0)


def _boundary_after_publish(origin: str, _llm: FakeLLMServer) -> None:
    from agent.auxiliary_client import aux_interrupt_protection

    raced, running = _held_pass(origin)
    state, fired = raced.prepared_compaction, []

    def publish_then_discard() -> bool:  # the host's hard-cancel check, polled by the waiting compaction
        pending = state._pending
        if not fired and pending is not None:
            fired.append(True)
            raced.gate.set()
            assert pending.done.wait(5)  # the pass published its summary
            state.discard("session reset")  # dropped before the waiter reads it
        return False

    with aux_interrupt_protection(cancel_check=publish_then_discard):
        raced.compress(_messages(30), current_tokens=raced.threshold_tokens + 1)
    running.join(5.0)
    assert fired


def _taken_then_aborted(origin: str, _llm: FakeLLMServer) -> None:
    aborted, msgs = _prep_compressor(), _messages(30)
    _run_pass(aborted, msgs, origin)
    held = aborted.prepared_compaction._entry
    assert aborted.prepared_compaction.take(msgs, held.session_id, held.compress_start, eligible=True)
    aborted.on_session_end(held.session_id, msgs)


def _denied_summary(origin: str, llm: FakeLLMServer) -> None:
    from agent.auxiliary_client import _reset_aux_unhealthy_cache

    llm.reset()
    _reset_aux_unhealthy_cache()
    llm.set_aux_responder(lambda _req: Error(401, "invalid api key"))
    try:
        failed = _prep_compressor(ContextCompressor, model="fake-model", provider="custom", base_url=llm.base_url,
                                  api_key="sk-fake-e2e")
        _run_pass(failed, _messages(30), origin)
    finally:
        llm.set_aux_responder(None)
        _reset_aux_unhealthy_cache()


def _check_wait_timeout(rows: list[dict], o: str) -> None:
    assert [d for d in _discards(rows) if d["reason"] == "wait_timeout" and d["wait_bucket"] != "none"], rows
    assert dict(_row("pass_cancelled", o, "wait_timeout")) in rows


def _only_discard(reason: str):
    def check(rows: list[dict], _o: str) -> None:
        assert _discards(rows) == [dict(_row("discarded", reason=reason))], rows
    return check


def _has(event: str, failure_class: str, own_origin: bool):
    def check(rows: list[dict], o: str) -> None:
        assert dict(_row(event, o if own_origin else "none", failure_class=failure_class)) in rows, rows
    return check


# Each waste mode runs in its own profile home: (scenario, check on that home's rows).
_WASTE = {
    "wait_timeout": (_wait_timeout, _check_wait_timeout),
    "spliced_not_committed": (_spliced_not_committed, _has("compaction_failed", "session_split_failed", False)),
    "boundary_wakes_waiter": (_boundary_wakes_waiter, _only_discard("session_boundary")),
    "boundary_after_publish": (_boundary_after_publish, _only_discard("session_boundary")),
    "taken_then_aborted": (_taken_then_aborted, _only_discard("compaction_aborted")),
    "denied_summary": (_denied_summary, _has("pass_failed", "summary_auth_failure", True)),
}


@settings(max_examples=2, deadline=None, phases=_PHASES, suppress_health_check=[HealthCheck.too_slow])
@given(origin=st.sampled_from(["tool-batch", "turn-end"]),
       modes=st.lists(st.sampled_from(sorted(_WASTE)), min_size=1, max_size=3, unique=True))
@example(origin="tool-batch", modes=sorted(_WASTE))
def test_waste_modes_say_why(llm, origin, modes):
    """A wait that timed out (the pass is cancelled with that reason), a spliced compaction that did not commit,
    a session boundary that wakes a waiting compaction (one discard, by the boundary, also when it lands between
    the pass publishing and the waiter reading it), a taken summary whose compaction aborted, and a pass whose
    summary call is denied: each is a row in its profile that says why."""
    for mode in modes:
        scenario, check = _WASTE[mode]
        with _home(llm.base_url, metrics=True) as home:
            scenario(origin, llm)
            rows = _rows_in(home)
        check(rows, origin.replace("-", "_"))


# ── manual compress: the history fence before lease admission ──────────────────────────────────────

_PARENT = "manual-fence-parent"


@contextlib.contextmanager
def _fence_agent(llm: FakeLLMServer, pairs: int) -> Iterator[tuple[Any, Any, list]]:
    """A real ``AIAgent`` on a real store seeded with *pairs* exchanges, its summaries from the loopback."""
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from tests.fixtures.storage_read import conversation
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with _home(llm.base_url), tempfile.TemporaryDirectory(prefix="r5c-store-") as tmp:
        llm.reset()
        store = open_persistence(profile_scope(home=Path(tmp)))
        seed_session(store, _PARENT, "cli")
        for i in range(pairs):
            seed_messages(store, _PARENT, {"role": "user", "content": f"question {i} " + "x" * 3_000},
                          {"role": "assistant", "content": f"answer {i} " + "y" * 3_000})
        before = conversation(store, _PARENT)
        agent = AIAgent(base_url=llm.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
                        platform="cli", quiet_mode=True, persistence=store, session_id=_PARENT,
                        skip_context_files=True, skip_memory=True, enabled_toolsets=[])
        agent.context_compressor.tail_token_budget = 10
        llm.push_aux(Text("[CONTEXT SUMMARY] earlier turns"))
        try:
            yield store, agent, before
        finally:
            agent.close()
            store.close()


@settings(max_examples=2, deadline=None, phases=_PHASES, suppress_health_check=[HealthCheck.too_slow])
@given(pairs=st.integers(min_value=6, max_value=10), here=st.one_of(st.none(), st.integers(min_value=1, max_value=3)),
       stale=st.booleans())
@example(pairs=12, here=None, stale=False)
@example(pairs=12, here=None, stale=True)
@example(pairs=12, here=2, stale=True)
def test_manual_compress_never_publishes_a_snapshot_invalidated_before_lease_admission(llm, pairs, here, stale):
    """A guarded edit that wins after the host snapshot but before the durable lease makes the compaction a clean
    no-op: lease released, nothing removed, the agent stays on its session, no live compression child, the parent
    still open, the store and the session history hold the edit, and the attempt logs ``snapshot_stale``. Without
    the edit the real summary commits."""
    from persistence.conversation.messages import NewMessage, ReplaceMode
    from persistence.sqlite.conversation._store.compression import find_live_compression_child
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_read import conversation, session_row

    with _fence_agent(llm, pairs) as (store, agent, before):
        session = {"agent": agent, "history_lock": threading.Lock(), "history": list(before), "history_version": 1,
                   "running": False, "session_key": _PARENT, "cwd": tempfile.gettempdir()}
        replacement = [{"role": "user", "content": "edited question"},
                       {"role": "assistant", "content": "edited answer"}]
        landed: list[Any] = []

        def concurrent_edit(_kind: str, _message: Any = None) -> None:  # the host's status_callback
            if stale and not landed:
                landed.append(store.coordination.get_compression_lock_holder(session_id=_PARENT))
                with session["history_lock"]:
                    store.messages.replace_transcript(_PARENT, [NewMessage.from_live(m) for m in replacement],
                                                      ReplaceMode.DESTRUCTIVE, reject_active_turn_lease=True)
                    session["history"] = replacement
                    session["history_version"] += 1

        agent.status_callback = concurrent_edit
        arg = f"here {here}" if here else ""
        with _tap("agent.compaction.conversation_compression") as tap:
            removed, _usage = server._compress_session_history(session, focus_topic=arg, before_messages=before,
                                                               history_version=1)
        assert store.coordination.get_compression_lock_holder(session_id=_PARENT) is None
        assert agent.session_id == _PARENT
        assert find_live_compression_child(raw_holder(store), _PARENT) is None
        if not stale:
            assert removed > 0
            return
        assert landed == [None], "the edit must land before lease admission"
        assert removed == 0
        assert session_row(store, _PARENT)["ended_at"] is None
        assert [m["content"] for m in conversation(store, _PARENT)] == ["edited question", "edited answer"]
        assert session["history"] == replacement
        assert any('"failure_class":"snapshot_stale"' in r.getMessage() for r in tap.records)


@settings(max_examples=2, deadline=None, phases=_PHASES, suppress_health_check=[HealthCheck.too_slow])
@given(pairs=st.integers(min_value=6, max_value=10), arg=st.sampled_from(["", "here 1", "here 2"]))
def test_a_raising_snapshot_check_releases_the_lease(llm, pairs, arg):
    """The snapshot check runs under the held lease; when it raises, the lease is released and neither the session
    id nor the stored conversation changes."""
    from agent.compaction.modes.manual import compress_now, parse_compress_args
    from tests.fixtures.storage_read import conversation

    with _fence_agent(llm, pairs) as (store, agent, before):
        held: list[Any] = []

        def fail_validation() -> bool:
            held.append(store.coordination.get_compression_lock_holder(session_id=_PARENT))
            raise RuntimeError("validation failed")

        with pytest.raises(RuntimeError, match="validation failed"):
            compress_now(agent, before, parse_compress_args(arg), snapshot_is_current=fail_validation)
        assert len(held) == 1 and held[0] is not None
        assert store.coordination.get_compression_lock_holder(session_id=_PARENT) is None
        assert agent.session_id == _PARENT
        assert conversation(store, _PARENT) == before
