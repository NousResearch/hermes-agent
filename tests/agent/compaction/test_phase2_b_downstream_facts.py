"""Phase 2 PR-B: every downstream meter reads one ``ContextSnapshot``, every trigger one route plan.

Zero mocks: each property drives the real ``ContextCompressor``, the real plan resolver and the real
builders in ``agent.compaction.ui.display`` / ``agent.compaction.route_plan``. The invariants pinned here:

* A compaction leaves no stale figure: while the engine awaits its first real reading, the snapshot (and
  every usage payload built from it) carries no prompt tokens, whatever the pre-compaction ledger held.
* The snapshot is the plan's: window, trigger, trigger percent and strategy equal ``route_plan_for_agent``'s,
  and the usage fields stay inside the window with a whole percent in 0..100.
* A hypothetical plan (gateway hygiene before an agent exists, the ``/model`` switch preview) never sets a
  trigger above its window, and agrees with the live plan's trigger for the same engine and window.
* A live ``compression.*`` edit goes through ``ContextCompressor.apply_config``: removing every key returns
  the compressor to exactly the knobs a freshly built one holds.
* Manual ``/compress`` status edges use only ``EventKind``-derived status kinds, and an outcome's terminal
  edge is ``compacted`` for every kind, so viewers close the compacting state on one vocabulary.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.facts import CONTEXT_SOURCES, OUTCOME_KINDS, CompactionOutcome, ContextSnapshot
from agent.compaction.host_views import compaction_config_of
from agent.compaction.route_plan import hypothetical_route_plan, route_plan_for_agent
from agent.compaction.ui import display
from tests.agent.compaction.test_plugin_engine_parity_properties import PluginEngine, RatioEngine, _hosted

_WINDOWS = st.integers(16_384, 2_000_000)
_PROMPTS = st.integers(0, 3_000_000)


def _compressor(window: int, *, threshold_percent: float = 0.5, cap: Any = None) -> ContextCompressor:
    compressor = ContextCompressor(model="gpt-4o", threshold_percent=threshold_percent, threshold_tokens_cap=cap,
                                   config_context_length=window, quiet_mode=True)
    compressor.context_length = window
    return compressor


def _agent(compressor: ContextCompressor, **flags: Any) -> SimpleNamespace:
    """A host carrying the route facts ``route_plan_for_agent`` reads; flags left out keep their defaults."""
    return SimpleNamespace(context_compressor=compressor, model="gpt-4o", provider="openai", api_mode="chat_completions",
                           base_url="https://api.openai.com/v1", **flags)


# -- the snapshot after a compaction ------------------------------------------------------------------


@settings(max_examples=40, deadline=None)
@given(window=_WINDOWS, stale=st.integers(1, 3_000_000), count=st.integers(1, 30))
def test_a_compaction_never_leaves_the_pre_compaction_figure_on_any_meter(window: int, stale: int, count: int) -> None:
    compressor = _compressor(window)
    compressor.last_prompt_tokens, compressor.compression_count = stale, count
    compressor.awaiting_real_usage_after_compression = True
    snapshot = display.context_snapshot(_agent(compressor))
    assert snapshot is not None
    assert snapshot.awaiting_real_usage and snapshot.prompt_tokens == 0 and not snapshot.has_reading
    assert snapshot.usage_fields() == {} == display.context_usage_fields(compressor)
    assert snapshot.compression_count == count and snapshot.context_window == window


@settings(max_examples=40, deadline=None)
@given(window=_WINDOWS, before=st.integers(1, 3_000_000), after=st.integers(1, 3_000_000))
def test_the_first_real_reading_after_a_compaction_is_shown(window: int, before: int, after: int) -> None:
    compressor = _compressor(window)
    compressor.last_prompt_tokens = before
    compressor.awaiting_real_usage_after_compression = True
    compressor.update_from_response({"prompt_tokens": after, "completion_tokens": 10, "total_tokens": after + 10})
    snapshot = display.engine_snapshot(compressor)
    assert snapshot is not None and not snapshot.awaiting_real_usage
    assert snapshot.prompt_tokens == after
    assert snapshot.usage_fields()["context_used"] == min(after, window)


# -- the snapshot is the route plan's -----------------------------------------------------------------


@settings(max_examples=40, deadline=None)
@given(window=_WINDOWS, shown=_PROMPTS, pct=st.floats(0.1, 0.95), enabled=st.booleans(),
       cap=st.one_of(st.none(), st.integers(1_000, 3_000_000)))
def test_the_snapshot_shows_the_plan_window_trigger_and_strategy(
    window: int, shown: int, pct: float, enabled: bool, cap: Any,
) -> None:
    compressor = _compressor(window, threshold_percent=pct, cap=cap)
    compressor.last_prompt_tokens = shown
    agent = _agent(compressor, compression_enabled=enabled)
    plan = route_plan_for_agent(agent)
    snapshot = display.context_snapshot(agent)
    assert snapshot is not None
    assert (snapshot.context_window, snapshot.threshold_tokens, snapshot.strategy) == (
        plan.context_window, plan.threshold_tokens, plan.strategy)
    assert snapshot.threshold_percent == plan.threshold_percent == compressor.threshold_percent
    assert snapshot.strategy == ("local" if enabled else "disabled")
    assert snapshot.source in CONTEXT_SOURCES
    fields = snapshot.usage_fields()
    if shown <= 0:
        assert fields == {}
        return
    assert 0 < fields["context_used"] <= fields["context_max"] == window
    assert fields["context_percent"] == snapshot.percent and 0 <= snapshot.percent <= 100
    assert snapshot.headroom_tokens == max(0, plan.threshold_tokens - snapshot.used_tokens)


@settings(max_examples=40, deadline=None)
@given(window=_WINDOWS, cap=st.integers(1_000, 3_000_000), pct=st.floats(0.1, 0.95))
def test_the_cap_is_named_only_when_it_set_the_trigger(window: int, cap: int, pct: float) -> None:
    compressor = _compressor(window, threshold_percent=pct, cap=cap)
    plan = route_plan_for_agent(_agent(compressor))
    assert plan.threshold_cap_applied is (plan.threshold_tokens == min(cap, window))
    banner = display.compaction_banner(_agent(compressor))
    assert ("capped at" in banner) is plan.threshold_cap_applied
    assert f"{plan.threshold_tokens:,}" in banner and f"{plan.context_window:,}" in banner


def test_a_duck_typed_engine_produces_no_meter() -> None:
    """A look-alike that is not a ``ContextEngine`` is never read: no window, no figure is guessed."""
    fake = SimpleNamespace(last_prompt_tokens=90_000, context_length=100_000, compression_count=3)
    assert display.context_snapshot(SimpleNamespace(context_compressor=fake)) is None
    assert display.context_usage_fields(fake) == {}


# -- hypothetical plans (hygiene, /model switch preview) ------------------------------------------------


@settings(max_examples=60, deadline=None)
@given(window=st.integers(0, 3_000_000), pct=st.floats(0.0, 1.5, allow_nan=False),
       previewed=st.one_of(st.none(), st.integers(0, 5_000_000)))
def test_a_hypothetical_trigger_never_exceeds_its_window(window: int, pct: float, previewed: Any) -> None:
    plan = hypothetical_route_plan(context_window=window, threshold_percent=pct, threshold_tokens=previewed)
    assert plan.context_window == window
    assert 0 <= plan.threshold_tokens
    if window > 0:
        assert plan.threshold_tokens <= window
    if previewed is None:
        assert plan.threshold_tokens == min(int(window * pct), window) if pct > 0 else plan.threshold_tokens == 0


@settings(max_examples=30, deadline=None)
@given(window=_WINDOWS, pct=st.floats(0.1, 0.95), cap=st.one_of(st.none(), st.integers(1_000, 3_000_000)))
def test_the_switch_preview_quotes_the_trigger_the_compressor_installs(window: int, pct: float, cap: Any) -> None:
    from hermes_cli.context_switch_guard import _threshold_tokens

    compressor = _compressor(window, threshold_percent=pct, cap=cap)
    quoted = _threshold_tokens(compressor, "gpt-4o", window, "openai", incoming_reservation=lambda: compressor.max_tokens)
    assert quoted == route_plan_for_agent(_agent(compressor)).threshold_tokens
    assert quoted <= window


# -- live reload through apply_config ------------------------------------------------------------------

_KNOB_EDITS = st.fixed_dictionaries({}, optional={
    "threshold": st.floats(0.2, 0.9),
    "threshold_tokens": st.one_of(st.none(), st.integers(10_000, 400_000)),
    "target_ratio": st.floats(0.05, 0.95),
    "protect_last_n": st.integers(-3, 60),
    "min_tail_user_messages": st.integers(-3, 6),
    "tail_mode": st.sampled_from(["lean", "legacy", "LEGACY", "bogus"]),
    "proactive_prune_tokens": st.one_of(st.integers(-10, 200_000), st.booleans()),
    "proactive_prune_min_result_chars": st.integers(0, 50_000),
    "proactive_prune_min_reclaim_tokens": st.integers(-10, 50_000),
})
_KNOBS = ("threshold_percent", "threshold_tokens_cap", "summary_target_ratio", "protect_last_n",
          "min_tail_user_messages", "tail_mode", "proactive_prune_tokens", "proactive_prune_min_result_chars",
          "proactive_prune_min_reclaim_tokens", "model_thresholds")


def _knobs(compressor: ContextCompressor) -> dict[str, Any]:
    return {name: getattr(compressor, name) for name in _KNOBS} | {"threshold_tokens": compressor.threshold_tokens}


def _live_reload(agent: Any, compression: dict[str, Any], *, window: int | None = None) -> None:
    """A Desktop/TUI config save: ``compression`` plus, with *window*, the route's ``model.context_length`` pin."""
    from tui_gateway.session_compression import _apply_live_compression_config

    cfg: dict[str, Any] = {"compression": compression}
    if window is not None:
        cfg["model"] = {"default": "gpt-4o", "provider": "openai", "base_url": "https://api.openai.com/v1",
                        "context_length": window}
    _apply_live_compression_config(agent, cfg)


@settings(max_examples=25, deadline=None)
@given(edit=_KNOB_EDITS)
def test_removing_every_key_restores_a_fresh_compressors_knobs(edit: dict[str, Any]) -> None:
    window = 200_000
    live = _compressor(window)
    agent = _agent(live)
    _live_reload(agent, edit)
    assert live.protect_last_n >= 0 and live.min_tail_user_messages >= 1 and live.proactive_prune_tokens >= 0
    assert live.tail_mode in ("lean", "legacy") and 0.10 <= live.summary_target_ratio <= 0.80
    assert live.threshold_tokens <= window
    _live_reload(agent, {})
    fresh = _compressor(window)
    _live_reload(_agent(fresh), {})
    assert _knobs(live) == _knobs(fresh)


@settings(max_examples=25, deadline=None)
@given(pct=st.floats(0.2, 0.9))
def test_a_live_threshold_edit_moves_the_plan_trigger(pct: float) -> None:
    window = 300_000
    live = _compressor(window)
    agent = _agent(live, _config_context_length=window)
    _live_reload(agent, {"threshold": pct, "threshold_tokens": None}, window=window)
    assert live.context_length == window  # the pin the save kept
    rebuilt = _compressor(window, threshold_percent=pct)
    assert route_plan_for_agent(agent).threshold_tokens == route_plan_for_agent(_agent(rebuilt)).threshold_tokens


# -- outcomes and status edges ---------------------------------------------------------------------------


@settings(max_examples=60, deadline=None)
@given(aborted=st.booleans(), refused=st.booleans(), fallback=st.booleans(), skip=st.booleans(),
       error=st.one_of(st.none(), st.just(""), st.text(min_size=1, max_size=40)), committed=st.booleans())
def test_the_engine_outcome_mirrors_the_compressors_attempt_record(
    aborted: bool, refused: bool, fallback: bool, skip: bool, error: Any, committed: bool,
) -> None:
    compressor = _compressor(128_000)
    compressor._last_compress_aborted, compressor._last_compress_refused_would_grow = aborted, refused
    compressor._last_summary_fallback_used, compressor._last_feasibility_skip = fallback, skip
    compressor._last_summary_error = error
    outcome = display.engine_outcome(compressor, committed=committed)
    assert (outcome.aborted, outcome.refused_would_grow) == (aborted, refused)
    assert outcome.fallback_used is (fallback and not skip)
    assert outcome.failure_text == (error if error and error.strip() else None)
    assert outcome.kind == ("committed" if committed and not (aborted or refused) else "skipped")
    assert not outcome.is_error


@settings(max_examples=60, deadline=None)
@given(kind=st.sampled_from(sorted(OUTCOME_KINDS)), count=st.integers(1, 500))
def test_manual_compress_status_edges_use_only_the_event_vocabulary(kind: Any, count: int) -> None:
    start = display.manual_compacting_status(count, timestamp=time.time())
    end = display.manual_compaction_done_status(CompactionOutcome.of(kind), timestamp=time.time())
    assert start == {"kind": "compacting", "text": f"⠋ compressing {count} messages…"}
    assert end["kind"] == "compacted" and end["text"].strip()
    assert end["text"] == display.compaction_outcome_notice(CompactionOutcome.of(kind))


def test_a_committed_outcome_cannot_also_be_an_abort() -> None:
    with pytest.raises(ValueError):
        CompactionOutcome.of("committed", aborted=True)
    with pytest.raises(ValueError):
        ContextSnapshot(5, 10, 8, 0.5, 0, "local", awaiting_real_usage=True)


# -- the config view ------------------------------------------------------------------------------------


@settings(max_examples=40, deadline=None)
@given(enabled=st.one_of(st.booleans(), st.integers(0, 1), st.none()), persist=st.one_of(st.booleans(), st.none()))
def test_the_config_view_keeps_valid_flags_and_defaults_the_rest(enabled: Any, persist: Any) -> None:
    config = compaction_config_of(SimpleNamespace(compression_enabled=enabled, _persist_disabled=persist))
    assert config.compression_enabled is (enabled if isinstance(enabled, bool) else True)
    assert config.persist_disabled is (persist if isinstance(persist, bool) else False)


# -- hosted engines ----------------------------------------------------------------------------------------


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(ratio=st.floats(0.05, 0.95), threshold=st.integers(10_000, 2_000_000))
def test_a_hosted_engine_keeps_its_published_floor(tmp_path: Any, ratio: float, threshold: int) -> None:
    """The plugin host forwards public fields dynamically; the floor must read the same hosted as in process."""
    from agent.compaction.route_plan import summary_floor_tokens

    local = summary_floor_tokens(RatioEngine(ratio, threshold))
    assert local > 0
    assert summary_floor_tokens(_hosted(RatioEngine(ratio, threshold), tmp_path)) == local
    assert summary_floor_tokens(_hosted(PluginEngine(threshold_tokens=threshold), tmp_path)) == 0


class _CheckpointDuringRead(ContextCompressor):
    """A real compressor whose native checkpoint lands the instant a meter reads its prompt tokens."""

    @property
    def last_prompt_tokens(self) -> Any:
        value = self.__dict__.get("_ledger_prompt", 0)
        if value and self.__dict__.get("_arm"):
            self._arm = False
            self.note_native_compaction_checkpoint()
        return value

    @last_prompt_tokens.setter
    def last_prompt_tokens(self, value: Any) -> None:
        self.__dict__["_ledger_prompt"] = value


@settings(max_examples=25, deadline=None)
@given(window=_WINDOWS, tokens=st.integers(1, 3_000_000))
def test_a_checkpoint_between_reads_hides_the_figure_instead_of_raising(window: int, tokens: int) -> None:
    compressor = _CheckpointDuringRead(model="gpt-4o", config_context_length=window, quiet_mode=True)
    compressor.context_length = window
    compressor.last_prompt_tokens = tokens
    compressor._arm = True
    snapshot = display.engine_snapshot(compressor)
    assert snapshot is not None and snapshot.awaiting_real_usage and snapshot.prompt_tokens == 0
    assert snapshot.usage_fields() == {}


# -- manual /compress closing outcome ------------------------------------------------------------------------


def _summary(**flags: Any) -> dict[str, Any]:
    return {"noop": False, "aborted": False, "commit_failed": False} | flags


@settings(max_examples=40, deadline=None)
@given(noop=st.booleans(), aborted=st.booleans(), hosted=st.booleans(), counted=st.booleans())
def test_a_rolled_back_save_closes_as_a_failure_on_every_path(noop: bool, aborted: bool, hosted: bool,
                                                            counted: bool) -> None:
    summary = _summary(noop=noop, aborted=True, commit_failed=True)
    engine = None if hosted else _compressor(128_000)
    outcome = display.manual_compress_outcome(summary, engine, count_before=0, tokens=(9, 3) if counted else None)
    assert outcome.kind == "failed_transient" and outcome.is_error
    assert display.manual_compaction_done_status(outcome, timestamp=0.0)["kind"] == "compacted"


@settings(max_examples=40, deadline=None)
@given(before=st.integers(0, 20), advanced=st.integers(1, 5), tokens=st.integers(1, 500_000))
def test_a_native_compaction_with_an_unchanged_transcript_is_committed(before: int, advanced: int, tokens: int) -> None:
    engine = _compressor(128_000)
    engine.compression_count = before + advanced  # the provider compacted server-side
    outcome = display.manual_compress_outcome(_summary(noop=True), engine, count_before=before, tokens=(tokens, tokens))
    assert outcome.kind == "committed"
    assert outcome.before_tokens is None and outcome.after_tokens is None  # no local estimate quoted as savings


@settings(max_examples=40, deadline=None)
@given(count=st.integers(0, 20), hosted=st.booleans())
def test_an_unchanged_transcript_without_a_new_compaction_stays_skipped(count: int, hosted: bool) -> None:
    engine = _compressor(128_000)
    engine.compression_count = count
    outcome = display.manual_compress_outcome(_summary(noop=True), None if hosted else engine, count_before=count)
    assert outcome.kind == "skipped"
    aborted = display.manual_compress_outcome(_summary(aborted=True), None if hosted else engine, count_before=count)
    assert aborted.kind == "skipped" and not aborted.is_error  # an ordinary summary abort is no failure


# -- the remote viewer's window marker -------------------------------------------------------------------------


@settings(max_examples=30, deadline=None)
@given(window=_WINDOWS, pinned=st.booleans())
def test_a_remote_viewer_keeps_its_pinned_label(window: int, pinned: bool) -> None:
    from agent.compaction.context_accounting import agent_context_marker
    from hermes_cli.gateway_agent import _CompressorView

    view = _CompressorView()
    view.observe({"last_prompt_tokens": 1_000, "context_length": window})
    view._config_context_length = window if pinned else None
    agent = SimpleNamespace(context_compressor=view, model="gpt-4o", provider="openai",
                            base_url="https://api.openai.com/v1")
    assert (agent_context_marker(agent) == "pinned") is pinned
