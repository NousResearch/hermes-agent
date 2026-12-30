"""Zero-mock properties: the summariser feasibility probe and its latch, the latest-reply anchor at the compaction
commit boundary, and the per-turn compression budget re-arm.

Replaces the legacy mock suites ``tests/agent/test_compression_feasibility.py``,
``tests/agent/test_compression_last_assistant_anchor.py`` and ``tests/agent/test_compression_budget_rearm.py``.

* **Feasibility** (real ``AIAgent`` on loopback, real ``ContextCompressor``, real store): a summariser window
  below the trigger lowers it durably (ceiling survives a same-route window correction) and recalibrates the tail
  by the selected policy (lean is window-relative, legacy follows the trigger); the fix-it text offers
  ``threshold:`` only when the recomputed trigger would fit. A main-runtime change re-probes only a session that
  probed before, and an unchanged verdict is announced once. A warm agent re-probes when its compression route
  moves (task model, task pin, a named provider entry's URL, an entry's per-model pin, own-URL task with an
  entry pin), drops the old ceiling and the old summariser's cooldown (memory and session row); an unchanged route
  is not re-probed. The latch records the route read BEFORE the probe, so an edit landing during the probe is
  probed next time. An unreadable route never raises out of the main request. Provider entries are read from
  config.yaml now, except inside a bypass session (agent-start list). An unavailable summariser is a ``warn``
  (replayed once as ``lifecycle``), never compaction progress; a configured fallback chain that resolves is
  measured instead (named by its provider). A summariser inheriting the main route is measured on the LIVE main
  runtime.
* **Reply anchor** (real ``_ensure_compressed_keeps_last_assistant_reply`` on generated transcripts; real
  ``AIAgent._compress_context`` on a real SQLite store): the just-delivered reply stays live exactly once, in
  order, with strict alternation and whole tool groups; twins (stripped / parts / merged-summary wrapper) count
  as present; an older identical text never steals the anchor; Responses-API id variants pair; idle compaction
  treats the trailing prompt or plugin summary as a boundary; the shrink guard keeps compaction progressing;
  an un-slottable reply (tool chain, reused ids, older assistant at the slot) is skipped and logged; durable
  active and display views both hold it once; restored rounds respect request headroom.
* **Budget re-arm** (real ``AIAgent.run_conversation`` on loopback): ``compression.max_attempts: 1``; only
  provider usage under the threshold right after a compaction re-arms the budget.

Stand-ins (boundaries only): ``FakeLLMServer`` loopback providers (network); ``_FoldEngine``, a real
``ContextEngine`` subclass returning a scripted fold (plugin boundary: the anchor guards plugin engines that
fold the reply away); ``_UnreadableSection``, a ``dict`` subclass handed to ``session_auxiliary_scope`` whose
reads raise (a config section the route check cannot read); a ``status_callback`` recorder (the gateway sink
hook) which, in one property, rewrites config.yaml while the probe runs (an edit racing the probe);
``ConfigStore.active().invalidate()`` after each config write (cold read of the example's config.yaml).
"""

from __future__ import annotations

import json
import logging
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, event, example, given, settings
from hypothesis import strategies as st

from agent.auxiliary_task_config import session_auxiliary_scope
from agent.compaction._feasibility import (
    check_compression_model_feasibility,
    ensure_compression_feasibility_checked,
    lazy_compression_feasibility_check,
    revalidate_compression_feasibility,
)
from agent.compaction.context_compressor import (
    _MERGED_PRIOR_CONTEXT_HEADER,
    _MERGED_SUMMARY_DELIMITER,
    _SUMMARY_END_MARKER,
    COMPRESSED_SUMMARY_METADATA_KEY,
)
from agent.compaction.conversation_compression import compaction_status_kind
from agent.compaction.transcript_anchors import _ensure_compressed_keeps_last_assistant_reply
from agent.context_engine import ContextEngine
from agent.model_metadata import MINIMUM_CONTEXT_LENGTH, estimate_messages_tokens_rough
from hermes_cli.config_store import ConfigStore
from session_rules.turns import SUMMARY_PREFIX
from tests.fakes.fake_llm_provider import MODEL_ID, FakeLLMServer, Raw, Text, ToolCall
import itertools

_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)  # real agents + loopback: no shrink replays
_HEALTH = [HealthCheck.function_scoped_fixture, HealthCheck.too_slow]


def _slow(n: int) -> settings:
    return settings(max_examples=n, deadline=None, phases=_PHASES, suppress_health_check=_HEALTH)


_PURE = settings(max_examples=120, deadline=None, suppress_health_check=_HEALTH)
_SID = "w3-session"


@pytest.fixture(scope="module")
def w3_second() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


def _config(home: Any, data: dict[str, Any]) -> None:
    """The example's whole config.yaml (no merge: nothing leaks between examples), read cold."""
    home.write_config(data, merge=False)
    ConfigStore.active().invalidate()


def _main_config(srv: FakeLLMServer, window: int, percent: float, tail_mode: str = "lean", **extra: Any) -> dict:
    return {"model": {"provider": "custom", "base_url": srv.base_url, "default": MODEL_ID, "context_length": window},
            "compression": {"threshold": percent, "tail_mode": tail_mode}, "agent": {"api_max_retries": 1}, **extra}


@contextmanager
def _store() -> Iterator[Any]:
    from persistence_assembly import open_persistence, profile_scope

    with tempfile.TemporaryDirectory(prefix="w3-", ignore_cleanup_errors=True) as tmp:
        store = open_persistence(profile_scope(home=Path(tmp)), eager=True)
        try:
            yield store
        finally:
            store.close()


@contextmanager
def _agent(srv: FakeLLMServer, store: Any = None, on_status: Any = None, enabled_toolsets: tuple = ("memory",),
           **kw: Any) -> Iterator[Any]:
    """A real agent built from the example's config.yaml; every status line it emits is recorded (and handed to
    ``on_status``, the gateway sink hook, when given)."""
    from run_agent import AIAgent

    events: list[tuple[str, Any]] = []

    def sink(kind: str, text: Any) -> None:
        events.append((kind, text))
        if on_status is not None:
            on_status(kind, text)

    agent = AIAgent(base_url=srv.base_url, api_key="sk-main", provider="custom", model=MODEL_ID, quiet_mode=True,
                    skip_context_files=True, skip_memory=True, enabled_toolsets=list(enabled_toolsets), persistence=store,
                    session_id=_SID, status_callback=sink, **kw)
    _EVENTS[id(agent)] = events
    try:
        yield agent
    finally:
        _EVENTS.pop(id(agent), None)
        agent.close()


_EVENTS: dict[int, list[tuple[str, Any]]] = {}


def _warns(agent: Any) -> list[str]:
    return [str(text) for kind, text in _EVENTS[id(agent)] if kind == "warn"]


def _aux(url: str, model: str = "summariser", **extra: Any) -> dict:
    return {"provider": "custom", "base_url": url, "model": model, "api_key": "sk-aux", **extra}


def _trigger(agent: Any) -> int:
    return agent.context_compressor.threshold_tokens


# -- feasibility: clamp, tail policy, suggestion text -------------------------------------------------------------


@_slow(4)
@given(window=st.sampled_from([400_000, 1_000_000]), percent=st.sampled_from([0.5, 0.75, 0.85]),
       share=st.floats(0.0, 1.3), tail_mode=st.sampled_from(["lean", "legacy"]))
@example(window=1_000_000, percent=0.5, share=0.3, tail_mode="lean")  # threshold: 0.30 stays offered (>=512K)
@example(window=400_000, percent=0.85, share=0.2, tail_mode="legacy")
def test_summariser_below_the_trigger_lowers_it_durably_and_keeps_the_tail_policy(
        fake_llm, w3_second, hermes_home, window, percent, share, tail_mode):
    """A summariser window under the trigger lowers it to that window (a durable ceiling a same-route window
    correction re-applies) and announces it once; retention follows the selected policy (lean stays
    window-relative, legacy follows the lowered trigger) across repeated probes. Main windows of 512K and up
    keep the ``threshold:`` suggestion. A summariser at or above the trigger changes nothing."""
    _config(hermes_home, _main_config(fake_llm, window, percent, tail_mode))
    with _agent(fake_llm) as agent:
        engine = agent.context_compressor
        base, tail_before = _trigger(agent), engine.tail_token_budget
        aux = max(MINIMUM_CONTEXT_LENGTH, int(base * share))
        route = {"compression": _aux(w3_second.base_url, context_length=aux)}
        with session_auxiliary_scope(route):
            check_compression_model_feasibility(agent)
        if aux >= base:
            assert (_trigger(agent), engine._aux_context_ceiling, agent._compression_warning) == (base, None, None)
            assert engine.tail_token_budget == tail_before and _warns(agent) == []
            return
        assert _trigger(agent) == engine._aux_context_ceiling == aux
        notice = agent._compression_warning or ""
        assert "Auto-lowered" in notice and _warns(agent) == [notice]
        if window >= 512_000:  # no small-context floor: the lower-threshold suggestion survives recomputation
            assert f"threshold: 0.{int(aux / window * 100):02d}" in notice
        expected_tail = tail_before if tail_mode == "lean" else int(aux * engine.summary_target_ratio)
        assert engine.tail_token_budget == expected_tail
        with session_auxiliary_scope(route):
            check_compression_model_feasibility(agent)  # repeated probe: same trigger, same retention policy
        assert (_trigger(agent), engine.tail_token_budget, len(_warns(agent))) == (aux, expected_tail, 1)
        engine.update_model(agent.model, context_length=window, base_url=agent.base_url, api_key=agent.api_key,
                            provider=agent.provider, api_mode=agent.api_mode)  # same-route window correction
        assert _trigger(agent) == aux
        if tail_mode == "lean":
            assert engine.tail_token_budget == tail_before


# -- feasibility: a main-runtime change re-probes only a probed session ---------------------------------------------


@_slow(4)
@given(probed=st.booleans(), aux_kind=st.sampled_from(["clamps", "too_small"]), fb_window=st.sampled_from(
    [800_000, 1_000_000, 2_000_000]), percent=st.sampled_from([0.5, 0.75]))
@example(probed=False, aux_kind="clamps", fb_window=1_000_000, percent=0.5)
@example(probed=True, aux_kind="clamps", fb_window=1_000_000, percent=0.5)
@example(probed=True, aux_kind="too_small", fb_window=1_000_000, percent=0.5)
def test_runtime_change_reprobes_only_a_probed_session_and_announces_a_verdict_once(
        fake_llm, w3_second, hermes_home, probed, aux_kind, fb_window, percent):
    """The summariser fits the primary's trigger but not the fallback's. Fallback activation keeps a never-probed
    session lazy (no clamp, latch unset); a probed one re-probes: the clamp lands on the new window, survives a
    same-route window correction, and an identical verdict on the next runtime change is not re-announced. A
    re-probe that fails (summariser under the minimum) leaves the latch unset for the compaction-time probe."""
    from agent.chat_completion_helpers import _update_fallback_context_compressor

    primary = 200_000
    aux = int(fb_window * percent) // 2 if aux_kind == "clamps" else MINIMUM_CONTEXT_LENGTH - 1
    _config(hermes_home, _main_config(fake_llm, primary, percent, auxiliary={"compression": _aux(
        w3_second.base_url, context_length=aux if aux_kind == "clamps" else primary)}))
    with _agent(fake_llm) as agent:
        if probed:
            ensure_compression_feasibility_checked(agent, MINIMUM_CONTEXT_LENGTH)
            assert agent._compression_feasibility_checked and _warns(agent) == []  # fits the primary
            if aux_kind == "too_small":  # the summariser was swapped for one under the minimum
                _config(hermes_home, _main_config(fake_llm, primary, percent, auxiliary={"compression": _aux(
                    w3_second.base_url, context_length=aux)}))
        engine = agent.context_compressor
        for hop, url in enumerate((w3_second.base_url, fake_llm.base_url)):
            agent.base_url, agent._config_context_length = url, fb_window
            _update_fallback_context_compressor(agent)
            assert engine.context_length == fb_window
            if not probed or aux_kind == "too_small":
                assert _trigger(agent) == int(fb_window * engine.threshold_percent), hop
                assert agent._compression_feasibility_checked is False and _warns(agent) == []
                continue
            assert _trigger(agent) == aux and agent._compression_feasibility_checked is True
            assert len(_warns(agent)) == 1, _warns(agent)  # the same verdict is announced once across hops
            engine.update_model(agent.model, context_length=fb_window, base_url=agent.base_url,
                                api_key=agent.api_key, provider=agent.provider, api_mode=agent.api_mode)
            assert _trigger(agent) == aux  # durable ceiling


# -- feasibility: a moved compression route re-probes a warm agent --------------------------------------------------

_SMALL, _BIG = 80_000, 900_000


def _route_small_big(kind: str, aux: int, phase: int, urls: tuple[str, str]) -> dict:
    """The ``auxiliary.compression`` block plus ``custom_providers`` for one compression route whose summariser
    has an ``aux``-token window. ``phase`` picks the second route for kinds whose route moves on its own."""
    gw = urls[0]
    entry = {"name": "work-gateway", "base_url": gw, "api_key": "sk-gw", "models": {"s": {"context_length": aux}}}
    table = {
        "task_model": ({"provider": "custom", "base_url": gw, "model": f"m{phase}", "api_key": "sk-aux"},
                       [{**entry, "models": {f"m{phase}": {"context_length": aux}}}]),
        "task_pin": (_aux(gw, "s", context_length=aux), []),
        "entry_url": ({"provider": "work-gateway", "model": "s"}, [{**entry, "base_url": urls[phase]}]),
        "entry_pin": ({"provider": "work-gateway", "model": "s"}, [entry]),
        "own_url_entry_pin": ({"provider": "custom", "base_url": gw, "model": "s", "api_key": "sk-aux"}, [entry]),
    }
    task, entries = table[kind]
    return {"auxiliary": {"compression": task}, "custom_providers": entries}


_FIRST_PROBE = {
    "turn_preflight": lambda agent: ensure_compression_feasibility_checked(agent, MINIMUM_CONTEXT_LENGTH),
    "model_switch": revalidate_compression_feasibility,
    "first_compaction": lazy_compression_feasibility_check,
}
_MOVES_ON_ITS_OWN = {"task_model", "entry_url"}


@_slow(6)
@given(kind=st.sampled_from(["task_model", "task_pin", "entry_url", "entry_pin", "own_url_entry_pin"]),
       first_probe=st.sampled_from(sorted(_FIRST_PROBE)), first=st.sampled_from([_SMALL, _BIG]),
       second=st.sampled_from([_SMALL, _BIG]), rewrite_same=st.booleans())
@example(kind="task_model", first_probe="turn_preflight", first=_SMALL, second=_BIG, rewrite_same=False)
@example(kind="task_pin", first_probe="model_switch", first=_SMALL, second=_BIG, rewrite_same=False)
@example(kind="entry_url", first_probe="first_compaction", first=_SMALL, second=_BIG, rewrite_same=False)
@example(kind="entry_pin", first_probe="turn_preflight", first=_BIG, second=_SMALL, rewrite_same=False)
@example(kind="own_url_entry_pin", first_probe="turn_preflight", first=_BIG, second=_SMALL, rewrite_same=False)
@example(kind="entry_url", first_probe="model_switch", first=_SMALL, second=_SMALL, rewrite_same=False)
@example(kind="task_pin", first_probe="turn_preflight", first=_SMALL, second=_BIG, rewrite_same=True)
def test_a_moved_compression_route_reprobes_and_drops_the_old_summarisers_ceiling_and_cooldown(
        fake_llm, w3_second, hermes_home, kind, first_probe, first, second, rewrite_same):
    """Whatever path latched the probe, the next request on a moved route (config.yaml edited on a warm agent)
    re-probes with the new summariser's own window: the old ceiling and the old summariser's failure cooldown
    (memory and session row) are dropped. An unmoved route is not re-probed and keeps both."""
    import time

    from persistence.conversation.sessions import NewSession

    urls = (fake_llm.base_url, w3_second.base_url)
    window, percent = 1_000_000, 0.75
    base = int(window * percent)
    _config(hermes_home, _main_config(fake_llm, window, percent, **_route_small_big(kind, first, 0, urls)))
    with _store() as store:
        store.sessions.create(NewSession(session_id=_SID, source="cli"))
        with _agent(fake_llm, store) as agent:
            engine = agent.context_compressor
            _FIRST_PROBE[first_probe](agent)
            assert agent._compression_feasibility_checked is True
            assert _trigger(agent) == min(first, base)
            engine._record_compression_failure_cooldown(300, "the retired summariser failed")
            assert store.messages.read_compression_cooldown(_SID, time.time()) is not None

            phase = 0 if rewrite_same else 1
            aux = first if rewrite_same else second
            _config(hermes_home, _main_config(fake_llm, window, percent, **_route_small_big(kind, aux, phase, urls)))
            ensure_compression_feasibility_checked(agent, 200_000)

            moved = not rewrite_same and (kind in _MOVES_ON_ITS_OWN or first != second)
            event(f"moved={moved}")
            now = aux if moved else first
            assert _trigger(agent) == min(now, base), (moved, now)
            assert engine._aux_context_ceiling == (now if now < base else None)
            cooldown_row = store.messages.read_compression_cooldown(_SID, time.time())
            if moved:
                assert engine.get_active_compression_failure_cooldown() is None and cooldown_row is None
            else:
                assert engine.get_active_compression_failure_cooldown() is not None and cooldown_row is not None


class _ChunkedEngine(ContextEngine):
    """A plugin engine that summarises in pieces: the summariser's window does not limit its trigger."""

    name = "chunked"
    context_length, threshold_tokens, threshold_percent = 1_000_000, 750_000, 0.75

    def update_from_response(self, usage: dict[str, Any]) -> None:
        self.last_prompt_tokens = usage["prompt_tokens"]

    def should_compress(self, prompt_tokens: Any = None) -> bool:
        return (prompt_tokens or self.last_prompt_tokens) >= self.threshold_tokens

    def compress(self, messages: list, **_kw: Any) -> list:
        return messages


def test_a_plugin_engine_keeps_its_own_trigger_and_nothing_is_announced(fake_llm, w3_second, hermes_home):
    """Neither a summariser window under the trigger nor a moved route touches a plugin engine's sizing, its own
    field named like the built-in ceiling included; there is nothing to act on, so no notice either."""
    _config(hermes_home, _main_config(fake_llm, 1_000_000, 0.75))
    with _agent(fake_llm) as agent:
        engine = agent.context_compressor = _ChunkedEngine()
        for window in (272_000, 300_000):
            with session_auxiliary_scope({"compression": _aux(w3_second.base_url, f"s{window}", context_length=window)}):
                ensure_compression_feasibility_checked(agent, 200_000)
            assert (engine.threshold_tokens, engine.threshold_percent) == (750_000, 0.75)
            assert not engine.should_compress(400_000) and _warns(agent) == []
            engine.__dict__["_aux_context_ceiling"] = 700_000
        assert engine.__dict__["_aux_context_ceiling"] == 700_000


# -- feasibility: which provider entries the probe reads ------------------------------------------------------------


@_slow(3)
@given(at_start=st.sampled_from([_SMALL, _BIG]), now=st.sampled_from([_SMALL, _BIG]), bypass=st.booleans())
@example(at_start=_BIG, now=_SMALL, bypass=False)
@example(at_start=_BIG, now=_SMALL, bypass=True)
def test_the_probe_reads_provider_entries_as_configured_now_except_in_a_bypass_session(
        fake_llm, w3_second, hermes_home, at_start, now, bypass):
    """A provider entry's per-model pin is read from config.yaml when the summariser is measured, not from the
    list captured at agent start; a bypass session (its side tasks carry their own section) never reads the
    profile's entries and keeps the agent-start list."""
    window, percent = 1_000_000, 0.75
    gw = w3_second.base_url
    task = _aux(gw, "small")

    def entries(pin: int) -> list[dict]:
        return [{"name": "work-gateway", "base_url": gw, "models": {"small": {"context_length": pin}}}]

    _config(hermes_home, _main_config(fake_llm, window, percent, custom_providers=entries(at_start)))
    with _agent(fake_llm) as agent:
        _config(hermes_home, _main_config(fake_llm, window, percent, custom_providers=entries(now),
                                          auxiliary={"compression": task}))
        if bypass:
            with session_auxiliary_scope({"compression": task}):
                check_compression_model_feasibility(agent)
        else:
            check_compression_model_feasibility(agent)
        measured = at_start if bypass else now
        assert _trigger(agent) == min(measured, int(window * percent))


# -- feasibility: the latch records the route read before the probe -------------------------------------------------


@_slow(3)
@given(edited_to=st.sampled_from([_BIG, 400_000]))
def test_a_route_edited_while_the_probe_runs_is_probed_again(fake_llm, w3_second, hermes_home, edited_to):
    """The summariser pin is edited while the probe runs (the gateway sink receives the clamp notice and the
    profile is rewritten in that window): the next request probes the edited route instead of trusting the
    earlier measurement."""
    window, percent = 1_000_000, 0.75

    def cfg(pin: int) -> dict:
        return _main_config(fake_llm, window, percent, auxiliary={"compression": _aux(
            w3_second.base_url, context_length=pin)})

    _config(hermes_home, cfg(_SMALL))
    edits: list[int] = []

    def edit_during_probe(kind: str, _text: Any) -> None:
        if kind == "warn" and not edits:
            edits.append(edited_to)
            _config(hermes_home, cfg(edited_to))

    with _agent(fake_llm, on_status=edit_during_probe) as agent:
        ensure_compression_feasibility_checked(agent, MINIMUM_CONTEXT_LENGTH)
        assert edits == [edited_to] and _trigger(agent) == _SMALL  # measured before the edit landed
        ensure_compression_feasibility_checked(agent, MINIMUM_CONTEXT_LENGTH)
        assert _trigger(agent) == min(edited_to, int(window * percent))


# -- feasibility: an unreadable route never stops the main request --------------------------------------------------


class _UnreadableSection(dict):
    """A compression section the route check cannot read (a value whose reads fail)."""

    def get(self, key: Any, default: Any = None) -> Any:
        raise AttributeError("strip")


@_slow(3)
@given(tokens=st.integers(0, MINIMUM_CONTEXT_LENGTH - 1))
def test_an_unreadable_compression_route_never_raises_out_of_the_main_request(
        fake_llm, w3_second, hermes_home, tokens):
    _config(hermes_home, _main_config(fake_llm, 1_000_000, 0.75))
    with _agent(fake_llm) as agent:
        with session_auxiliary_scope({"compression": _aux(w3_second.base_url, context_length=_BIG)}):
            ensure_compression_feasibility_checked(agent, MINIMUM_CONTEXT_LENGTH)
        assert agent._compression_feasibility_checked is True
        with session_auxiliary_scope({"compression": _UnreadableSection(provider="custom")}):
            ensure_compression_feasibility_checked(agent, tokens)  # must not raise
        assert agent._compression_feasibility_checked is False  # the route is re-probed later


# -- feasibility: notices, replay and the configured fallback chain -------------------------------------------------


@_slow(3)
@given(kind=st.sampled_from(["unavailable", "fallback_chain", "fits"]), provider=st.sampled_from(["nous", "openrouter"]),
       window=st.sampled_from([128_000, 1_000_000]))
@example(kind="unavailable", provider="nous", window=1_000_000)
@example(kind="fallback_chain", provider="nous", window=128_000)
@example(kind="fallback_chain", provider="nous", window=1_000_000)
@example(kind="fits", provider="nous", window=128_000)
def test_summariser_notices_are_warnings_replayed_once_and_never_compaction_progress(
        fake_llm, w3_second, hermes_home, kind, provider, window):
    """A configured summariser without credentials is one ``warn`` naming the provider, replayed once as a
    ``lifecycle`` diagnostic; neither reads as compaction progress. A configured fallback chain that resolves is
    measured instead (no unavailable notice; any clamp names the fallback's provider). A fitting summariser
    stores no notice and the replay sends nothing."""
    tasks = {
        "unavailable": {"provider": provider, "model": "x"},
        "fallback_chain": {"provider": provider, "model": "x", "fallback_chain": [
            {"provider": "custom", "model": "fb-summariser", "base_url": w3_second.base_url, "api_key": "sk-fb"}]},
        "fits": _aux(w3_second.base_url, context_length=window),
    }
    _config(hermes_home, _main_config(fake_llm, window, 0.75, auxiliary={"compression": tasks[kind]}))
    with _agent(fake_llm) as agent:
        check_compression_model_feasibility(agent)
        agent._replay_compression_warning()
        events = _EVENTS[id(agent)]
        assert "compacting" not in [compaction_status_kind(k, text) for k, text in events]
        if kind == "unavailable":
            assert [k for k, _ in events] == ["warn", "lifecycle"], events
            assert f"provider '{provider}' is unavailable" in str(events[0][1])
            assert str(events[1][1]) == str(events[0][1]) == agent._compression_warning
            return
        assert not any("unavailable" in str(text) for _, text in events)
        if kind == "fallback_chain" and window > 128_000:  # the fallback's 128K default window is measured
            assert _trigger(agent) == 128_000, _trigger(agent)
            assert "fb-summariser (custom)" in (agent._compression_warning or ""), agent._compression_warning
            return
        assert events == [] and agent._compression_warning is None


# -- feasibility: a summariser inheriting the main route is measured on the live runtime ----------------------------


@_slow(3)
@given(provider=st.sampled_from(["main", "auto"]), percent=st.sampled_from([0.5, 0.75]))
def test_a_summariser_on_the_main_route_is_measured_on_the_live_main_runtime(
        fake_llm, w3_second, hermes_home, provider, percent):
    """The live session runtime (here moved to another endpoint after start, as a fallback does) is what the
    probe resolves the summariser against: the same model on the live route reuses the main window, so a
    1M-token session is not clamped to the 128K the start-time endpoint advertises."""
    window = 1_000_000
    _config(hermes_home, _main_config(fake_llm, window, percent, auxiliary={"compression": {"provider": provider}}))
    with _agent(fake_llm) as agent:
        agent.base_url = w3_second.base_url
        check_compression_model_feasibility(agent)
        assert _trigger(agent) == int(window * percent) and agent._compression_warning is None


# -- reply anchor: generated transcripts through the real guard -----------------------------------------------------

_ANCHOR_LOGGER = "agent.compaction.transcript_anchors"
_REPLY = "x" * 200 + " just-delivered verdict report the user is still reading.  "  # trailing whitespace on purpose
_PLUGIN_SUMMARY = "[Recent Summary (d0, node 490)]\n\nEarlier turns summarized."
_FOLLOWER = "Thanks, one more question."


@contextmanager
def _records(logger_name: str = _ANCHOR_LOGGER) -> Iterator[list[logging.LogRecord]]:
    """Every record the named production logger emits while the block runs."""
    records: list[logging.LogRecord] = []
    handler = logging.Handler(logging.DEBUG)
    handler.emit = records.append  # type: ignore[method-assign]
    target = logging.getLogger(logger_name)
    old_level = target.level
    target.addHandler(handler)
    target.setLevel(logging.DEBUG)
    try:
        yield records
    finally:
        target.removeHandler(handler)
        target.setLevel(old_level)


def _call(style: str) -> tuple[dict, list[str]]:
    """A tool call in one id style, and every id its result may be keyed by."""
    styles = {
        "plain": ({"id": "c", "type": "function", "function": {"name": "read", "arguments": "{}"}}, ["c"]),
        "responses": ({"call_id": "call_c", "id": "fc_c", "response_item_id": "fc_c", "type": "function",
                       "function": {"name": "read", "arguments": "{}"}}, ["fc_c", "call_c"]),
    }
    return styles[style]


@st.composite
def _latest_turn_case(draw: st.DrawFn) -> dict:
    """One previous turn (maybe ending on the same text), an omitted bulky turn, and the latest turn: a lead
    assistant row with a tool round, then the closing reply; the engine kept a generated prefix and a boundary."""
    closer = draw(st.sampled_from(["Done.", "All set.", _REPLY]))
    old_text = draw(st.sampled_from([closer, "Tidied."]))
    style = draw(st.sampled_from(["plain", "responses"]))
    call, result_ids = _call(style)
    lead_text = draw(st.sampled_from(["Checking current task", ""]))
    follower = draw(st.booleans())
    keep_old = draw(st.booleans())
    old, done = {"role": "user", "content": "Old"}, {"role": "assistant", "content": old_text}
    lead = {"role": "assistant", "content": lead_text or None, "tool_calls": [call]}
    result = {"role": "tool", "content": "ok", "tool_call_id": draw(st.sampled_from(result_ids))}
    closing = done if (old_text == closer and draw(st.booleans())) else {"role": "assistant", "content": closer}
    original = [old, done, {"role": "user", "content": "omitted " + "x" * 2000},
                {"role": "assistant", "content": "omitted"}, {"role": "user", "content": "Current"},
                lead, result, closing]
    kept = [{"role": "user", "content": draw(st.sampled_from(["Old", "Old (edited)", "[Earlier Summary]"]))},
            dict(done)] if keep_old else []
    if follower:
        original.append({"role": "user", "content": "Next question"})
        boundary = draw(st.sampled_from(["summary", _PLUGIN_SUMMARY]))
        engine = [*kept, {"role": "user", "content": boundary}, {"role": "user", "content": "Next question"}]
    else:
        boundary = draw(st.sampled_from(["Current", _PLUGIN_SUMMARY]))
        engine = [*kept, {"role": "user", "content": boundary}]
    restored = [lead_text, "ok", closer] if lead_text else [closer]
    expected = [m["content"] for m in engine[:len(kept) + 1]] + restored + (["Next question"] if follower else [])
    return {"original": original, "engine": engine, "expected": expected, "restored": len(restored)}


@_PURE
@given(case=_latest_turn_case())
def test_the_latest_turn_is_restored_after_its_boundary_and_never_into_an_older_twin(case):
    """The latest turn (lead text + its tool round + closing reply) lands right after the boundary the engine
    kept: before the surviving follower, or at the end for an idle compaction whose transcript ends on the
    current prompt or a plugin summary. An older turn ending on identical text never counts as the reply nor
    anchors the slot; Responses-API call ids pair with a result keyed by any variant."""
    compressed = [dict(m) for m in case["engine"]]
    added = _ensure_compressed_keeps_last_assistant_reply(case["original"], compressed)
    assert [m.get("content") for m in compressed] == case["expected"]
    assert added is not None and len(added) == case["restored"]
    assert all(any(row is m for m in compressed) for row in added)  # the returned rows are the placed rows
    assert all(a.get("role") != "assistant" or b.get("role") != "assistant"
               for a, b in itertools.pairwise(compressed))


_TWINS = {
    "stripped": lambda text: {"role": "assistant", "content": text.strip()},
    "parts": lambda text: {"role": "assistant", "content": [{"type": "text", "text": text}]},
    "merged_summary": lambda text: {"role": "assistant", COMPRESSED_SUMMARY_METADATA_KEY: True, "content": (
        f"{_MERGED_PRIOR_CONTEXT_HEADER}\n{text}\n\n{_MERGED_SUMMARY_DELIMITER}\n\n{SUMMARY_PREFIX}\nEarlier turns."
        f"\n\n{_SUMMARY_END_MARKER}")},
}


@_PURE
@given(twin=st.sampled_from(sorted(_TWINS)), words=st.lists(st.sampled_from(["audit", "auth", "report", "x" * 40]),
       min_size=1, max_size=8), pad=st.sampled_from(["", "  ", "\n"]))
def test_a_normalized_twin_of_the_reply_counts_as_present(twin, words, pad):
    """An engine that kept the reply stripped, as a parts list, or inside the merged-summary wrapper did not drop
    it: nothing is reinserted, nothing is warned, and no assistant;assistant pair appears."""
    reply = " ".join(words) + " verdict." + pad
    original = [{"role": "user", "content": "Audit the auth module."}, {"role": "assistant", "content": "Short ack."},
                {"role": "user", "content": "Go deeper, full report."},
                {"role": "assistant", "content": reply, "finish_reason": "stop"},
                {"role": "user", "content": _FOLLOWER}]
    compressed = [{"role": "user", "content": _PLUGIN_SUMMARY}, _TWINS[twin](reply),
                  {"role": "user", "content": _FOLLOWER}]
    before = json.dumps(compressed, sort_keys=True)
    with _records() as records:
        assert _ensure_compressed_keeps_last_assistant_reply(original, compressed) is None
    assert json.dumps(compressed, sort_keys=True) == before
    assert not [r for r in records if r.levelno >= logging.WARNING]


@_PURE
@given(tool_size=st.integers(0, 6000), pad=st.integers(0, 3000), final_kept=st.booleans())
@example(tool_size=4000, pad=400, final_kept=False)  # only the closing answer fits
@example(tool_size=4000, pad=400, final_kept=True)  # the oversized prefix must not undo the shrink
@example(tool_size=0, pad=229, final_kept=False)  # the persisted marker's own token tips it over
@example(tool_size=1000, pad=1253, final_kept=False)  # the engine saved less than the closing answer costs
def test_restoring_the_reply_never_undoes_the_shrink(tool_size, pad, final_kept):
    """A multi-row reply ([text + call][result][closing text]) is restored only as far as compaction still
    shrinks the transcript: the whole turn when it fits, else the closing answer alone when that fits, else
    nothing; a restored lead always travels with its result."""
    lead = {"role": "assistant", "content": "Part 1 analysis.", "tool_calls": [
        {"id": "c_big", "type": "function", "function": {"name": "dump", "arguments": "{}"}}]}
    result = {"role": "tool", "content": "Z" * tool_size, "tool_call_id": "c_big"}
    final = {"role": "assistant", "content": "Part 2 conclusion."}
    original = [{"role": "user", "content": "short old q"}, {"role": "assistant", "content": "short old a"},
                {"role": "user", "content": "inspect"}, lead, result, final, {"role": "user", "content": _FOLLOWER}]
    summary = {"role": "user", "content": _PLUGIN_SUMMARY + " " + "s" * pad}
    compressed = [summary, *([dict(final)] if final_kept else []), {"role": "user", "content": _FOLLOWER}]
    rough_in, rough_out = estimate_messages_tokens_rough(original), estimate_messages_tokens_rough(compressed)
    _ensure_compressed_keeps_last_assistant_reply(original, compressed)
    texts = [m.get("content") for m in compressed if m.get("role") == "assistant"]
    if rough_out < rough_in:
        assert estimate_messages_tokens_rough(compressed) <= rough_in
    if "Part 1 analysis." in texts:
        assert [m.get("role") for m in compressed][1:4] == ["assistant", "tool", "assistant"]
    fits_alone = rough_out + estimate_messages_tokens_rough([{**final, "_db_persisted": True}]) <= rough_in  # as placed
    if final_kept or fits_alone or rough_out >= rough_in:
        assert texts.count("Part 2 conclusion.") == 1, (texts, rough_in, rough_out)
    else:
        assert texts == []
    assert not any(a.get("role") == b.get("role") == "assistant" for a, b in itertools.pairwise(compressed))


def _tool_chain(*call_ids: str) -> list[dict]:
    rows: list[dict] = []
    for call_id in call_ids:
        rows += [{"role": "assistant", "content": None, "tool_calls": [
                     {"id": call_id, "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                 {"role": "tool", "content": "ok", "tool_call_id": call_id}]
    return rows


_CHAINS = {
    "unique_ids": (("call_1", "call_2"), "strict role alternation"),
    "constant_ids": (("call_0", "call_0", "call_0"), "reuse tool-call ids"),
    "composite_ids": (("call_0|fc_1", "call_0|fc_2", "call_0|fc_3"), "reuse tool-call ids"),
}


@_PURE
@given(chain=st.sampled_from(sorted(_CHAINS)), turns=st.integers(0, 4))
def test_a_reply_with_no_legal_slot_is_skipped_and_logged(chain, turns):
    """Mid-turn compaction kept the current tool chain but folded the new user turn: the only slot is next to a
    call row, or the reused ids cannot locate it. The reply is not reinserted (no assistant;assistant, nothing
    inside the chain) and the skip is logged with its reason."""
    ids, reason = _CHAINS[chain]
    history = [m for i in range(turns) for m in ({"role": "user", "content": f"q{i}"},
                                                 {"role": "assistant", "content": f"a{i}"})]
    original = [*history, {"role": "user", "content": "Go deeper."}, {"role": "assistant", "content": _REPLY},
                {"role": "user", "content": _FOLLOWER}, *_tool_chain(*ids)]
    compressed = [{"role": "user", "content": SUMMARY_PREFIX + " earlier turns."}, *_tool_chain(*ids)]
    before = json.dumps(compressed)
    with _records() as records:
        assert _ensure_compressed_keeps_last_assistant_reply(original, compressed, session_id="w3") is None
    assert json.dumps(compressed) == before
    assert any("not reinserting" in r.getMessage() and reason in r.getMessage() and r.levelno == logging.WARNING
               for r in records), [r.getMessage() for r in records]


# -- reply anchor end to end: real _compress_context on a real store ------------------------------------------------


class _FoldEngine(ContextEngine):
    """A plugin engine (the boundary the commit-time anchor exists for): ``compress`` returns the scripted fold."""

    def __init__(self, fold: list[dict], threshold_tokens: int | None = None) -> None:
        self.fold, self.threshold_tokens, self.context_length = fold, threshold_tokens, 200_000
        self.compression_count = self.last_prompt_tokens = self.last_completion_tokens = 0

    @property
    def name(self) -> str:
        return "w3-fold"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        return None

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return False

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        return [dict(m) for m in self.fold]


def _count_text(rows: list[dict], text: str) -> int:
    return sum(1 for m in rows if m.get("role") == "assistant" and str(m.get("content") or "").strip() == text.strip())


def _tool_ids(rows: list[dict]) -> list[str]:
    return [m["tool_call_id"] for m in rows if m.get("role") == "tool"]


def _report_round(text: str = "Reading the report.", size: int = 9000) -> list[dict]:
    call, report = _tool_chain("previous")
    call["content"], report["content"] = text, "x" * size
    return [call, report]


@dataclass
class _Cell:
    """One compaction shape: rows seeded before the reply, the typed follower, rows after it, and the fold."""

    tail: list[Any] = field(default_factory=list)
    follower: str | None = _FOLLOWER
    after: list[dict] = field(default_factory=list)
    fold: Any = None  # list, or a callable of the live messages
    threshold: int | None = None
    setup: Any = None  # callable(agent)
    persist_follower: bool = False  # the follower (and rows after it) already committed, as mid-turn
    prompt: str = "sys"  # the request overhead the commit priced (read back after setup)
    schemas: Any = None


_OVERHEADS = ("system", "tools", "hud", "none", "unknown-trigger", "no-room")


def _headroom_setup(overhead: str) -> Any:
    def setup(agent: Any) -> None:
        agent._cached_system_prompt = "p" * 16000 if overhead == "system" else "sys"
        agent.tools = [{"type": "function", "function": {
            "name": "f", "description": "d" * 16000 if overhead == "tools" else "read"}}]
        if overhead == "hud":  # a HUD turn adds a direct definition without changing the session's tool list
            agent._turn_surface_tools = ({"type": "function", "function": {
                "name": "computer_use", "description": "d" * 16000}},)
    return setup


def _headroom_cell(variant: str) -> _Cell:
    overhead, mid = variant.split("/")
    current = _tool_chain("current") if mid == "mid-turn" else []
    return _Cell(
        tail=[("user", "q" * 40000), *_report_round(size=60000 if overhead == "unknown-trigger" else 9000)],
        after=current, persist_follower=True, setup=_headroom_setup(overhead),
        threshold={"unknown-trigger": None, "no-room": 100}.get(overhead, 5500),
        fold=lambda messages: [{"role": "user", "content": _PLUGIN_SUMMARY},
                               *({**m, "_compaction_tail": True} for m in messages[-len(current) - 1:])])


def _cell(family: str, variant: str) -> _Cell:
    summary = {"role": "user", "content": _PLUGIN_SUMMARY}
    handoff = {"role": "user", "content": SUMMARY_PREFIX + "Report"}
    lead = {"role": "assistant", "content": "Part 1 of the delivered answer before checking the file.",
            "tool_calls": [{"id": "c_lead", "type": "function", "function": {"name": "read", "arguments": "{}"}}]}
    multi_tail = {
        "kept_later_round": [*_tool_chain("c_mid"), {"role": "assistant", "content": _REPLY}],
        "kept_only_final_text": [{"role": "assistant", "content": _REPLY}], "dropped_entire_reply": []}
    request = "Summarize the report. " + "r" * 400
    idle = {"tool-round": (False, True), "old-turn-and-tool-round": (True, True), "old-turn": (True, False)}
    builders = {
        "dropped": lambda: _Cell(fold=[summary, {"role": "user", "content": _FOLLOWER}], setup=(
            (lambda agent: setattr(agent._todo_store, "_items", [
                {"id": "t1", "content": "inspect image", "status": "pending"}])) if variant == "todo" else None)),
        "tool_chain": lambda: _Cell(after=_tool_chain(*_CHAINS[variant][0]), fold=[
            {"role": "user", "content": SUMMARY_PREFIX + " earlier turns."}, *_tool_chain(*_CHAINS[variant][0])]),
        "older_at_slot": lambda: _Cell(tail=[("user", "ok"), ("assistant", "noted"), ("user", "ok")], follower="ok",
                                       fold=[summary, {"role": "assistant", "content": "noted"},
                                             {"role": "user", "content": "ok"}]),
        "multi_row": lambda: _Cell(
            tail=[("user", "Inspect the file and summarize."), lead,
                  {"role": "tool", "content": "file snippet", "tool_call_id": "c_lead"}, *_tool_chain("c_mid")],
            fold=[summary, *({**m, "_compaction_tail": True} for m in [
                *multi_tail[variant], {"role": "user", "content": _FOLLOWER}])] if multi_tail[variant]
            else [summary, {"role": "user", "content": _FOLLOWER}]),
        "summary_only": lambda: _Cell(tail=[("user", "q" * 40000), *_report_round()], fold=[handoff], threshold=5500,
                                      follower=_FOLLOWER + ("r" * 16000 if variant == "large" else "")),
        "idle": lambda: _Cell(tail=[*([("user", "o" * 40000), ("assistant", "Old answer.")] if idle[variant][0] else []),
                                    ("user", request), *(_report_round() if idle[variant][1] else [])],
                              follower=None, fold=[handoff], threshold=5500),
        "headroom": lambda: _headroom_cell(variant),
    }
    return builders[family]()


_E2E_CELLS = [
    ("dropped", "plain"), ("dropped", "todo"), *(("tool_chain", k) for k in sorted(_CHAINS)),
    ("older_at_slot", "-"), *(("multi_row", k) for k in ("kept_later_round", "kept_only_final_text",
                                                        "dropped_entire_reply")),
    ("summary_only", "fits"), ("summary_only", "large"),
    *(("idle", k) for k in ("tool-round", "old-turn-and-tool-round", "old-turn")),
    # Each overhead once, mid-turn and preflight alternating (both reach every branch of the replay floor).
    *(("headroom", f"{o}/{('mid-turn', 'preflight')[i % 2]}") for i, o in enumerate(_OVERHEADS)),
]


def _run_cell(srv: FakeLLMServer, store: Any, cell: _Cell, bulk: int) -> tuple[list, Any]:
    from agent.compaction.conversation_compression import CompressionCommitFence
    from persistence.conversation.messages import ConversationRequest
    from tests.fixtures.storage_read import conversation
    from agent.turn_surface_tools import request_tools
    from tests.fixtures.storage_seed import seed_messages, seed_session

    seed_session(store, _SID, "cli")
    rows = [("user", "Audit the auth module."), ("assistant", "Short ack."), ("user", "Go deeper, full report.")]
    for i in range(bulk):
        rows += [("user", f"bulk q {i} " + "q" * 80), ("assistant", f"bulk a {i} " + "a" * 80)]
    for row in [*rows, *cell.tail, ("assistant", _REPLY)]:
        seed_messages(store, _SID, row if isinstance(row, dict) else {"role": row[0], "content": row[1]})
    typed = [{"role": "user", "content": cell.follower}, *cell.after] if cell.follower is not None else []
    if cell.persist_follower:
        seed_messages(store, _SID, *typed)
    messages = conversation(store, _SID, ConversationRequest(include_row_ids=True))
    if not cell.persist_follower:
        messages += typed
    agent_cm = _agent(srv, store)
    agent = agent_cm.__enter__()
    agent.context_compressor = _FoldEngine(cell.fold(messages) if callable(cell.fold) else cell.fold, cell.threshold)
    agent._cached_system_prompt, agent.tools = "sys", []
    if cell.setup is not None:
        cell.setup(agent)
    cell.prompt, cell.schemas = agent._cached_system_prompt, request_tools(agent, agent.tools)
    agent._persist_user_message_idx = len(messages) - 1 - (0 if cell.persist_follower else len(cell.after))
    try:
        out, _ = agent._compress_context(messages, "sys", approx_tokens=120_000,
                                         commit_fence=CompressionCommitFence())
    finally:
        agent_cm.__exit__(None, None, None)
    return out, cell


def _views(store: Any) -> tuple[list[dict], list[dict]]:
    from persistence.conversation.messages import ConversationRequest, TranscriptView
    from tests.fixtures.storage_read import conversation

    return conversation(store, _SID), conversation(store, _SID, ConversationRequest(
        view=TranscriptView.DISPLAY, include_lineage=True, include_row_ids=True))


@pytest.mark.parametrize(("family", "variant"), _E2E_CELLS, ids=[f"{f}-{v}" for f, v in _E2E_CELLS])
@_slow(1)
@given(bulk=st.integers(4, 8))
def test_the_just_delivered_reply_stays_active_once_after_the_commit(fake_llm, hermes_home, family, variant, bulk):
    """A plugin engine folded the just-delivered reply away (or kept part of it): after the real commit the
    durable active set and the display projection hold it exactly once, after its request and before the turn
    the loop answers next, with strict alternation and whole tool groups; superseded rows are still archived.
    A reply with no legal slot (current tool chain, reused ids, an older assistant at the slot) is skipped."""
    cell = _cell(family, variant)
    with _store() as store, _records() as records:
        out, cell = _run_cell(fake_llm, store, cell, bulk)
        live, display = _views(store)
    if family in ("dropped", "multi_row", "older_at_slot", "tool_chain"):
        for view in (out, live):
            assert all(a.get("role") != b.get("role") for a, b in itertools.pairwise(view)), [m["role"] for m in view]
        contents = [m.get("content") for m in live]
        assert "Short ack." not in contents and "Go deeper, full report." not in contents  # still archived
        tail_role = "tool" if family == "tool_chain" else "user"
        assert out[-1]["role"] == live[-1]["role"] == tail_role
    _FAMILY_CHECKS.get(family, _check_idle)(cell, variant, out, live, display, records)

def _check_dropped(cell, variant, out, live, display, records):
    assert _count_text(live, _REPLY) == 1 and _count_text(display, _REPLY) == 1
    assert any(str(m.get("content")).startswith(_FOLLOWER) for m in live)


def _check_tool_chain(cell, variant, out, live, display, records):
    ids, reason = _CHAINS[variant]
    assert _count_text(live, _REPLY) == 0
    assert all(m.get("tool_calls") for m in live if m["role"] == "assistant")
    assert len([m for m in live if m.get("tool_calls")]) == len(ids)
    assert any("not reinserting" in r.getMessage() and reason in r.getMessage() for r in records)


def _check_older_at_slot(cell, variant, out, live, display, records):
    contents = [m.get("content") for m in live]
    assert _count_text(live, _REPLY) == 0
    assert contents.index("noted") < len(contents) - 1 == contents.index("ok")


def _check_multi_row(cell, variant, out, live, display, records):
    lead_text = "Part 1 of the delivered answer before checking the file."
    assert (_count_text(live, lead_text), _count_text(live, _REPLY)) == (1, 1)
    assert (_count_text(display, lead_text), _count_text(display, _REPLY)) == (1, 1)


def _check_summary_only(cell, variant, out, live, display, records):
    from agent.model_metadata import estimate_request_tokens_rough

    request = cell.follower
    for rows in (out, live):
        assert estimate_request_tokens_rough(rows, system_prompt="sys", tools=[]) < 5500
        assert rows[-1]["content"] == request and rows[-2]["content"].strip() == _REPLY.strip()
        assert _tool_ids(rows) == ([] if variant == "large" else ["previous"])
    assert _tool_ids(display) == ["previous"] and _count_text(display, _REPLY) == 1
    assert [m.get("content") for m in display].count(request) == 1


def _check_headroom(cell, variant, out, live, display, records):  # #173645: restored rounds fit half the room
    from agent.model_metadata import estimate_request_tokens_rough

    overhead, mid = variant.split("/")
    active = ["current"] if mid == "mid-turn" else []
    for rows in (out, live):
        assert estimate_request_tokens_rough(rows, system_prompt=cell.prompt, tools=cell.schemas) < 5500
        assert _tool_ids(rows) == (["previous"] if overhead == "none" else []) + active
        assert _count_text(rows, _REPLY) == 1  # the closing answer stays even with no room left
    assert _tool_ids(display) == ["previous", *active]


def _check_idle(cell, variant, out, live, display, records):  # idle /compress: ends on the finished reply itself
    request = "Summarize the report. " + "r" * 400
    for rows in (out, live):
        contents = [m.get("content") for m in rows]
        assert contents.count(request) == 1 and _count_text(rows, _REPLY) == 1
        assert rows[-1]["content"].strip() == _REPLY.strip()
        assert all(m["role"] != "tool" for m in rows[:contents.index(request)])


_FAMILY_CHECKS = {"dropped": _check_dropped, "tool_chain": _check_tool_chain, "older_at_slot": _check_older_at_slot,
                  "multi_row": _check_multi_row, "summary_only": _check_summary_only, "headroom": _check_headroom}

# -- the per-turn compression budget re-arms only on provider-proven headroom ---------------------------------------

_SUMMARY_MARK = "summarization agent creating a context checkpoint"
_HIGH, _LOW = 100_000, 20_000  # around the 96K trigger of a 128K window
_USAGE = {  # the prompt tokens a main response reports: (right after a compaction, otherwise)
    "cleared_stays_low": (_LOW, _LOW), "stays_high": (_HIGH, _HIGH), "cleared_then_high": (_LOW, _HIGH),
    "fallback_then_high": (_HIGH, _HIGH),
}
_EXPECT_MORE_THAN_ONE = {"cleared_then_high", "fallback_then_high"}


def _summaries(*servers: FakeLLMServer) -> int:
    return sum(_SUMMARY_MARK in json.dumps(body.get("messages")).lower()
               for srv in servers for body in srv.aux_requests())


@_slow(1)
@given(pattern=st.sampled_from(sorted(_USAGE)), rounds=st.integers(3, 4))
@example(pattern="fallback_then_high", rounds=3)
@example(pattern="cleared_then_high", rounds=3)
@example(pattern="stays_high", rounds=3)
@example(pattern="cleared_stays_low", rounds=3)
def test_compression_budget_rearms_only_after_provider_proven_headroom_or_a_fallback_restart(
        fake_llm, w3_second, hermes_home, pattern, rounds):
    """``compression.max_attempts: 1`` over a turn of tool rounds. Usage under the trigger right after the
    compaction proves it worked and re-arms the budget (a later spike compacts again); usage that stays over
    keeps the cap; usage that stays under needs no second pass. A primary that answers with a malformed response
    hands the turn to the fallback, whose restart starts a fresh budget: its over-trigger usage compacts again."""
    fake_llm.reset()
    w3_second.reset()
    after, otherwise = _USAGE[pattern]
    seen = {"summaries": 0}

    def usage(body: dict) -> int:
        if not body.get("tools"):  # a side task (the summariser): not a main reading
            return 1_000
        now = _summaries(fake_llm, w3_second)
        fresh, seen["summaries"] = now > seen["summaries"], now
        return _HIGH if now == 0 else after if fresh else otherwise  # over the trigger until the first pass

    def turn(srv: FakeLLMServer, offset: int) -> Any:
        def respond(_record: dict) -> Any:
            index = len(srv.main_requests()) - 1 - offset
            return ToolCall("todo", {}) if index < rounds else Text("done")
        return respond

    def primary(record: dict) -> Any:
        if pattern == "fallback_then_high" and len(fake_llm.main_requests()) > 1:  # after the first compaction
            return Raw(body="data: [DONE]\n\n", content_type="text/event-stream")
        return turn(fake_llm, 0)(record)

    fake_llm.reset(script=primary, prompt_tokens_fn=usage)
    w3_second.reset(script=turn(w3_second, 0), prompt_tokens_fn=usage)
    _config(hermes_home, _main_config(fake_llm, 128_000, 0.75) | {"compression": {"threshold": 0.75, "max_attempts": 1}})
    history = [{"role": ("user", "assistant")[i % 2], "content": f"record {i} " + "x" * 13_500} for i in range(30)]
    fallback = {"provider": "custom", "model": MODEL_ID, "base_url": w3_second.base_url, "api_key": "sk-fb"}
    with _agent(fake_llm, enabled_toolsets=["todo"], max_iterations=rounds + 4, fallback_model=fallback) as agent:
        agent.context_compressor.prepared_compaction = None  # summaries inline: one request per compaction
        result = agent.run_conversation("continue", conversation_history=history)
        assert agent.max_compression_attempts == 1
    summaries = _summaries(fake_llm, w3_second)
    event(f"{pattern} summaries={summaries}")
    assert result.get("completed") is True and result.get("final_response") == "done", result.get("final_response")
    if pattern == "fallback_then_high":
        assert w3_second.main_requests() and _summaries(fake_llm) == 1, "no compaction before the fallback took over"
    if pattern in _EXPECT_MORE_THAN_ONE:
        assert summaries >= 2, summaries
    else:
        assert summaries == 1, summaries
