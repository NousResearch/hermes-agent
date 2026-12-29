"""Phase 2 follow-ups: the agent's typed ``CompactionConfig``, the attempt latches on ``CompactionTurnState``, the
route-credential role ``adopt_main_credential`` reads, and the outcome a closing ``/compress`` edge carries.

* ``AIAgent.compaction_config`` is derived from the flag attributes on every read: whatever a live reload,
  ``/model`` or a test writes to one flag, the next read of the typed config (and of every reader that goes
  through ``compaction_config_of``) reports it, and a refused value keeps only that field's default.
* The attempt latches (``_last_compaction_in_place`` ...) the facade and the gateway read by attribute are stored
  on the agent's ``CompactionTurnState``, and the flush-baseline verdict reads them the same way for an
  ``AIAgent`` and for a bare host.
* ``adopt_main_credential`` adopts exactly what the old attribute probes adopted, for any partial host.
* The closing ``status.update`` of a manual ``/compress`` names its outcome, ``failed`` exactly for an error.

Zero mocks: real classes (``AIAgent`` built without ``__init__``, the real mixins and display helpers),
plain namespaces as partial hosts.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

from hypothesis import given, settings, strategies as st

from agent.compaction.config import CODEX_APP_SERVER_AUTO_MODES, MAX_COMPRESSION_ATTEMPTS_CAP, CompactionConfig
from agent.compaction.facts import ERROR_OUTCOME_KINDS, OUTCOME_KINDS, CompactionOutcome
from agent.compaction.host_views import assemble_compaction_config, compaction_config_of
from agent.compaction.modes.native import apply_live_compaction_settings
from agent.compaction.summary import SummaryDispatchMixin
from agent.compaction.transcript_anchors import conversation_history_after_compression
from agent.compaction.turn.admission import compaction_config as admission_config
from agent.compaction.turn_state import CompactionTurnState
from agent.compaction.turn_state_access import turn_state_of
from agent.compaction.ui.display import manual_compaction_done_status, manual_compress_outcome
from hermes_cli.route_identity import normalize_route_base_url
from run_agent import AIAgent
from tui_gateway.contracts.events import StatusUpdatePayload

_SETTINGS = settings(max_examples=60, deadline=None)

# CompactionConfig field -> the agent attribute agent_init installs it on.
_ATTRIBUTE = {
    "compression_enabled": "compression_enabled",
    "compression_in_place": "compression_in_place",
    "compression_checkpoint_required": "compression_checkpoint_required",
    "max_compression_attempts": "max_compression_attempts",
    "compression_idle_compact_after_seconds": "compression_idle_compact_after_seconds",
    "codex_responses_native_compaction": "codex_responses_native_compaction",
    "codex_responses_compact_threshold": "codex_responses_compact_threshold",
    "codex_app_server_auto_compaction": "codex_app_server_auto_compaction",
    "compression_lock_refresh_interval": "_compression_lock_refresh_interval",
    "compression_activity_heartbeat_interval": "_compression_activity_heartbeat_interval",
    "aux_compression_context_length_config": "_aux_compression_context_length_config",
    "config_context_length": "_config_context_length",
    "persist_disabled": "_persist_disabled",
    "memory_enabled": "_memory_enabled",
    "user_profile_enabled": "_user_profile_enabled",
    "delegate_depth": "_delegate_depth",
}

_SECONDS = st.floats(min_value=0.001, max_value=1e6, allow_nan=False, allow_infinity=False)
_WINDOW = st.one_of(st.none(), st.integers(min_value=1, max_value=2_000_000))
# Values the config accepts, per field.
_VALID = {
    "compression_enabled": st.booleans(),
    "compression_in_place": st.booleans(),
    "compression_checkpoint_required": st.booleans(),
    "max_compression_attempts": st.integers(min_value=1, max_value=MAX_COMPRESSION_ATTEMPTS_CAP),
    "compression_idle_compact_after_seconds": st.integers(min_value=0, max_value=86_400),
    "codex_responses_native_compaction": st.one_of(st.booleans(), st.just("auto")),
    "codex_responses_compact_threshold": _WINDOW,
    "codex_app_server_auto_compaction": st.sampled_from(sorted(CODEX_APP_SERVER_AUTO_MODES)),
    "compression_lock_refresh_interval": st.one_of(st.none(), _SECONDS),
    "compression_activity_heartbeat_interval": _SECONDS,
    "aux_compression_context_length_config": _WINDOW,
    "config_context_length": _WINDOW,
    "persist_disabled": st.booleans(),
    "memory_enabled": st.booleans(),
    "user_profile_enabled": st.booleans(),
    "delegate_depth": st.integers(min_value=0, max_value=8),
}
# Values no field accepts.
_INVALID = st.one_of(st.just(-7), st.just("nope"), st.just(float("nan")), st.just([1]), st.just(10**6))


def _bare_agent() -> Any:
    """The real agent class, its flags left to the class defaults (no ``agent_init``, no client)."""
    return object.__new__(AIAgent)


def _accepts(name: str, value: Any) -> bool:
    try:
        CompactionConfig().replace(**{name: value})
    except (TypeError, ValueError):
        return False
    return True


# One flag write, its value valid or not, as reloads and tests make them.
_FLAG_WRITE = st.sampled_from(sorted(_ATTRIBUTE)).flatmap(
    lambda name: st.tuples(st.just(name), st.one_of(_VALID[name], _INVALID)))


# --- AIAgent.compaction_config ----------------------------------------------------------------------------------


@_SETTINGS
@given(writes=st.lists(_FLAG_WRITE, max_size=24))
def test_agent_config_follows_every_flag_write_and_refuses_field_by_field(writes):
    agent = _bare_agent()
    expected = {name: getattr(CompactionConfig(), name) for name in _ATTRIBUTE}
    for name, value in writes:
        setattr(agent, _ATTRIBUTE[name], value)
        if _accepts(name, value):
            expected[name] = value
        else:  # the rejected value is on the agent, but the config keeps the field's default
            expected[name] = getattr(CompactionConfig(), name)
        config = agent.compaction_config
        assert isinstance(config, CompactionConfig)
        assert {n: getattr(config, n) for n in _ATTRIBUTE} == expected
        # One reader: the typed view, the downstream reader and the turn decision agree on every write.
        assert compaction_config_of(agent) == config == admission_config(agent)


@_SETTINGS
@given(values=st.fixed_dictionaries(_VALID))
def test_a_bare_host_gets_the_same_assembly_as_the_agent(values):
    """A gateway or TUI owner without ``compaction_config`` reads the flags it carries just as the agent does."""
    agent, host = _bare_agent(), SimpleNamespace()
    for name, value in values.items():
        setattr(agent, _ATTRIBUTE[name], value)
        setattr(host, _ATTRIBUTE[name], value)
    assert compaction_config_of(host) == assemble_compaction_config(host) == agent.compaction_config
    assert agent.compaction_config == CompactionConfig(**values)


_LIVE_ENABLED = st.one_of(st.booleans(), st.sampled_from(["true", "false", "yes", "0", "1", "maybe"]))


@_SETTINGS
@given(section=st.fixed_dictionaries({}, optional={
    "enabled": _LIVE_ENABLED, "checkpoint_required": _LIVE_ENABLED,
    "codex_responses_native": st.one_of(st.booleans(), st.sampled_from(["auto", "on", "off", "AUTO"])),
    "codex_responses_compact_threshold": st.one_of(st.none(), st.integers(min_value=-5, max_value=500_000)),
}), before=st.fixed_dictionaries(_VALID))
def test_the_live_reload_writer_is_seen_by_the_next_read(section, before):
    """``apply_live_compaction_settings`` (config reload, TUI live reload) rewrites four flags; the typed config
    read right after reports exactly the flags the reload wrote and keeps the rest."""
    agent = _bare_agent()
    for name, value in before.items():
        setattr(agent, _ATTRIBUTE[name], value)
    apply_live_compaction_settings(agent, section)
    config = agent.compaction_config
    assert config.compression_enabled is agent.compression_enabled
    assert config.compression_checkpoint_required is agent.compression_checkpoint_required
    assert config.codex_responses_native_compaction == agent.codex_responses_native_compaction
    assert config.codex_responses_compact_threshold == agent.codex_responses_compact_threshold
    untouched = set(_ATTRIBUTE) - {"compression_enabled", "compression_checkpoint_required",
                                   "codex_responses_native_compaction", "codex_responses_compact_threshold"}
    assert {n: getattr(config, n) for n in untouched} == {n: before[n] for n in untouched}


def test_model_switch_pin_reset_is_seen_by_the_next_read():
    """``/model`` clears the context pin on the agent; the typed config drops it on the same read."""
    agent = _bare_agent()
    agent._config_context_length = 128_000
    assert agent.compaction_config.config_context_length == 128_000
    agent._config_context_length = None
    assert agent.compaction_config.config_context_length is None


# --- the attempt latches on CompactionTurnState ----------------------------------------------------------------

_LATCH = st.sampled_from(["_last_compression_attempt_recorded", "_last_compression_attempt_in_place",
                          "_last_compaction_in_place"])
_LATCH_VALUE = st.sampled_from([True, False, None])


def _baseline_oracle(recorded: Any, in_place: Any, legacy: Any, messages: list, previous: Any) -> Any:
    """The flush baseline as documented: a recorded attempt decides by its boundary (in place = the persisted rows,
    rotated = none, aborted = keep the caller's); with no recorded attempt the whole-turn flag decides."""
    if bool(recorded):
        if in_place is True:
            return list(messages)
        if in_place is False:
            return None
        return previous
    return list(messages) if bool(legacy) else None


@_SETTINGS
@given(writes=st.lists(st.tuples(_LATCH, _LATCH_VALUE), max_size=16),
       messages=st.lists(st.integers(), max_size=4), previous=st.one_of(st.none(), st.just(["kept"])))
def test_agent_latches_live_on_turn_state_and_drive_the_baseline(writes, messages, previous):
    agent, host = _bare_agent(), SimpleNamespace()
    model = {"_last_compression_attempt_recorded": False, "_last_compression_attempt_in_place": None,
             "_last_compaction_in_place": False}
    for name, value in writes:
        setattr(agent, name, value)
        setattr(host, name, value)
        model[name] = value if name == "_last_compression_attempt_in_place" else bool(value)
    state = agent.compaction_state
    if writes:
        assert isinstance(state, CompactionTurnState)
        assert state.last_compression_attempt_recorded is model["_last_compression_attempt_recorded"]
        assert state.last_compression_attempt_in_place is model["_last_compression_attempt_in_place"]
        assert state.last_compaction_in_place is model["_last_compaction_in_place"]
        assert "_last_compaction_in_place" not in vars(agent)  # one store: the turn state
    expected = _baseline_oracle(model["_last_compression_attempt_recorded"],
                                model["_last_compression_attempt_in_place"],
                                model["_last_compaction_in_place"], messages, previous)
    # The real agent and a bare host carrying the same latches get the same baseline.
    assert conversation_history_after_compression(agent, messages, previous) == expected
    assert conversation_history_after_compression(host, messages, previous) == expected


@_SETTINGS
@given(present=st.sets(_LATCH), values=st.lists(_LATCH_VALUE, min_size=3, max_size=3),
       messages=st.lists(st.integers(), max_size=3))
def test_a_partial_host_reads_each_missing_latch_as_its_default(present, values, messages):
    host = SimpleNamespace(**{name: values[i] for i, name in enumerate(sorted(present))})
    expected = _baseline_oracle(vars(host).get("_last_compression_attempt_recorded", False),
                                vars(host).get("_last_compression_attempt_in_place"),
                                vars(host).get("_last_compaction_in_place", False), messages, ["prev"])
    assert conversation_history_after_compression(host, messages, ["prev"]) == expected


@_SETTINGS
@given(writes=st.lists(st.tuples(_LATCH, _LATCH_VALUE), min_size=1, max_size=8))
def test_turn_state_reset_clears_the_latches(writes):
    agent = _bare_agent()
    for name, value in writes:
        setattr(agent, name, value)
    agent.compaction_state.reset()
    assert (agent._last_compression_attempt_recorded, agent._last_compression_attempt_in_place,
            agent._last_compaction_in_place) == (False, None, False)


@given(junk=st.one_of(st.none(), st.integers(), st.text(max_size=4)))
def test_turn_state_of_creates_once_and_replaces_a_non_state(junk):
    host = SimpleNamespace(compaction_state=junk)
    first = turn_state_of(host)
    assert isinstance(first, CompactionTurnState) and turn_state_of(host) is first
    agent = _bare_agent()
    assert turn_state_of(agent) is turn_state_of(agent) is agent.compaction_state


def _counting_compressor():
    from agent.compaction.context_compressor import ContextCompressor

    class Counting(ContextCompressor):
        def prune_tool_results_only(self, messages, current_tokens=None, **_kw):
            self.prune_calls.append(current_tokens)
            return messages, 0

    cc = Counting(model="test/model", config_context_length=200_000, quiet_mode=True)
    cc.prune_calls = []
    cc._session_db, cc._session_id = SimpleNamespace(), "s1"  # the built-in prunes only a session with a row
    return cc


def _clock_event(primary_model: str) -> Any:
    from agent.prompt_cache_clock import CacheEvent, _route_key

    old = _route_key("anthropic", "https://api.anthropic.com", primary_model)
    return CacheEvent(route=old, destination=old, route_class="openai_spec", requested_ttl=None, sent_at=0.0,
                      read_tokens=10, write_tokens=0, tier="5m", confidence="proven", reason="test",
                      guaranteed_until=9e18, estimated_until=9e18, session_id="s1")


def _fallback_agent(primary_model: str) -> Any:
    """A real agent whose turn moved to a fallback route after ``primary_model``'s route answered."""
    agent = _bare_agent()
    agent.provider, agent.base_url, agent.model = "openrouter", "https://openrouter.ai/api/v1", "test/fallback"
    agent.api_mode, agent.session_id, agent.compression_enabled, agent._session_db, agent.tools = (
        "chat_completions", "s1", True, None, [])
    agent.context_compressor = _counting_compressor()
    agent._prompt_cache_clock = _clock_event(primary_model)
    agent._prompt_cache_compression_mark, agent._prompt_cache_clock_restored = 0, True
    return agent


@settings(max_examples=8, deadline=None)
@given(primary=st.sampled_from(["test/primary", "test/other"]), retries=st.integers(min_value=1, max_value=4),
       events=st.integers(min_value=1, max_value=3))
def test_route_offload_prunes_once_per_clock_event(primary, retries, events):
    """Each clock event is offloaded once on a changed route: retries on the same event and route stand down (no
    second estimate or prune), and every new clock event runs the prune again. The check is kept on the turn state."""
    from agent.compaction.stubs import route_change_offload
    from agent.prompt_cache_clock import _display_route

    agent = _fallback_agent(primary)
    messages = [{"role": "user", "content": "hi"}]
    for event in range(events):
        if event:
            agent._prompt_cache_clock = _clock_event(primary)
        for _ in range(retries):
            verdict = route_change_offload(agent, messages=messages, current_turn_user_idx=0,
                                           active_system_prompt="s", effective_task_id="t")
            assert verdict.action == "fallthrough"
        assert len(agent.context_compressor.prune_calls) == event + 1
        checked = agent.compaction_state.route_offload_checked
        assert checked[0] is agent._prompt_cache_clock and checked[1] == _display_route(agent)


# --- adopt_main_credential through the route-credential role ---------------------------------------------------

_KEYS = st.one_of(st.none(), st.just(""), st.sampled_from(["k-old", "k-new", "k-anthropic"]))
_PROVIDERS = st.one_of(st.none(), st.sampled_from(["", "anthropic", "Anthropic ", "openrouter"]))
_URLS = st.one_of(st.none(), st.sampled_from(["", "https://api.anthropic.com", "https://api.anthropic.com/",
                                              "https://openrouter.ai/api/v1"]))
_HOST_FIELDS = st.fixed_dictionaries({}, optional={
    "api_mode": st.sampled_from(["anthropic_messages", "chat_completions", "codex_responses"]),
    "api_key": _KEYS, "_anthropic_api_key": _KEYS, "provider": _PROVIDERS, "base_url": _URLS,
})


def _old_adoption(compressor_key, provider, base_url, host) -> Any:
    """What the attribute probes adopted before the role existed (the behaviour this change must keep)."""
    anthropic = getattr(host, "api_mode", None) == "anthropic_messages"
    live = getattr(host, "_anthropic_api_key" if anthropic else "api_key", None) or getattr(host, "api_key", None)
    if not live or live == compressor_key:
        return compressor_key
    same = str(provider or "").strip().lower() == str(getattr(host, "provider", "") or "").strip().lower()
    if same and normalize_route_base_url(base_url) == normalize_route_base_url(getattr(host, "base_url", "")):
        return live
    return compressor_key


@_SETTINGS
@given(fields=_HOST_FIELDS, key=_KEYS, provider=_PROVIDERS, base_url=_URLS)
def test_adopt_main_credential_matches_the_old_probes_for_any_partial_host(fields, key, provider, base_url):
    host = SimpleNamespace(**fields)
    compressor = SimpleNamespace(api_key=key, provider=provider, base_url=base_url)
    expected = _old_adoption(key, provider, base_url, host)
    SummaryDispatchMixin.adopt_main_credential(compressor, host)
    assert compressor.api_key == expected


_ROUTES = st.sampled_from([("anthropic", "https://api.anthropic.com"), ("openrouter", "https://openrouter.ai/api/v1")])


@_SETTINGS
@given(route=_ROUTES, api_mode=st.sampled_from(["anthropic_messages", "chat_completions"]), held=_KEYS,
       api_key=_KEYS, anthropic_key=_KEYS)
def test_a_same_route_host_hands_over_the_key_its_wire_sends(route, api_mode, held, api_key, anthropic_key):
    """On the compressor's own route the copy follows the key the host sends now: the Anthropic key on the native
    Anthropic wire when it holds one, else its ``api_key``."""
    provider, base_url = route
    host = SimpleNamespace(api_mode=api_mode, api_key=api_key, _anthropic_api_key=anthropic_key, provider=provider,
                           base_url=base_url + "/")
    compressor = SimpleNamespace(api_key=held, provider=provider.upper(), base_url=base_url)
    sent = (anthropic_key if api_mode == "anthropic_messages" else None) or api_key
    SummaryDispatchMixin.adopt_main_credential(compressor, host)
    assert compressor.api_key == (sent or held)


@given(key=_KEYS)
def test_a_host_without_route_fields_adopts_nothing(key):
    compressor = SimpleNamespace(api_key=key, provider="anthropic", base_url="https://api.anthropic.com")
    SummaryDispatchMixin.adopt_main_credential(compressor, SimpleNamespace())
    assert compressor.api_key == key


# --- the closing /compress edge names its outcome ---------------------------------------------------------------


@_SETTINGS
@given(kind=st.sampled_from(sorted(OUTCOME_KINDS)), ts=st.floats(min_value=0, max_value=4e9))
def test_the_closing_edge_says_failed_exactly_for_an_error(kind, ts):
    outcome = CompactionOutcome.of(kind, reason="r")
    wire = manual_compaction_done_status(outcome, timestamp=ts)
    StatusUpdatePayload.model_validate(wire)
    assert wire["kind"] == "compacted"
    assert (wire["outcome"] == "failed") is (kind in ERROR_OUTCOME_KINDS)
    assert wire["outcome"] == outcome.event_kind


@given(extra=st.fixed_dictionaries({}, optional={"aborted": st.booleans(), "noop": st.booleans()}))
def test_a_rolled_back_save_closes_as_failed(extra):
    """A host whose save rolled back (``commit_failed``) closes as a failure, whatever else its summary says."""
    outcome = manual_compress_outcome({**extra, "commit_failed": True})
    assert manual_compaction_done_status(outcome, timestamp=time.time())["outcome"] == "failed"
