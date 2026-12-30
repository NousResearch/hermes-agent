"""v5 efficiency metrics: per-turn cost, wasted tokens, tool output truncation, tool overhead and
prompt-cache breaks."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import lifecycle
from hermes_cli.observability import relay_shared_metrics
from hermes_cli.observability import shared_metrics_contract as contract
from hermes_cli.observability import shared_metrics_efficiency as eff
from hermes_cli.observability.shared_metrics_model import record_model_friction
from tests.hermes_cli.test_relay_shared_metrics_runtime import (
    _stored_values,
    direct_runtime,
)


def _flush() -> None:
    relay_shared_metrics._get_runtime(retry_failed=True).relay.subscribers.flush()


def _rows(tmp_path, metric):
    _flush()
    return sorted((tuple(sorted(d.items())), v) for d, v in _stored_values(tmp_path, metric))


def _usage(total, cache_read=0):
    return {"input_tokens": total // 2, "output_tokens": total - total // 2, "cache_read_tokens": cache_read,
            "total_tokens": total}


def _prompt_usage(prompt_total, cache_read, cache_write=0, output=100):
    return {
        "input_tokens": prompt_total - cache_read - cache_write, "output_tokens": output,
        "cache_read_tokens": cache_read, "cache_write_tokens": cache_write,
        "total_tokens": prompt_total + output,
    }


def _hook_summary(provider, api_mode, raw):
    """The real post_api_request usage summary for one provider/wire (validity flags included)."""
    from agent.api_request_hooks import ApiRequestHooksMixin

    return ApiRequestHooksMixin._usage_summary_for_api_request_hook(
        SimpleNamespace(provider=provider, api_mode=api_mode), SimpleNamespace(usage=raw))


def _turn(session_id, task_id, result, *, calls=(), tools=(), model="model-a", **start):
    """One user turn: ``calls`` are the usages of its primary calls, ``tools`` the tools it ran."""
    base = {"session_id": session_id, "task_id": task_id, "provider": "openrouter", "model": model}
    lifecycle.invoke_hook("pre_llm_call", **base, platform="cli", **start)
    for i, usage in enumerate(calls or [None]):
        request = {**base, "api_request_id": f"{task_id}-r{i}"}
        lifecycle.invoke_hook("pre_api_request", **request)
        lifecycle.invoke_hook("post_api_request", **request, usage=usage)
    for i, (tool, toolset) in enumerate(tools):
        call = {**base, "tool_call_id": f"{task_id}-c{i}", "tool_name": tool, "toolset": toolset}
        lifecycle.invoke_hook("pre_tool_call", **call, args={})
        lifecycle.invoke_hook("post_tool_call", **call, args={}, result="ok", status="ok")
    if result is not None:
        relay_shared_metrics.finish_task_run(session_id=session_id, task_id=task_id, platform="cli", result=result)


def _agent(session_id="s1", model="model-a", tools=None):
    tools = tools if tools is not None else [
        {"type": "function", "function": {"name": name, "description": "d" * 400, "parameters": {"type": "object"}}}
        for name in ("read_file", "terminal", "acme_private_tool")
    ]
    return SimpleNamespace(provider="openrouter", model=model, session_id=session_id, tools=tools,
                           valid_tool_names={t["function"]["name"] for t in tools})


def _dims(**kw):
    return tuple(sorted(kw.items()))


ROUTE = {"model": "model-a", "provider": "openrouter"}


def test_task_cost_is_one_row_per_user_turn_with_its_tokens_and_work(direct_runtime, tmp_path):
    """Tokens sum over the turn's primary calls; a session-close abort, a delegated child and an
    internal fork sharing the session id are not user turns."""
    _turn("s1", "t1", {"completed": True}, calls=[_usage(1500), _usage(900)],
          tools=[("terminal", "terminal")] * 3)
    _turn("s1", "t2", {"interrupted": True, "turn_exit_reason": "interrupted_by_user"}, calls=[_usage(60_000)])
    _turn("s1", "t3", {"failed": True, "turn_exit_reason": "failed"}, calls=[None])
    _turn("s1", "t4", None, calls=[_usage(10)])  # still running at close
    lifecycle.finalize_session(session_id="s1")
    _turn("child", "t1", {"completed": True}, calls=[_usage(10)], parent_session_id="s1")
    lifecycle.finalize_session(session_id="child")

    common = dict(ROUTE)
    assert _rows(tmp_path, "hermes.task_cost.count") == sorted([
        (_dims(**common, api_calls_bucket="2", outcome="completed", tokens_bucket="2k_to_10k",
               tool_calls_bucket="3_to_5"), 1),
        (_dims(**common, api_calls_bucket="1", outcome="interrupted", tokens_bucket="50k_to_200k",
               tool_calls_bucket="0"), 1),
        (_dims(**common, api_calls_bucket="1", outcome="failed", tokens_bucket="unknown",
               tool_calls_bucket="0"), 1),
    ])
    # The interrupt threw its tokens away.
    assert _rows(tmp_path, "hermes.wasted_tokens.count") == [
        (_dims(**common, reason="interrupt", tokens_bucket="50k_to_200k"), 1)]


def test_undo_and_retry_count_the_tokens_of_the_turns_they_discard(direct_runtime, tmp_path):
    """/undo 2 discards two turns; an interrupted turn then undone was wasted once; a session this
    process never saw still counts, tokens unknown."""
    _turn("s1", "t1", {"completed": True}, calls=[_usage(1_000)])
    _turn("s1", "t2", {"completed": True}, calls=[_usage(20_000)])
    _turn("s1", "t3", {"completed": True}, calls=[_usage(300_000)])
    record_model_friction("undo", session_id="s1", provider="openrouter", model="model-a", turns=2)
    _turn("s1", "t4", {"interrupted": True, "turn_exit_reason": "interrupted_by_user"}, calls=[_usage(5_000)])
    record_model_friction("undo", session_id="s1", provider="openrouter", model="model-a")
    record_model_friction("retry", session_id="s1", provider="openrouter", model="model-a")
    record_model_friction("retry", session_id="gone", provider="openrouter", model="model-a")

    assert _rows(tmp_path, "hermes.wasted_tokens.count") == sorted([
        (_dims(**ROUTE, reason="undo", tokens_bucket="200k_to_1m"), 1),
        (_dims(**ROUTE, reason="undo", tokens_bucket="10k_to_50k"), 1),
        (_dims(**ROUTE, reason="interrupt", tokens_bucket="2k_to_10k"), 1),
        (_dims(**ROUTE, reason="retry", tokens_bucket="lt_2k"), 1),
        (_dims(**ROUTE, reason="retry", tokens_bucket="unknown"), 1),
    ])


def test_tool_output_truncation_is_judged_after_the_turn_budget(direct_runtime, tmp_path):
    from tools.results import enforce_turn_budget, maybe_persist_tool_result
    from tools.results import BudgetConfig

    agent = _agent()
    budget = BudgetConfig(default_result_size=5_000, turn_budget=12_000, preview_size=100)
    from tools.results import truncate_head_tail

    cut = json.dumps({"output": truncate_head_tail("e" * 300_000, 3_000), "exit_code": 0})
    results = [("read_file", "a" * 200), ("terminal", "b" * 80_000), ("mcp_acme_query", "c" * 9_000),
               ("read_file", "d" * 4_900), ("execute_code", cut)]
    batch = []
    for i, (name, raw) in enumerate(results):
        kept = maybe_persist_tool_result(raw, name, f"c{i}", env=None, config=budget)
        eff.note_tool_result(agent, name, f"c{i}", raw, kept)
        batch.append({"role": "tool", "tool_call_id": f"c{i}", "content": kept})
    before = [m["content"] for m in batch]
    enforce_turn_budget(batch, env=None, config=budget)
    eff.record_tool_batch(agent, batch, before)
    assert not getattr(agent, "_shared_metrics_tool_outputs", None)

    rows = _rows(tmp_path, "hermes.tool_output_truncation.count")
    assert "acme" not in json.dumps(rows)
    got = {(dict(d)["tool"], dict(d)["original_size_bucket"], dict(d)["truncated"]) for d, _ in rows}
    assert ("read_file", "lt_1k", "no") in got
    assert ("terminal", "50k_to_100k", "yes") in got
    assert ("mcp", "1k_to_10k", "yes") in got
    assert ("execute_code", "100k_to_500k", "yes") in got  # cut inside the tool: its original size
    assert sum(v for _, v in rows) == 5


def test_tool_overhead_and_unused_toolsets_report_once_per_conversation(direct_runtime, tmp_path, monkeypatch):
    toolsets = {"read_file": "file", "terminal": "terminal", "acme_private_tool": "acme-private"}
    monkeypatch.setattr("tools.schemas.get_toolset_for_tool", toolsets.get)
    agent = _agent()
    _turn("s1", "t1", None, calls=[_usage(100)])
    eff.observe_request_tools(agent, agent.tools)
    eff.observe_request_tools(agent, agent.tools)  # same array: latched, no recount
    _turn("s1", "t1", {"completed": True}, tools=[("terminal", "terminal")])
    lifecycle.finalize_session(session_id="s1")

    overhead = _rows(tmp_path, "hermes.tool_overhead.count")
    assert [dict(d) for d, _ in overhead] == [{
        "enabled_tool_count_bucket": "3_to_5", "execution_surface": "cli", "tool_schema_tokens_bucket": "lt_2k"}]
    assert _rows(tmp_path, "hermes.tool_enabled_unused.count") == sorted([
        (_dims(toolset="custom", used="no"), 1), (_dims(toolset="file", used="no"), 1),
        (_dims(toolset="terminal", used="yes"), 1)])
    assert "acme" not in json.dumps(_stored_values(tmp_path, "hermes.tool_enabled_unused.count"))


def test_several_known_causes_before_one_cold_read_are_one_break(direct_runtime, tmp_path):
    agent = _agent()
    _turn("s1", "t1", {"completed": True}, calls=[_usage(9_000, cache_read=8_000)])
    eff.record_cache_break(agent, "compression")
    eff.record_cache_break(agent, "compression")
    eff.record_cache_break(agent, "model_switch")
    _turn("s1", "t2", {"completed": True}, calls=[_usage(9_000, cache_read=0)])
    assert _rows(tmp_path, "hermes.cache_break.count") == [(_dims(**ROUTE, cause="compression", prefix_diverged_at="not_measured"), 1)]


def test_cache_breaks_count_known_causes_once_and_unannounced_cold_reads_as_misses(direct_runtime, tmp_path,
                                                                                  monkeypatch):
    agent = _agent()
    _turn("s1", "t1", {"completed": True}, calls=[_usage(9_000, cache_read=0), _usage(9_000, cache_read=8_000)])
    eff.record_cache_break(agent, "compression")
    _turn("s1", "t2", {"completed": True}, calls=[_usage(9_000, cache_read=0)])  # expected cold read
    _turn("s1", "t3", {"completed": True}, calls=[_usage(9_000, cache_read=8_000), _usage(9_000, cache_read=0)])
    # A different route's first read is cold by nature, not a break.
    _turn("s1", "t4", {"completed": True}, calls=[_usage(9_000, cache_read=0)], model="model-b")
    # Idle past the TTL: expiry.
    _turn("s1", "t5", {"completed": True}, calls=[_usage(9_000, cache_read=8_000)])
    rt = relay_shared_metrics._get_runtime(retry_failed=True)
    rt._sessions["s1"].efficiency.cache_ended_ns -= int(eff.CACHE_TTL_S * 1e9) + 1
    _turn("s1", "t6", {"completed": True}, calls=[_usage(9_000, cache_read=0)])
    # The tool array changing mid-conversation.
    monkeypatch.setattr("tools.schemas.get_toolset_for_tool", lambda name: None)
    eff.observe_request_tools(agent, agent.tools)
    eff.observe_request_tools(agent, agent.tools[:1])
    # Internal forks and persistence-disabled side agents never count.
    eff.record_cache_break(SimpleNamespace(**vars(_agent()), _memory_write_origin="background_review"), "compression")
    eff.record_cache_break(SimpleNamespace(**vars(_agent()), _persist_disabled=True), "compression")

    assert _rows(tmp_path, "hermes.cache_break.count") == sorted([
        (_dims(**ROUTE, cause="compression", prefix_diverged_at="not_measured"), 1),
        (_dims(**ROUTE, cause="provider_reported_miss", prefix_diverged_at="unknown"), 1),
        (_dims(**ROUTE, cause="cache_expired", prefix_diverged_at="unknown"), 1),
        (_dims(**ROUTE, cause="toolset_change", prefix_diverged_at="not_measured"), 1)])


@pytest.mark.usefixtures("direct_runtime")
def test_a_provider_miss_says_whether_hermes_changed_the_prompt_it_resent(tmp_path):
    """Each miss names the first piece of the previous answered request that differs: none when the
    prompt only grew (the provider dropped it), else the piece's kind. No content leaves."""
    agent = _agent()
    system = {"role": "system", "content": "secret-system-text"}
    user = {"role": "user", "content": "secret-user-text"}
    base = {"session_id": "s1", "task_id": "t1", "provider": "openrouter", "model": "model-a"}
    lifecycle.invoke_hook("pre_llm_call", **base, platform="cli")
    requests = [
        ([system, user], 8_000),
        ([system, user, {"role": "assistant", "content": "a"}, user], 0),  # only grew: provider's miss
        ([system, user, {"role": "assistant", "content": "a"}, user], 8_000),
        ([{"role": "system", "content": "rebuilt"}, user], 0),  # Hermes rewrote the system prompt
    ]
    for i, (messages, cache_read) in enumerate(requests):
        eff.observe_request_prefix(agent, {"model": "model-a", "tools": agent.tools, "messages": messages})
        request = {**base, "api_request_id": f"r{i}"}
        lifecycle.invoke_hook("pre_api_request", **request)
        lifecycle.invoke_hook("post_api_request", **request, usage=_usage(9_000, cache_read=cache_read))
    relay_shared_metrics.finish_task_run(session_id="s1", task_id="t1", platform="cli", result={"completed": True})

    assert _rows(tmp_path, "hermes.cache_break.count") == sorted([
        (_dims(**ROUTE, cause="provider_reported_miss", prefix_diverged_at="none"), 1),
        (_dims(**ROUTE, cause="provider_reported_miss", prefix_diverged_at="system"), 1)])
    assert "secret" not in json.dumps(_stored_values(tmp_path, "hermes.cache_break.count"))


@pytest.mark.usefixtures("direct_runtime")
def test_partial_cache_read_shortfall_emits_break_with_divergence(tmp_path):
    """A non-zero read short of the cache coverage the previous reply proved (its read plus
    write tokens) is a break, with prefix_diverged_at naming the piece Hermes changed (or none
    when only the provider dropped it). A repeated deficient read is not a new loss."""
    agent = _agent()
    system = {"role": "system", "content": "system v1"}
    user = {"role": "user", "content": "hello"}
    base = {"session_id": "s1", "task_id": "t1", "provider": "openrouter", "model": "model-a"}
    lifecycle.invoke_hook("pre_llm_call", **base, platform="cli")
    rewritten = [{**system, "content": "system v2"}, user, {"role": "assistant", "content": "a"}]
    grown = rewritten + [{"role": "user", "content": "next"}]
    requests = [
        ([system, user], _prompt_usage(200_000, 180_000)),  # warm read: coverage 180,000
        (rewritten, _prompt_usage(250_000, 17_101)),  # 162,899-token shortfall after a system rewrite
        (grown, _prompt_usage(260_000, 17_101)),  # same deficient read again: no new loss
        (grown, _prompt_usage(300_000, 17_101, cache_write=120_000)),  # a write proves new coverage
        (grown + [{"role": "assistant", "content": "b"}, {"role": "user", "content": "more"}],
         _prompt_usage(280_000, 17_101)),  # grew only: the written coverage is gone
    ]
    for i, (messages, usage) in enumerate(requests):
        eff.observe_request_prefix(agent, {"model": "model-a", "tools": agent.tools, "messages": messages})
        request = {**base, "api_request_id": f"r{i}"}
        lifecycle.invoke_hook("pre_api_request", **request)
        lifecycle.invoke_hook("post_api_request", **request, usage=usage)
    relay_shared_metrics.finish_task_run(session_id="s1", task_id="t1", platform="cli", result={"completed": True})

    assert _rows(tmp_path, "hermes.cache_break.count") == sorted([
        (_dims(**ROUTE, cause="provider_reported_shortfall", prefix_diverged_at="system"), 1),
        (_dims(**ROUTE, cause="provider_reported_shortfall", prefix_diverged_at="none"), 1),
    ])


def test_partial_shortfall_respects_threshold_ttl_route_expected_and_coverage_gate():
    route = dict(ROUTE)
    t0 = 1_000_000_000_000

    def run(first, second, *, gap_s=60, expected=False, route2=None):
        effm = eff.SessionEfficiency()
        effm.observe_cache(route, first, t0 - 1_000_000_000, t0, expected=False)
        return effm.observe_cache(route2 or route, second, t0 + int(gap_s * 1e9), t0 + int(gap_s * 1e9),
                                  expected=expected)

    warm = _prompt_usage(200_000, 180_000)
    partial = _prompt_usage(250_000, 17_101)
    assert run(warm, partial) == "provider_reported_shortfall"
    assert run(warm, partial, expected=True) is None
    assert run(warm, partial, gap_s=eff.CACHE_TTL_S + 1) == "cache_expired"
    assert run(warm, partial, route2={**ROUTE, "model": "model-b"}) is None
    assert run(_prompt_usage(200_000, 0), partial) is None  # no proved cache coverage yet
    # The baseline is the previous reply's proved coverage (read + write), never the prompt total:
    # a write alone is eligible coverage.
    assert run(_prompt_usage(100_000, 0, cache_write=100_000),
               _prompt_usage(100_000, 80_000)) == "provider_reported_shortfall"
    # Strict > max(5,000, 10% of that coverage).
    assert run(_prompt_usage(50_000, 50_000), _prompt_usage(50_000, 45_000)) is None  # 5,000 == floor
    assert run(_prompt_usage(50_000, 50_000), _prompt_usage(50_000, 44_999)) == "provider_reported_shortfall"
    assert run(_prompt_usage(200_000, 200_000), _prompt_usage(200_000, 180_000)) is None  # 20,000 == threshold
    assert run(_prompt_usage(200_000, 200_000),
               _prompt_usage(200_000, 179_999)) == "provider_reported_shortfall"
    # A repeated deficient read (e.g. a permanently unmarked tail) is not a new loss.
    effm = eff.SessionEfficiency()
    effm.observe_cache(route, warm, t0 - 1_000_000_000, t0, expected=False)
    assert effm.observe_cache(route, partial, t0 + 60_000_000_000, t0 + 60_000_000_000,
                              expected=False) == "provider_reported_shortfall"
    assert effm.observe_cache(route, partial, t0 + 120_000_000_000, t0 + 120_000_000_000,
                              expected=False) is None


@pytest.mark.usefixtures("direct_runtime")
def test_partial_shortfall_compares_the_cache_owner_not_just_the_route_label(tmp_path):
    """Two local endpoints share the exported label (custom/custom) and are still two caches:
    switching from one to the other is a route change, not a shortfall on one cache."""
    base = {"session_id": "s1", "task_id": "t1", "provider": "custom"}
    first = {**base, "api_request_id": "r0", "model": "alpha", "base_url": "http://127.0.0.1:11111/v1"}
    second = {**base, "api_request_id": "r1", "model": "beta", "base_url": "http://127.0.0.1:22222/v1"}
    assert contract.model_call_fields(first) == contract.model_call_fields(second) == {"model": "custom",
                                                                                        "provider": "custom"}
    lifecycle.invoke_hook("pre_llm_call", **base, model="alpha", platform="cli")
    lifecycle.invoke_hook("pre_api_request", **first)
    lifecycle.invoke_hook("post_api_request", **first, usage=_prompt_usage(200_000, 180_000))
    lifecycle.invoke_hook("pre_api_request", **second)
    lifecycle.invoke_hook("post_api_request", **second, usage=_prompt_usage(50_000, 17_101))
    relay_shared_metrics.finish_task_run(session_id="s1", task_id="t1", platform="cli", result={"completed": True})

    assert _rows(tmp_path, "hermes.cache_break.count") == []


@pytest.mark.usefixtures("direct_runtime")
def test_partial_shortfall_on_one_owner_survives_a_switch_and_a_return(tmp_path):
    """An unchanged owner still reports its true partial, a switch to another owner reports
    nothing, and once back on the first owner its fresh coverage is the new baseline."""
    base = {"session_id": "s1", "task_id": "t1", "provider": "custom"}
    alpha = {**base, "model": "alpha", "base_url": "http://127.0.0.1:11111/v1"}
    beta = {**base, "model": "beta", "base_url": "http://127.0.0.1:22222/v1"}
    requests = [
        (alpha, _prompt_usage(200_000, 180_000)),  # warm read: alpha coverage 180,000
        (alpha, _prompt_usage(250_000, 17_101)),  # same owner: true partial -> one row
        (beta, _prompt_usage(50_000, 2_000)),  # other owner: a shortfall vs alpha is not one
        (alpha, _prompt_usage(50_000, 100_000)),  # back on alpha: beta's baseline is not alpha's
        (alpha, _prompt_usage(150_000, 17_101)),  # same owner again: alpha's 100,000 coverage lost
    ]
    lifecycle.invoke_hook("pre_llm_call", **base, model="alpha", platform="cli")
    for i, (request, usage) in enumerate(requests):
        request = {**request, "api_request_id": f"r{i}"}
        lifecycle.invoke_hook("pre_api_request", **request)
        lifecycle.invoke_hook("post_api_request", **request, usage=usage)
    relay_shared_metrics.finish_task_run(session_id="s1", task_id="t1", platform="cli", result={"completed": True})

    assert _rows(tmp_path, "hermes.cache_break.count") == sorted([
        (_dims(model="custom", provider="custom", cause="provider_reported_shortfall",
               prefix_diverged_at="unknown"), 2),
    ])


@pytest.mark.parametrize(("provider", "api_mode", "first_raw", "second_raw"), [
    ("anthropic", "anthropic_messages",
     {"input_tokens": 20_000, "output_tokens": 500, "cache_read_input_tokens": 180_000,
      "cache_creation_input_tokens": 0},
     {"input_tokens": 232_899, "output_tokens": 500, "cache_read_input_tokens": 17_101,
      "cache_creation_input_tokens": 0}),
    ("openrouter", "chat_completions",
     {"prompt_tokens": 200_000, "completion_tokens": 500, "prompt_tokens_details": {"cached_tokens": 180_000}},
     {"prompt_tokens": 250_000, "completion_tokens": 500, "prompt_tokens_details": {"cached_tokens": 17_101}}),
    ("openai", "codex_responses",
     {"input_tokens": 200_000, "output_tokens": 500, "input_tokens_details": {"cached_tokens": 180_000}},
     {"input_tokens": 250_000, "output_tokens": 500, "input_tokens_details": {"cached_tokens": 17_101}}),
])
def test_shortfall_baseline_is_wire_independent(provider, api_mode, first_raw, second_raw):
    """input_tokens is uncached on Anthropic and total-inclusive on Chat/Responses; after
    normalize_usage all three wires prove the same 180,000-token coverage and the same shortfall."""
    first = _hook_summary(provider, api_mode, first_raw)
    second = _hook_summary(provider, api_mode, second_raw)
    assert (first["input_tokens"], first["cache_read_tokens"]) == (20_000, 180_000)
    assert (second["input_tokens"], second["cache_read_tokens"]) == (232_899, 17_101)
    effm = eff.SessionEfficiency()
    t0 = 1_000_000_000_000
    effm.observe_cache(ROUTE, first, t0 - 1_000_000_000, t0, expected=False)
    assert effm.observe_cache(ROUTE, second, t0 + 60_000_000_000, t0 + 60_000_000_000,
                              expected=False) == "provider_reported_shortfall"


@pytest.mark.usefixtures("direct_runtime")
def test_minimax_anthropic_read_floor_is_not_a_warm_baseline(tmp_path):
    """The documented MiniMax-M3 Anthropic +128 read floor with uncached input 60k -> 2k is the
    shape of a cache hit, not a shortfall; the real hook summary marks its read counter unreliable
    and the comparison skips it, while a supported provider's partial drop still reports."""
    base = {"session_id": "s1", "task_id": "t1", "provider": "minimax", "model": "MiniMax-M3"}
    lifecycle.invoke_hook("pre_llm_call", **base, platform="cli")
    replies = [
        {"input_tokens": 60_000, "output_tokens": 100, "cache_read_input_tokens": 128,
         "cache_creation_input_tokens": 0},
        {"input_tokens": 2_000, "output_tokens": 100, "cache_read_input_tokens": 128,
         "cache_creation_input_tokens": 0},
    ]
    for i, raw in enumerate(replies):
        request = {**base, "api_request_id": f"r{i}"}
        lifecycle.invoke_hook("pre_api_request", **request)
        lifecycle.invoke_hook("post_api_request", **request,
                              usage=_hook_summary("minimax", "anthropic_messages", raw))
    relay_shared_metrics.finish_task_run(session_id="s1", task_id="t1", platform="cli", result={"completed": True})
    assert _rows(tmp_path, "hermes.cache_break.count") == []

    # Control: the same partial-drop shape on a provider with a reliable read counter reports.
    base = {"session_id": "s2", "task_id": "t1", "provider": "anthropic", "model": "claude-model"}
    lifecycle.invoke_hook("pre_llm_call", **base, platform="cli")
    for i, raw in enumerate([
        {"input_tokens": 20_000, "output_tokens": 100, "cache_read_input_tokens": 180_000,
         "cache_creation_input_tokens": 0},
        {"input_tokens": 232_899, "output_tokens": 100, "cache_read_input_tokens": 17_101,
         "cache_creation_input_tokens": 0},
    ]):
        request = {**base, "api_request_id": f"r{i}"}
        lifecycle.invoke_hook("pre_api_request", **request)
        lifecycle.invoke_hook("post_api_request", **request,
                              usage=_hook_summary("anthropic", "anthropic_messages", raw))
    relay_shared_metrics.finish_task_run(session_id="s2", task_id="t1", platform="cli", result={"completed": True})
    rows = _rows(tmp_path, "hermes.cache_break.count")
    assert len(rows) == 1 and dict(rows[0][0])["cause"] == "provider_reported_shortfall"


def test_usage_validity_flags_for_conflicting_and_absent_counters():
    from agent.usage_pricing import normalize_usage

    zero = normalize_usage({"prompt_tokens": 1_000, "completion_tokens": 5,
                            "prompt_tokens_details": {"cached_tokens": 1_000}},
                           provider="openrouter", api_mode="chat_completions")
    assert zero.prompt_total_consistent and zero.cache_read_reliable and zero.cache_reported
    over = normalize_usage({"prompt_tokens": 1_000, "completion_tokens": 5,
                            "prompt_tokens_details": {"cached_tokens": 900, "cache_write_tokens": 200}},
                           provider="openrouter", api_mode="chat_completions")
    assert not over.prompt_total_consistent  # 900 + 200 cached > 1,000 prompt
    absent = normalize_usage({"completion_tokens": 5}, provider="openrouter", api_mode="chat_completions")
    assert not absent.cache_reported and not absent.prompt_reported
    minimax = normalize_usage({"input_tokens": 60_000, "output_tokens": 5,
                               "cache_read_input_tokens": 128, "cache_creation_input_tokens": 0},
                              provider="minimax", api_mode="anthropic_messages")
    assert not minimax.cache_read_reliable
    assert normalize_usage({"input_tokens": 60_000, "output_tokens": 5,
                            "cache_read_input_tokens": 128, "cache_creation_input_tokens": 0},
                           provider="anthropic", api_mode="anthropic_messages").cache_read_reliable


@pytest.mark.usefixtures("direct_runtime")
def test_contradictory_provider_totals_never_become_a_baseline(tmp_path):
    """A Chat reply whose cached tokens exceed its own prompt total is invalid evidence: it is
    skipped without poisoning the baseline, and the next valid reply's real drop still reports."""
    base = {"session_id": "s1", "task_id": "t1", "provider": "openrouter", "model": "model-a"}
    lifecycle.invoke_hook("pre_llm_call", **base, platform="cli")
    replies = [
        {"prompt_tokens": 20_000, "completion_tokens": 10,
         "prompt_tokens_details": {"cached_tokens": 100_000}},  # impossible report
        {"prompt_tokens": 200_000, "completion_tokens": 10,
         "prompt_tokens_details": {"cached_tokens": 180_000}},  # valid baseline
        {"prompt_tokens": 200_000, "completion_tokens": 10,
         "prompt_tokens_details": {"cached_tokens": 15_000}},  # real drop
    ]
    for i, raw in enumerate(replies):
        request = {**base, "api_request_id": f"r{i}"}
        lifecycle.invoke_hook("pre_api_request", **request)
        lifecycle.invoke_hook("post_api_request", **request,
                              usage=_hook_summary("openrouter", "chat_completions", raw))
    relay_shared_metrics.finish_task_run(session_id="s1", task_id="t1", platform="cli", result={"completed": True})
    assert _rows(tmp_path, "hermes.cache_break.count") == sorted([
        (_dims(**ROUTE, cause="provider_reported_shortfall", prefix_diverged_at="unknown"), 1)])


@pytest.mark.usefixtures("direct_runtime")
def test_marked_prefix_planner_identical_reads_do_not_emit_shortfall(tmp_path):
    """The real scaffold planner marks only the stable prefix and leaves the tail unmarked:
    repeated identical marked-prefix reads with zero writes are not lost cache. A drop in the
    previously read coverage over the floor is one shortfall row."""
    from agent import prompt_cache_boundary
    from agent.prompt_caching import build_prompt_cache_plan

    scaffold = "stable scaffold\n" + "s" * 90_000
    with prompt_cache_boundary._lock:
        prompt_cache_boundary._prefixes.clear()
    try:
        prompt_cache_boundary.register_stable_prefix(scaffold)
        plan = build_prompt_cache_plan(
            [{"role": "user", "content": scaffold + "t" * 228_000}], [], cache_ttl="1h", native_anthropic=True)
    finally:
        with prompt_cache_boundary._lock:
            prompt_cache_boundary._prefixes.clear()
    parts = plan.messages[0]["content"]
    assert isinstance(parts, list) and len(parts) == 2
    assert "cache_control" in parts[0] and "cache_control" not in parts[1]

    base = {"session_id": "s1", "task_id": "t1", "provider": "anthropic", "model": "claude-model"}
    lifecycle.invoke_hook("pre_llm_call", **base, platform="cli")

    def summary(read):
        return _hook_summary("anthropic", "anthropic_messages", {
            "input_tokens": 80_000, "output_tokens": 100,
            "cache_read_input_tokens": read, "cache_creation_input_tokens": 0,
        })

    for i, read in enumerate((20_000, 20_000, 20_000)):
        request = {**base, "api_request_id": f"r{i}"}
        lifecycle.invoke_hook("pre_api_request", **request)
        lifecycle.invoke_hook("post_api_request", **request, usage=summary(read))
    assert _rows(tmp_path, "hermes.cache_break.count") == []

    request = {**base, "api_request_id": "drop"}
    lifecycle.invoke_hook("pre_api_request", **request)
    lifecycle.invoke_hook("post_api_request", **request, usage=summary(2_000))
    rows = _rows(tmp_path, "hermes.cache_break.count")
    assert len(rows) == 1 and dict(rows[0][0])["cause"] == "provider_reported_shortfall"


def test_prompt_rebuild_names_a_model_switch_apart_from_other_rebuilds(monkeypatch):
    causes = []
    monkeypatch.setattr(eff, "record_cache_break", lambda agent, cause: causes.append(cause))
    agent = _agent(model="model-b")
    stored = "You are Hermes.\nModel: model-a\nProvider: openrouter\n"
    eff.record_prompt_rebuild(agent, stored, "stale_runtime", stored.replace("model-a", "model-b"))
    eff.record_prompt_rebuild(_agent(model="model-a"), stored, "stale_runtime", stored + "Host: x\n")
    eff.record_prompt_rebuild(agent, None, "null", "rebuilt")
    eff.record_prompt_rebuild(agent, stored, "stale_runtime", stored)  # replayed bytes: no break
    eff.record_prompt_rebuild(agent, None, "missing", "fresh")  # a brand-new conversation
    assert causes == ["model_switch", "system_prompt_rebuild", "system_prompt_rebuild"]


def test_nothing_is_recorded_while_disabled(direct_runtime, tmp_path, monkeypatch):
    monkeypatch.setattr("hermes_cli.config.read_raw_config_readonly", dict)
    agent = _agent()
    eff.note_tool_result(agent, "terminal", "c1", "x" * 10, "x" * 10)
    assert not getattr(agent, "_shared_metrics_tool_outputs", None)
    eff.record_cache_break(agent, "compression")
    eff.observe_request_tools(agent, agent.tools)
    eff.observe_request_prefix(agent, {"model": "model-a", "messages": [{"role": "user", "content": "x"}]})
    assert not (tmp_path / "hermes-home" / "telemetry").exists()


@pytest.mark.parametrize("count,bucket", [(0, "0"), (2, "2"), (5, "3_to_5"), (25, "11_to_25"), (50, "26_to_50"),
                                          (100, "51_to_100"), (101, "gte_101")])
def test_turn_activity_buckets_reach_long_agentic_loops(count, bucket):
    assert eff.activity_bucket(count) == bucket
    assert bucket in contract.TURN_ACTIVITY_BUCKETS


def test_v3_schema_accepts_exactly_the_contract_values():
    from hermes_cli import observability

    schema = json.loads((Path(observability.__file__).parent / "schemas/hermes.shared_metrics.v4.schema.json").read_text())
    by_name = {d["properties"]["name"]["const"]: d for d in schema["$defs"].values() if "properties" in d}
    refs = {item["$ref"].rsplit("/", 1)[1] for item in schema["properties"]["metrics"]["items"]["oneOf"]}
    for metric in (contract.TASK_COST_METRIC, contract.WASTED_TOKENS_METRIC, contract.TOOL_OUTPUT_TRUNCATION_METRIC,
                   contract.TOOL_OVERHEAD_METRIC, contract.TOOL_ENABLED_UNUSED_METRIC, contract.CACHE_BREAK_METRIC,
                   contract.TOOL_UNAVAILABLE_METRIC):
        assert any(schema["$defs"][r]["properties"]["name"]["const"] == metric for r in refs if r.endswith("_counter"))
        dims = by_name[metric]["properties"]["dimensions"]["properties"]
        expected = contract._COUNTER_DIMENSION_VALUES[metric]
        for field_name, spec in dims.items():
            if "enum" in spec:
                assert set(spec["enum"]) == set(expected[field_name]), (metric, field_name)
        assert set(dims) == set(expected) | ({"model", "provider"} & set(dims)), metric
