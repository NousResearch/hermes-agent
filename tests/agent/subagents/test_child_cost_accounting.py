"""A child's result entry carries its CUMULATIVE spend into the parent: an earlier unpriced
response stays unknown after a later priced one, and a timed-out / raised child still
charges what it already spent, so a budgeted parent stops on both."""

from types import SimpleNamespace

from agent import spend_ceiling
from agent.subagents.child_run import _SchemaOutcome, _build_result_entry, _fabricated_entry
from agent.subagents.results import _finalize_child_results
from agent.turn_usage import record_response_usage


def _parent():
    parent = SimpleNamespace(session_estimated_cost_usd=0.0, session_cost_status="estimated",
                             session_cost_source="provider", session_api_calls=1, session_id="p",
                             model="m", provider="p", base_url="", context_compressor=None)
    spend_ceiling.bind(parent, 1.0, strict=False)
    return parent


def _child(**kw):
    child = SimpleNamespace(model="openai/gpt-x", provider="openrouter", base_url="https://openrouter.ai/api/v1",
                            session_api_calls=0, session_estimated_cost_usd=0.0, session_cost_status="unknown",
                            session_cost_source="none", session_id="c",
                            context_compressor=SimpleNamespace(awaiting_real_usage_after_compression=False))
    vars(child).update(kw)
    return child


def _finalize(parent, child, entry):
    _finalize_child_results([entry], [{"goal": "g"}], [(0, {"goal": "g"}, child)], parent)


def test_earlier_unpriced_response_survives_a_later_priced_one():
    child = _child()
    # Response 1: no usage on an unpriced route -> the real writer marks it unknown.
    record_response_usage(child, SimpleNamespace(usage=None), messages=[], api_call_count=1, api_duration=0.1,
                          compression_attempts=0, max_compression_attempts=3)
    assert child.session_cost_status == "unknown"
    # Response 2: priced; the priced branch of the same writer overwrites the per-response status.
    child.session_api_calls += 1
    child.session_estimated_cost_usd += 0.2
    child.session_cost_status, child.session_cost_source = "estimated", "provider"

    entry = _build_result_entry(child, {"final_response": "ok", "completed": True, "api_calls": 2}, 0, 1.0,
                                _SchemaOutcome(None, None, [], 0))
    assert entry["cost_status"] == "unknown"
    parent = _parent()
    _finalize(parent, child, entry)
    assert parent.subagent_spend_unmetered is True
    assert (spend_ceiling.tally(parent, 1) or {}).get("cost_status") == "unknown"


def test_timed_out_child_still_charges_known_and_unknown_spend():
    spent = _child(session_api_calls=3, session_estimated_cost_usd=1.5, session_cost_status="estimated")
    entry = _fabricated_entry(0, "timeout", "Subagent timed out", spent, 30.0)
    assert (entry["api_calls"], entry["cost_usd"], entry["cost_status"]) == (3, 1.5, "estimated")
    parent = _parent()
    _finalize(parent, spent, entry)
    assert parent.session_estimated_cost_usd == 1.5
    assert (spend_ceiling.stop_before_call(parent, 2) or ("",))[0] == spend_ceiling.CEILING_EXIT_REASON

    unpriced = _child(session_api_calls=2, session_estimated_cost_usd=0.0, session_cost_status="unknown")
    parent = _parent()
    _finalize(parent, unpriced, _fabricated_entry(0, "error", "boom", unpriced, 5.0))
    assert parent.subagent_spend_unmetered is True
    assert (spend_ceiling.tally(parent, 1) or {}).get("cost_status") == "unknown"
