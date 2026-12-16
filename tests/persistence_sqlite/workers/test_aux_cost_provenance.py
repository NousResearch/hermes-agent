"""An auxiliary call's provider-reported charge (OpenRouter ``usage.cost``) keeps its provenance on both writers,
the direct store and a managed worker's receipt: it is the call's whole cost (never added beside a catalog guess),
a reported $0 stays an explicit zero, an unpriced call stays unknown, and a row mixing reported and estimated calls
is an estimate whose reported part rolls up once."""
from types import SimpleNamespace

from openai.types import CompletionUsage

from agent import aux_accounting
from agent.insights import InsightsEngine
from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.workers._executions import register_worker_execution
from persistence.sqlite.workers._receipt import mutate_worker_execution

_OR_URL = "https://openrouter.ai/api/v1"


def _response(model, cost=None):
    usage = CompletionUsage(prompt_tokens=900, completion_tokens=60, total_tokens=960, **({} if cost is None else {"cost": cost}))
    return SimpleNamespace(model=model, usage=usage)


def _worker_db(holder, scope):
    """What a managed worker hands aux accounting: ``record_auxiliary_usage`` sends ``usage.auxiliary`` with
    ``dict(usage, task=task)`` (``RuntimeSessionStore``), here applied straight to the owner's receipt."""
    seq = iter(range(1, 100))
    return SimpleNamespace(record_auxiliary_usage=lambda sid, task, **usage: mutate_worker_execution(
        holder, **scope, sequence=next(seq), operation="usage.auxiliary", payload=dict(usage, task=task)))


def _ledger(holder, sid):
    with holder._read_ctx() as conn:
        return sorted(tuple(r) for r in conn.execute(
            "SELECT model, estimated_cost_usd, actual_cost_usd, cost_status FROM request_usage WHERE session_id=?", (sid,)))


def test_reported_aux_cost_keeps_provenance_on_direct_and_worker_writers(backend, scope_a, monkeypatch):
    import agent.usage_pricing as pricing
    monkeypatch.setattr(pricing, "get_pricing_entry", lambda *a, **k: None)  # no catalog, no network
    store = backend.open(scope_a)
    holder = store.holder()
    for sid in ("direct", "worker"):
        create_session(holder, sid, "cli")
    epoch = begin_runtime_epoch(holder, instance_id="owner")
    scope = dict(epoch=epoch, execution_id="w", session_id="worker", generation=0)
    register_worker_execution(holder, epoch=epoch, execution_id="w", session_id="worker", generation=0,
                              kind="compute", adoption_secret="private")
    for sid, db, persistence in (("direct", store, store), ("worker", _worker_db(holder, scope), None)):
        token = aux_accounting.set_accounting_context(db, sid, persistence=persistence)
        try:
            aux_accounting.record_aux_usage(_response("acme/paid", cost=0.02), "compression", provider="openrouter", base_url=_OR_URL)
            aux_accounting.record_aux_usage(_response("acme/free", cost=0), "compression", provider="openrouter", base_url=_OR_URL)
            aux_accounting.record_aux_usage(_response("acme/unpriced"), "compression", provider="openrouter", base_url=_OR_URL)
        finally:
            aux_accounting.reset_accounting_context(token)
        assert _ledger(holder, sid) == [("acme/free", 0.0, 0.0, "actual"), ("acme/paid", 0.02, 0.02, "actual"),
                                        ("acme/unpriced", None, None, "unknown")], sid
        task = store.usage.auxiliary_usage_by_task(sid)["compression"]
        assert (task.estimated_cost_usd, task.actual_cost_usd, task.cost_status) == (0.02, 0.02, "unknown"), sid


def test_mixed_aux_row_is_an_estimate_counted_once_in_insights(backend, scope_a):
    store = backend.open(scope_a)
    holder = store.holder()
    create_session(holder, "s", "cli", model="main-model")
    from persistence.sqlite.conversation._store.usage import record_auxiliary_usage

    def aux(task, **cost):
        record_auxiliary_usage(holder, "s", task, model="acme/summary", billing_provider="openrouter", input_tokens=100, **cost)
    aux("compression", actual_cost_usd=0.03, estimated_cost_usd=0.5)  # a catalog guess beside a report is dropped
    assert store.usage.auxiliary_usage_by_task("s")["compression"].cost_status == "actual"
    aux("compression", estimated_cost_usd=0.01, cost_status="estimated")
    aux("title_generation", estimated_cost_usd=0.002, cost_status="estimated")
    aux("vision", estimated_cost_usd=0.001)  # an estimate-only caller
    by_task = store.usage.auxiliary_usage_by_task("s")
    assert (by_task["compression"].estimated_cost_usd, by_task["compression"].actual_cost_usd,
            by_task["compression"].cost_status) == (0.04, 0.03, "estimated")
    assert (by_task["title_generation"].actual_cost_usd, by_task["title_generation"].cost_status) == (None, "estimated")
    assert (by_task["vision"].estimated_cost_usd, by_task["vision"].actual_cost_usd, by_task["vision"].cost_status) == (0.001, None, None)
    overview = InsightsEngine(store, persistence=store).generate(days=30)["overview"]
    # The reported $0.03 sits inside the $0.042 priced total once; the unprovenanced vision row is re-priced
    # from catalogs as before (none here), never summed as a reported charge.
    assert round(overview["estimated_cost"], 6) == 0.042 and round(overview["actual_cost"], 6) == 0.03
