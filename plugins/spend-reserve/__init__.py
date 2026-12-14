"""spend-reserve: an opt-in local spend allowance with reserves for named scheduled jobs.

Every main-loop model call passes through ``llm_execution`` middleware: its estimated cost is
booked against today's allowance before the provider is called, then settled to the actual cost
(or released when the call fails or is stopped). Money set aside for a named cron job (and the
subagents it starts) is not available to ad hoc chats or other jobs. An optional per-run limit
counts a whole delegation tree, retries included, through ``ctx.initiating_session_id()`` /
``ctx.initiating_cron_execution()``. Auxiliary calls (titles, compression, vision) are booked
after they run; they cannot be held first.

All amounts are local estimates from the rates configured under ``prices``. Nothing here
reserves capacity at a provider or caps a provider bill.
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace
from typing import Any, Optional

from . import ledger as _ledger

logger = logging.getLogger(__name__)

PLUGIN_NAME = "spend-reserve"
_CTX: Any = None


def _connect():
    from plugins.plugin_storage import plugin_db

    return plugin_db(PLUGIN_NAME, "ledger.db")


LEDGER = _ledger.Ledger(_connect)


def _policy() -> _ledger.Policy:
    raw = {}
    if _CTX is not None:
        raw = {key: _CTX.get_config(key) for key in (
            "daily_usd", "per_task_usd", "reserves", "prices", "allow_unpriced",
            "default_output_tokens", "hold_ttl_seconds") if _CTX.get_config(key) is not None}
    return _ledger.Policy.from_settings(raw)


def _identity(session_id: str, policy: _ledger.Policy) -> tuple[str, str]:
    """``(tree, job)``: the run or top-level session this call works for, and the reserve it
    draws on (the cron job's name or id as listed under ``reserves``, else ``""``)."""
    run = _CTX.initiating_cron_execution() if _CTX is not None else None
    if run is not None:
        job = next((key for key in (str(run.job_name), str(run.job_id)) if key in policy.reserves), "")
        return f"cron:{run.execution_id}", job
    root = _CTX.initiating_session_id() if _CTX is not None else ""
    return f"session:{root or session_id}", ""


def _chars(value: Any) -> int:
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        return sum(_chars(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_chars(v) for v in value)
    return 0


def _estimate(policy: _ledger.Policy, request: dict, model: str) -> Optional[float]:
    """Request size at ~4 characters per token plus the output it may produce."""
    sent = sum(_chars(request.get(key)) for key in ("messages", "input", "system", "instructions", "tools"))
    out = (request.get("max_tokens") or request.get("max_completion_tokens")
           or request.get("max_output_tokens") or policy.default_output_tokens)
    return policy.cost(model, sent // 4, int(out))


def _usage_tokens(usage: Any) -> Optional[tuple[int, int]]:
    def field(name: str) -> int:
        value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        return int(value or 0) if isinstance(value, (int, float)) else 0

    if not usage:
        return None
    sent = field("prompt_tokens") or (field("input_tokens") + field("cache_read_input_tokens")
                                      + field("cache_creation_input_tokens"))
    return sent, field("completion_tokens") or field("output_tokens")


def _provider_exhausted(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    text = f"{type(exc).__name__} {exc}".lower()
    return status == 429 or "ratelimit" in text or "rate limit" in text or "quota" in text


def _money(value: float) -> str:
    return f"${value:,.2f}" if value >= 0.01 or value == 0 else f"${value:,.4f}"


def held_text(decision: _ledger.Decision, policy: _ledger.Policy, model: str) -> str:
    """What the agent (and so the user) reads instead of a reply when a call is held."""
    if decision.reason == "unpriced":
        return (f"Held for review by spend-reserve: no rate is configured for model '{model}', so this "
                "call's cost cannot be estimated. Add the model under the plugin's prices, or set "
                "allow_unpriced: true to let unpriced calls through.")
    if decision.reason == "task":
        return (f"Held by spend-reserve: this run has used {_money(decision.task_used)} of its "
                f"{_money(policy.per_task_usd or 0)} limit (subagents and retries included) and the next "
                f"call would add about {_money(decision.estimate)}.")
    lead = ("today's allowance is used up" if decision.reason == "daily"
            else "the rest of today's allowance is set aside for scheduled jobs")
    return (f"Held by spend-reserve: {lead}.\nAllowance {_money(policy.daily_usd or 0)} | spent "
            f"{_money(decision.spent)} | in flight {_money(decision.in_flight)} | set aside "
            f"{_money(decision.set_aside)} | this call ~{_money(decision.estimate)} "
            "(local estimates, not a provider bill)")


def _held_response(text: str, model: str) -> Any:
    try:
        from openai.types.chat import ChatCompletion, ChatCompletionMessage
        from openai.types.chat.chat_completion import Choice
        from openai.types.completion_usage import CompletionUsage

        return ChatCompletion(
            id="spend-reserve-held", created=int(time.time()), model=model or PLUGIN_NAME,
            object="chat.completion",
            choices=[Choice(index=0, finish_reason="stop",
                            message=ChatCompletionMessage(role="assistant", content=text))],
            usage=CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0))
    except ImportError:
        message = SimpleNamespace(role="assistant", content=text, tool_calls=None)
        return SimpleNamespace(id="spend-reserve-held", created=int(time.time()), model=model,
                               object="chat.completion", usage=None,
                               choices=[SimpleNamespace(index=0, message=message, finish_reason="stop")])


def reserve_call(*, request: dict, next_call, session_id: str = "", model: str = "", **_: Any) -> Any:
    """``llm_execution`` middleware: book, call, settle; or hold without calling the provider."""
    policy = _policy()
    model = str(request.get("model") or model or "")
    tree, job = _identity(session_id, policy)
    decision = LEDGER.admit(policy=policy, tree=tree, job=job, model=model,
                            estimate=_estimate(policy, request, model))
    if not decision.granted:
        logger.info("spend-reserve held a call (%s) for %s", decision.reason, tree)
        return _held_response(held_text(decision, policy, model), model)
    try:
        response = next_call(request)
    except BaseException as exc:
        LEDGER.release(decision.entry_id, "provider_exhausted" if _provider_exhausted(exc) else "stopped")
        raise
    tokens = _usage_tokens(getattr(response, "usage", None))
    actual = policy.cost(model, *tokens) if tokens else None
    LEDGER.settle(decision.entry_id, decision.estimate if actual is None else actual)
    return response


def record_auxiliary(*, model: str = "", usage: Any = None, error: Any = None, session_id: str = "",
                     **_: Any) -> None:
    """``post_auxiliary_call``: book an auxiliary call's actual cost after the fact."""
    tokens = _usage_tokens(usage) if error is None else None
    if not tokens:
        return
    policy = _policy()
    cost = policy.cost(model, *tokens)
    if cost:
        tree, job = _identity(session_id, policy)
        LEDGER.record(tree=tree, job=job, kind="aux", model=model, amount=cost)


_REFUSAL_LABELS = {
    "reserve": "ad hoc work held to protect a reserve",
    "daily": "held: allowance used up",
    "task": "held: per-run limit reached",
    "unpriced": "held for review: model has no configured rate",
}


def render_status(snap: dict, policy: _ledger.Policy) -> str:
    lines = ["Spend reserve (local estimates from your configured rates; not a provider bill)"]
    totals = [f"spent {_money(snap['spent'])}", f"in flight {_money(snap['in_flight'])}",
              f"set aside {_money(snap['set_aside'])}"]
    if policy.daily_usd is None:
        totals.insert(0, "no daily allowance")
    else:
        free = max(0.0, policy.daily_usd - snap["spent"] - snap["in_flight"] - snap["set_aside"])
        totals = [f"allowance {_money(policy.daily_usd)}", *totals, f"free for ad hoc work {_money(free)}"]
    lines.append(f"{snap['period']}  " + " | ".join(totals))
    if policy.per_task_usd is not None:
        lines.append(f"Per-run limit {_money(policy.per_task_usd)}: one top-level session or cron run, "
                     "subagents and retries included")
    if snap["jobs"]:
        lines.append("Reserved jobs (a reserve keeps local allowance; it does not reserve provider capacity):")
    for name, job in snap["jobs"].items():
        lines.append(f"  {name}  reserve {_money(job['reserve'])} | used {_money(job['used'])} | "
                     f"kept {_money(job['kept'])}")
        if (job["last"] or {}).get("reason") == "provider_exhausted":
            lines.append("    held by the provider: out of quota. Local reserve kept; "
                         "provider capacity is not guaranteed.")
    if snap["refusals"]:
        lines.append("Held calls today:")
    for reason, count in sorted(snap["refusals"].items()):
        lines.append(f"  {count} x {_REFUSAL_LABELS.get(reason, reason)}")
    return "\n".join(lines)


def _setup_cli(parser) -> None:
    sub = parser.add_subparsers(dest="spend_reserve_action")
    status = sub.add_parser("status", help="Show today's allowance, reserves, in-flight holds and refusals")
    status.add_argument("--json", action="store_true", help="Print the ledger snapshot as JSON")


def _handle_cli(args) -> int:
    import json

    policy = _policy()
    snap = LEDGER.snapshot(policy)
    print(json.dumps(snap, indent=2) if getattr(args, "json", False) else render_status(snap, policy))
    return 0


def register(ctx) -> None:
    global _CTX
    _CTX = ctx
    ctx.register_middleware("llm_execution", reserve_call)
    ctx.register_hook("post_auxiliary_call", record_auxiliary)
    ctx.register_cli_command(PLUGIN_NAME, "Local spend allowance and job reserves", _setup_cli, _handle_cli,
                             description="Show the spend-reserve ledger for this profile.")
