"""spend-reserve: an opt-in local spend allowance with reserves for named scheduled jobs.

Every main-loop model call passes through ``llm_execution`` middleware: its estimated cost is
booked against today's allowance before the provider is called, then settled to the actual cost
(or released when the call fails or is stopped). Money set aside for a named cron job (and the
subagents it starts) is not available to ad hoc chats or other jobs. An optional per-run limit
counts a whole delegation tree, retries included, through ``ctx.initiating_session_id()`` /
``ctx.initiating_cron_execution()``. Auxiliary calls (titles, compression, vision, MoA, cache
keep-alives) pass the same admission through ``auxiliary_execution`` middleware before they are
sent; a stream settles when it ends. A held call never reaches the provider: the main loop ends
the turn with the reason (``LocalReply``) and an auxiliary task fails with it.

All amounts are local estimates from the rates configured under ``prices``. Nothing here
reserves capacity at a provider or caps a provider bill.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any, Optional

from . import ledger as _ledger

logger = logging.getLogger(__name__)

PLUGIN_NAME = "spend-reserve"
_CTX: Any = None


def _connect():
    from plugins.plugin_storage import plugin_db

    return plugin_db(PLUGIN_NAME, "ledger.db")


def _owners_dir():
    from plugins.plugin_storage import plugin_data_dir

    return plugin_data_dir(PLUGIN_NAME) / "owners"


LEDGER = _ledger.Ledger(_connect, _owners_dir)


def _policy() -> _ledger.Policy:
    raw = {}
    if _CTX is not None:
        raw = {key: _CTX.get_config(key) for key in (
            "daily_usd", "per_task_usd", "reserves", "prices", "allow_unpriced",
            "default_output_tokens") if _CTX.get_config(key) is not None}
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
                "call's cost cannot be estimated. Set both input and output prices (zero if free), or set "
                "allow_unpriced: true to let unpriced calls through.")
    if decision.reason == "task":
        return (f"Held by spend-reserve: run limit {_money(policy.per_task_usd or 0)} "
                f"(subagents and retries included) | spent {_money(decision.task_spent)} | in flight "
                f"{_money(decision.task_in_flight)} | this call ~{_money(decision.estimate)}.")
    lead = ("today's allowance is used up" if decision.reason == "daily"
            else "the rest of today's allowance is set aside for scheduled jobs")
    return (f"Held by spend-reserve: {lead}.\nAllowance {_money(policy.daily_usd or 0)} | spent "
            f"{_money(decision.spent)} | in flight {_money(decision.in_flight)} | set aside "
            f"{_money(decision.set_aside)} | this call ~{_money(decision.estimate)} "
            "(local estimates, not a provider bill)")


def _settle_response(entry_id: str, policy: _ledger.Policy, model: str, estimate: float, response: Any) -> None:
    tokens = _usage_tokens(getattr(response, "usage", None))
    actual = policy.cost(model, *tokens) if tokens else None
    if actual is None:
        LEDGER.settle(entry_id, estimate, basis="estimate")
    else:
        LEDGER.settle(entry_id, actual)


def _book(*, request: dict, session_id: str, model: str, kind: str):
    """Admit one physical request: ``(policy, model, decision)``."""
    policy = _policy()
    model = str(request.get("model") or model or "")
    tree, job = _identity(session_id, policy)
    decision = LEDGER.admit(policy=policy, tree=tree, job=job, model=model, kind=kind,
                            estimate=_estimate(policy, request, model))
    if not decision.granted:
        logger.info("spend-reserve held a %s call (%s) for %s", kind, decision.reason, tree)
    return policy, model, decision


# Providers with no wire of their own: the MoA preset's main-loop request fans out into reference
# and aggregator requests that go through the auxiliary relay, where each one is booked.
_VIRTUAL_PROVIDERS = frozenset({"moa"})


def _held_below(exc: BaseException) -> Any:
    """The ``AuxiliaryCallHeld`` that ``exc`` is, or was raised from, else ``None``."""
    from agent.auxiliary_hooks import AuxiliaryCallHeld

    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, AuxiliaryCallHeld):
            return current
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return None


def reserve_call(*, request: dict, next_call, session_id: str = "", model: str = "", provider: str = "",
                 **_: Any) -> Any:
    """``llm_execution`` middleware: book, call, settle; or end the call locally (``LocalReply``,
    which the active transport renders) without contacting the provider. A virtual provider's
    request is not booked here: its physical requests are (``reserve_aux_call``), and one of them
    held ends the whole turn locally, so it is not retried, re-run or sent to a fallback."""
    from hermes_cli.middleware import LocalReply

    if str(provider or "") in _VIRTUAL_PROVIDERS:
        try:
            return next_call(request)
        except Exception as exc:
            held = _held_below(exc)
            if held is None:
                raise
            return LocalReply(str(held), reason=held.reason)
    policy, model, decision = _book(request=request, session_id=session_id, model=model, kind="call")
    if not decision.granted:
        return LocalReply(held_text(decision, policy, model), reason=decision.reason)
    try:
        response = next_call(request)
    except BaseException as exc:
        LEDGER.release(decision.entry_id, "provider_exhausted" if _provider_exhausted(exc) else "stopped")
        raise
    _settle_response(decision.entry_id, policy, model, decision.estimate, response)
    return response


class _SettlingStream:
    """An auxiliary stream handed back to its caller unchanged, except that the booking settles
    exactly once: on the last chunk (with the usage the stream reported, else the estimate), or
    at the estimate when the caller stops early, closes it or drops it."""

    def __init__(self, inner: Any, entry_id: str, policy: _ledger.Policy, model: str, estimate: float):
        self._inner, self._iter = inner, None
        self._entry, self._policy, self._model, self._estimate = entry_id, policy, model, estimate
        self._usage: Any = None
        self._done = False

    def _finish(self, *, ended: bool, error: Optional[BaseException] = None) -> None:
        if self._done:
            return
        self._done = True
        if error is not None and _provider_exhausted(error):
            LEDGER.release(self._entry, "provider_exhausted")
            return
        tokens = _usage_tokens(self._usage) if ended else None
        actual = self._policy.cost(self._model, *tokens) if tokens else None
        if actual is None:
            LEDGER.settle(self._entry, self._estimate, basis="estimate")
        else:
            LEDGER.settle(self._entry, actual)

    def __iter__(self):
        self._iter = iter(self._inner)
        return self

    def __next__(self) -> Any:
        if self._iter is None:
            self._iter = iter(self._inner)
        try:
            chunk = next(self._iter)
        except StopIteration:
            self._finish(ended=True)
            raise
        except BaseException as exc:
            self._finish(ended=False, error=exc)
            raise
        if getattr(chunk, "usage", None):
            self._usage = chunk.usage
        return chunk

    def close(self) -> None:
        try:
            close = getattr(self._inner, "close", None)
            if close is not None:
                close()
        finally:
            self._finish(ended=False)

    def __enter__(self):
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self._finish(ended=False)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def reserve_aux_call(*, request: dict, next_call, session_id: str = "", model: str = "",
                     streaming: bool = False, **_: Any) -> Any:
    """``auxiliary_execution`` middleware: the same admission as a main-loop call, before the
    auxiliary request is sent. A held call ends with ``LocalReply`` (the auxiliary task sees an
    ``AuxiliaryCallHeld`` error). A stream settles when it ends; an async attempt when awaited."""
    from hermes_cli.middleware import LocalReply

    policy, model, decision = _book(request=request, session_id=session_id, model=model, kind="aux")
    if not decision.granted:
        return LocalReply(held_text(decision, policy, model), reason=decision.reason)
    entry, estimate = decision.entry_id, decision.estimate
    try:
        result = next_call(request)
    except BaseException as exc:
        LEDGER.release(entry, "provider_exhausted" if _provider_exhausted(exc) else "stopped")
        raise
    if inspect.isawaitable(result):
        return _settle_when_awaited(result, entry, policy, model, estimate)
    if streaming and not hasattr(result, "choices"):
        return _SettlingStream(result, entry, policy, model, estimate)
    _settle_response(entry, policy, model, estimate, result)
    return result


async def _settle_when_awaited(pending: Any, entry: str, policy: _ledger.Policy, model: str, estimate: float) -> Any:
    try:
        response = await pending
    except BaseException as exc:
        LEDGER.release(entry, "provider_exhausted" if _provider_exhausted(exc) else "stopped")
        raise
    _settle_response(entry, policy, model, estimate, response)
    return response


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
    if snap["aux"] or snap["settled_at_estimate"]:
        lines.append(f"Auxiliary calls (titles, compression, vision, ...) {_money(snap['aux'])} of the above; "
                     f"{snap['settled_at_estimate']} call(s) reported no usage and count at their estimate")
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
    ctx.register_middleware("auxiliary_execution", reserve_aux_call)
    ctx.register_cli_command(PLUGIN_NAME, "Local spend allowance and job reserves", _setup_cli, _handle_cli,
                             description="Show the spend-reserve ledger for this profile.")
