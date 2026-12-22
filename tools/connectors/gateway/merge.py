"""Pure partitioning, result splicing, and rendering for mixed tool-call batches.

Correlate all remote results by original call position, never wire ``index``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from tools.connectors.gateway.errors import _opt_str, render_connection_required, uncertain_outcome
from tools.connectors.gateway.names import parse_connector_name
from tools.connectors.read_request import ACCOUNT_ARGUMENT, CONNECTION_ARGUMENT
from tools.connectors.turn import connection_surface

__all__ = [
    "ACCOUNT_UNREPORTED",
    "REFUSED_SEND",
    "UNANSWERED_SEND",
    "CallTrace",
    "Partition",
    "PlannedCall",
    "assemble_results",
    "fill_remote_failure",
    "partition_calls",
    "render_remote_entry",
    "settle",
    "splice_remote_results",
]

# Why a call's result says nothing about the account it acts as: the execute guard refused its
# transmission (REFUSED_SEND), or no gateway answer spoke for it (UNANSWERED_SEND: no attempt of its
# request, a send or its preparation, was answered, or Hermes refused it on this computer before any
# was: :func:`~tools.connectors.gateway.errors.carries_gateway_answer`). Dispatch keeps the account
# record either way; a literal-name retry tells them apart.
REFUSED_SEND = "refused"
UNANSWERED_SEND = "unanswered"
# The one key :func:`settle` writes for dispatch (which never renders it): the trace's account axis.
ACCOUNT_UNREPORTED = "account_unreported"

# Codes the user resolves by connecting the app; both carry the card or link.
_CONNECTION_CODES = frozenset({"CONNECTION_REQUIRED", "CONNECTION_EXPIRED"})


@dataclass(frozen=True)
class PlannedCall:

    position: int
    name: str
    connector: str
    tool: str
    arguments: dict[str, Any]
    # The connection id the call is pinned to (the execute call's top-level ``account``), else None.
    account: Optional[str] = None
    # The exact vendor slug the caller verified: the only one looked up or sent for this call. None
    # resolves ``tool`` by convention (the prefixed slug, then the literal one on a miss).
    vendor_slug: Optional[str] = None


@dataclass
class CallTrace:
    """What one remote call's request proved, kept beside its result: never inside the dict the gateway
    sent, so no answer can forge or erase it. The bridge creates one per planned call; the files layer
    and the client fill it. Its two axes are independent."""

    # An earlier transmission of the call's request may have run it (it failed in transport after it may
    # have connected, or was answered, whole or with its body lost, anything but 4xx), and the request
    # then failed (returned, raised, or a result slot left empty). That failure licenses no fresh-key
    # fallback (``refuse_fresh_request``) and renders as an unknown outcome (:func:`settle`).
    earlier_may_have_run: bool = False
    # The request's final transmission may have run the call and no answer to it said how it ended:
    # its status (anything but 4xx) arrived and the rest was lost, it failed in transport after it may
    # have connected, its 2xx body did not parse, the parsed answer held no result for the call, or
    # its failure, read whole, does not settle the call (``wire.failure_settles_call``: a timeout, a
    # gateway failure, a proxy's 5xx, a redirect). A settling failure (a 4xx, a product rejection, the
    # provider's own error) leaves it clear.
    final_unresolved: bool = False
    # REFUSED_SEND or UNANSWERED_SEND when the result says nothing about the account; None otherwise.
    account_unreported: Optional[str] = None
    # The gateway answered the staging of the call's files before its execute request: account evidence
    # only, so an execute that then fails unanswered (never connected, no origin) still carries an
    # answer of the call's operation. It says nothing about whether the call ran.
    staging_answered: bool = False

    @property
    def may_have_run(self) -> bool:
        """Whether any transmission of the call's request may have run it without an answer saying how
        it ended: its failure licenses no fresh-key fallback and renders as an unknown outcome."""
        return self.earlier_may_have_run or self.final_unresolved


@dataclass(frozen=True)
class Partition:

    local: tuple[tuple[int, Mapping[str, Any]], ...]
    # Gateway request and response slots preserve this order.
    remote: tuple[PlannedCall, ...]
    errors: tuple[dict[str, Any], ...]


def partition_calls(calls: Sequence[Any]) -> Partition:
    """Treat malformed input as per-entry errors so sibling calls still run."""
    local: list[tuple[int, Mapping[str, Any]]] = []
    remote: list[PlannedCall] = []
    errors: list[dict[str, Any]] = []
    for position, call in enumerate(_as_sequence(calls)):
        name = call.get("name") if isinstance(call, Mapping) else None
        parsed = parse_connector_name(name)
        if parsed is not None:
            arguments = call.get("arguments")
            args = dict(arguments) if isinstance(arguments, Mapping) else {}
            pin = args.pop(CONNECTION_ARGUMENT, None)
            if pin is not None:
                args.pop(ACCOUNT_ARGUMENT, None)  # the gateway prefers a name over the id: a pinned call sends none
            remote.append(
                PlannedCall(
                    position=position,
                    name=parsed.raw,
                    connector=parsed.connector,
                    tool=parsed.tool,
                    arguments=args,
                    account=str(pin) if pin is not None else None,
                )
            )
            continue
        if isinstance(name, str) and name.startswith("connectors__"):
            errors.append(
                _error_entry(
                    position,
                    name,
                    code="TOOL_NOT_FOUND",
                    message=(
                        "Malformed connector tool name; expected "
                        "connectors__<connector>__{tool}."
                    ),
                )
            )
            continue
        local.append((position, call if isinstance(call, Mapping) else {}))
    return Partition(local=tuple(local), remote=tuple(remote), errors=tuple(errors))


def render_remote_entry(planned: PlannedCall, remote: Mapping[str, Any]) -> dict[str, Any]:
    """Use the shared connection shape so links render consistently.

    The model sees code, message, connector, hint, structured details, and ``family`` when the
    gateway classified the failure. Transport details (status, request id) stay in the logs."""
    error = remote.get("error") if isinstance(remote, Mapping) else None
    account = _opt_str(remote.get("account")) if isinstance(remote, Mapping) else None
    if not isinstance(error, Mapping):
        data = remote.get("data") if isinstance(remote, Mapping) else None
        entry = _with_account({"index": planned.position, "name": planned.name, "response": data}, account)
        # Message metadata, never model content: dispatch lifts it off before the result is rendered.
        if isinstance(remote, Mapping) and remote.get("data_use"):
            entry["data_use"] = list(remote["data_use"])
        if isinstance(remote, Mapping) and remote.get("untrusted"):
            entry["untrusted"] = True
        return entry

    code = str(error.get("code") or "PROVIDER_ERROR")
    message = str(error.get("message") or "The gateway reported an error.")
    if code in _CONNECTION_CODES:
        payload = render_connection_required(
            connector=_opt_str(error.get("connector")) or planned.connector,
            message=message,
            connect_url=_opt_str(error.get("connect_url")),
            hint=_opt_str(error.get("hint")),
            surface=connection_surface(),
            code=code,
        )
        # The account the link repairs or waits on; with no connect_url the user already holds its link.
        connection_id = _opt_str(error.get("connection_id"))
        if connection_id:
            payload["connection_id"] = connection_id
    else:
        payload = {"code": code, "message": message}
        connector = _opt_str(error.get("connector"))
        if connector:
            payload["connector"] = connector
        hint = _opt_str(error.get("hint"))
        if hint:
            payload["hint"] = hint
        details = error.get("details")
        if isinstance(details, Mapping) and details:
            payload["details"] = dict(details)
    family = _opt_str(error.get("family"))
    if family:
        payload["family"] = family
    return _with_account({"index": planned.position, "name": planned.name, "error": payload}, account)


def settle(entry: dict[str, Any], trace: CallTrace) -> dict[str, Any]:
    """The terminal-result policy every remote entry passes before it leaves the bridge. A failure
    whose *trace* says a transmission may have run the call (an earlier one, or the final one, whose
    answer did not say how it ended) renders as :func:`~tools.connectors.gateway.errors.uncertain_outcome`
    for this turn's connection surface, whatever its code: a gateway may spell any code,
    ``OUTCOME_UNKNOWN`` included, so only the trace (provenance the wire cannot carry) decides. Hermes's own stopped-replay entries get a fresh trace,
    so their wording is kept. A success is authoritative and kept, as is the account the call
    reported; the trace's account axis goes to dispatch as :data:`ACCOUNT_UNREPORTED`."""
    error = entry.get("error")
    if trace.may_have_run and isinstance(error, Mapping):
        entry["error"] = uncertain_outcome(error, surface=connection_surface(), final=trace.final_unresolved)
    if trace.account_unreported:
        entry[ACCOUNT_UNREPORTED] = trace.account_unreported
    return entry


def _with_account(entry: dict[str, Any], account: Optional[str]) -> dict[str, Any]:
    if account:
        entry["account"] = account
    return entry


def splice_remote_results(
    planned: Sequence[PlannedCall],
    remote_results: Optional[Sequence[Any]],
) -> list[dict[str, Any]]:
    """Correlate results by request slot; missing slots become per-entry errors."""
    results = _as_sequence(remote_results)
    entries: list[dict[str, Any]] = []
    for slot, plan in enumerate(_as_sequence(planned)):
        if slot < len(results) and isinstance(results[slot], Mapping):
            entries.append(render_remote_entry(plan, results[slot]))
        else:
            entries.append(
                _error_entry(
                    plan.position,
                    plan.name,
                    code="PROVIDER_ERROR",
                    message="The gateway returned no result for this call.",
                )
            )
    return entries


def fill_remote_failure(
    planned: Sequence[PlannedCall],
    message: str,
    *,
    code: str = "PROVIDER_ERROR",
) -> list[dict[str, Any]]:
    return [
        _error_entry(plan.position, plan.name, code=code, message=message)
        for plan in planned
    ]


def assemble_results(
    total: int,
    *entry_groups: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Preserve call order and fill unclaimed slots with per-entry errors."""
    try:
        slot_count = max(0, int(total))
    except (TypeError, ValueError):
        slot_count = 0
    slots: list[Optional[dict[str, Any]]] = [None] * slot_count
    for group in entry_groups:
        for entry in _as_sequence(group):
            if not isinstance(entry, Mapping):
                continue
            index = entry.get("index")
            if isinstance(index, int) and 0 <= index < len(slots) and slots[index] is None:
                slots[index] = dict(entry)
    merged: list[dict[str, Any]] = []
    for position, entry in enumerate(slots):
        if entry is None:
            entry = _error_entry(
                position,
                "",
                code="PROVIDER_ERROR",
                message="No result was produced for this call.",
            )
        merged.append(entry)
    error_count = sum(1 for entry in merged if "error" in entry)
    return {
        "results": merged,
        "success_count": len(merged) - error_count,
        "error_count": error_count,
        "total_count": len(merged),
    }


def _error_entry(position: int, name: str, *, code: str, message: str) -> dict[str, Any]:
    return {
        "index": position,
        "name": name,
        "error": {"code": code, "message": message},
    }


def _as_sequence(value: Any) -> Sequence[Any]:
    """Reject strings so malformed calls do not become character entries."""
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return value
    return ()
