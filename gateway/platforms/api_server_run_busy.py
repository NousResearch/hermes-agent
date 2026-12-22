"""Per-request busy policy for ``POST /v1/runs`` (``if_busy``) and the queued-run withdraw
(``POST /v1/runs/{run_id}/cancel``).

A run aimed at a session whose turn is still running has always waited in that session's FIFO.
``if_busy`` lets the caller pick, for that one request, what happens instead:

- ``queue``: the run waits its turn (what an absent ``if_busy`` does too);
- ``steer``: the text joins the running turn at its next tool boundary and this run settles with it;
- ``interrupt``: the running turn is stopped and this run keeps its FIFO place.

Steer and interrupt only act on a running turn the same caller started (the same run owner scope
``POST /v1/runs/{id}/stop`` and ``/steer`` already require); any other busy session stays queued. A
steer is also only taken when the running turn already carries everything the run's own turn would
(``_steers_losslessly``). The 202 names what happened in ``delivery``; when the action is refused or
raced, the durable row decides it, so the answer is where the run actually is.
"""
import asyncio
import hmac
import logging

from gateway.platforms.api_server_authority_runs import _authority, run_admission, run_projection
from gateway.platforms.api_server_store import authority_store
from gateway.session_authority import admission_row
from gateway.session_contract import SessionActor, SessionRef
from gateway.session_queued_controls import transfer_to_running
from persistence import AuthorityRefusal
from persistence.authority.vocabulary import STEERING

logger = logging.getLogger(__name__)

IF_BUSY_VALUES = ("queue", "steer", "interrupt")

# ``api_turn_v1`` keys that name who owns the run, not what its turn runs with.
_RUN_IDENTITY_KEYS = frozenset({"run_owner_scope", "durable_approvals"})


def parse_if_busy(body):
    """``(value or None, error message or None)`` for the request's optional ``if_busy``."""
    value = body.get("if_busy")
    if value is None or value in IF_BUSY_VALUES:
        return value, None
    return None, "'if_busy' must be one of: " + ", ".join(IF_BUSY_VALUES)


def _owner_scope(row):
    return ((row.get("payload") or {}).get("api_turn_v1") or {}).get("run_owner_scope") or ""


def _running_head(rows, row):
    """The started claim ahead of *row* in its FIFO, ``None`` when nothing is running ahead, or
    ``False`` when the session is idle (nothing at all ahead: the run starts)."""
    ahead = [r for r in rows if r["seq"] < row["seq"]]
    if not ahead:
        return False
    return next((r for r in ahead if r["status"] == "started"), None)


def _turn_inputs(row):
    turn = (row.get("payload") or {}).get("api_turn_v1") or {}
    return {key: value for key, value in turn.items() if key not in _RUN_IDENTITY_KEYS | {"history"}}


def _steers_losslessly(row, head):
    """A steer hands the running turn the run's text only. It is taken when nothing else the run's
    own turn would carry is lost: no caller-supplied history or media, and the same settings
    (instructions, model, route, options), author and relay metadata as the running turn. Any other
    run keeps its own turn: the API form of ``queued_controls`` refusing a per-turn field."""
    payload = row.get("payload") or {}
    turn = payload.get("api_turn_v1") or {}
    return (set(payload) == {"text", "api_turn_v1"} and turn.get("history") is None and "media" not in turn
            and _turn_inputs(row) == _turn_inputs(head))


async def _steer(adapter, authority, ref, row, head, launch):
    from gateway.session_control_actions import has_running_goal
    # As ``prompt.steer_queued``: a running goal yields to the steered text.
    yield_goal = await asyncio.to_thread(has_running_goal, authority, ref)
    await transfer_to_running(authority, ref, row["admission_id"], launch.user_message,
                              generation=head["generation"], yield_goal=yield_goal)
    return "steered"


def _api_run_actor(authority, run_id: str) -> SessionActor:
    return SessionActor("api", authority.profile_id, frozenset({"session:submit", "session:control"}), "api-run:" + run_id)


async def _interrupt(adapter, authority, ref, row, head, launch):
    generation = head["generation"]
    stopped = False

    def _note_stopped():
        nonlocal stopped
        stopped = generation in (
            authority.delivered_stops.get(ref.session_id),
            authority.pending_stops.get(ref.session_id),
        )

    await authority.interrupt(_api_run_actor(authority, launch.run_id), ref, generation, on_stopped=_note_stopped)
    if not stopped:
        return None  # head already finished naturally (idle / post-return); fall back to durable row
    adapter._stopping_run_ids.add(head["request_id"])  # as /stop marks the run it interrupts
    return "interrupted"  # the head's own run settles ``cancelled``; this one runs after it


_BUSY_ACTIONS = {"steer": _steer, "interrupt": _interrupt}


async def apply_if_busy(launch, if_busy):
    """Apply *if_busy* to an admitted, launched run -> its ``delivery`` (``None`` when the request
    sent no ``if_busy``: the 202 body stays exactly what it was). The decision is recorded on the
    run status, so an exact keyed retry (``_replay_or_conflict``) reports it without acting again.

    Never raises: the run is committed and its task launched, so an error answer here would invite
    a second, unkeyed submission of work that already runs."""
    if if_busy is None:
        return None
    chosen: dict[str, object] = {"head": None}
    try:
        delivery = await _decide(launch, if_busy, chosen)
    except AuthorityRefusal as exc:
        # Refused (the head settled, its agent is not built yet, the drain claimed this run).
        logger.debug("if_busy=%s for run %s refused: %s", if_busy, launch.run_id, exc.reason)
        delivery = None
    except Exception:  # health: allow BLE001 -- the admitted run is answered 202 with its row's state
        logger.warning("if_busy=%s for run %s failed; reporting its row", if_busy, launch.run_id, exc_info=True)
        delivery = None
    if delivery is None:
        delivery = await _row_delivery(launch, chosen["head"])
    owner = launch.owner
    current = owner._run_statuses.get(launch.run_id) or {}
    owner._set_run_status(launch.run_id, current.get("status", "queued"), delivery=delivery)
    return delivery


async def _decide(launch, if_busy, chosen):
    """-> ``delivery`` (recording selected running head in ``chosen["head"]`` before acting so a
    post-commit exception still preserves the head identity); raises when refused or failed."""
    if launch.admission is None:
        return "started"  # in-process execution (no session authority) or a live Bot Chat owner
    authority, ref, row = launch.admission
    records = await asyncio.to_thread(authority_store(authority).admissions.list, session_id=ref.session_id)
    head = _running_head([admission_row(record) for record in records], row)
    if head is False:
        return "started"
    chosen["head"] = head
    action = _BUSY_ACTIONS.get(if_busy)
    if (action is None or not head or head["principal_id"] != "api" or not isinstance(launch.user_message, str)
            or not _owner_scope(row) or not hmac.compare_digest(_owner_scope(head), _owner_scope(row))
            or (if_busy == "steer" and not _steers_losslessly(row, head))):
        return "queued"
    return await action(launch.owner, authority, ref, row, head, launch)


async def _row_delivery(launch, head):
    """Where the run is, from its durable row, after its action did not land: still ``queued``, or
    ``started`` once the drain claimed it; a transfer the store committed before something raised is
    ``steered``. An unreadable row answers ``queued``, the FIFO's own policy (GET reads the truth)."""
    if launch.admission is None:
        return "started"
    authority, _ref, row = launch.admission
    try:
        current = await asyncio.to_thread(authority_store(authority).admissions.get, admission_id=row["admission_id"])
    except Exception:  # health: allow BLE001 -- best answer for an admitted run; GET /v1/runs reads the truth
        logger.warning("if_busy: run %s row unreadable; reported queued", launch.run_id, exc_info=True)
        return "queued"
    if current is None or current.status == "queued" or (current.status, current.outcome) == ("terminal", "cancelled"):
        return "queued"
    if current.outcome in (STEERING, "steered"):
        return "steered"
    transferred = bool(head) and current.generation == head["generation"] and current.outcome == "interrupted"
    return "steered" if current.status == "terminal" and transferred else "started"


async def cancel_queued_run(adapter, run_id):
    """Withdraw the still-queued run *run_id* -> its cancelled projection, or ``None`` when it is
    not queued (running, settled, steered, or served without the session authority)."""
    owned = run_admission(adapter, run_id) if _authority(adapter) is not None else None
    if owned is None:
        return None
    authority, row = owned
    if row["status"] != "queued":
        return None
    ref = SessionRef(authority.profile_id, row["target_session_id"])
    if await authority.cancel_or_claimed(_api_run_actor(authority, run_id), ref, row["admission_id"]) is not None:
        return None  # the drain claimed it between the read and the cancel: it is running now
    adapter._stopping_run_ids.add(run_id)
    return {**(run_projection(adapter, run_id) or {}), "reason": "withdrawn"}
