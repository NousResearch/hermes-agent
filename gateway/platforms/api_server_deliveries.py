"""``GET /v1/deliveries/{delivery_id}`` — what a peer's delivery is doing on this machine.

``delivery_id`` is minted by ``api_server_bot_chat.admit_peer_turn`` and handed back in three
responses (``peer dm``'s 200 and its 202, and a ``peer run``'s status), but nothing ever consumed
it: a cross-machine sender held a handle it could not ask a single question about — still queued
behind other admissions, being worked on, parked on a prompt only a human can answer, or refused.

``tools/bot_delivery_status.py`` already answers exactly that for the LOCAL fleet, by reading the
target profile's ``runtime/bot_live_delivery/<id>.json`` receipt and joining its
``session_admissions`` row. This route is the same read over HTTP, in the same vocabulary — no new
words, no second notion of what "working" means.

STATE ONLY. The message and the reply never enter the payload. The API key authenticates a
listener, not a sender, so returning a body here would hand one peer another peer's conversation.

AUTHORIZATION, AND ITS LIMIT. The API layer has no principal concept: ``_check_auth``
(``api_server.py``) verifies the bearer token and nothing else, and ``turn_author`` is documented
there as a memory-attribution label that "grants nothing". That is a PRE-EXISTING gap, not one
this route introduces. The narrowest check available here is therefore BEST-EFFORT: a requester
must name the author id the receipt was stamped with, and a mismatch answers exactly like a
missing receipt (404), so the route is not an oracle for which delivery ids exist. It raises the
bar from "anyone holding the API key may poll any delivery id" to "a caller must already know both
the uuid4 delivery id and its author id". It is not a principal boundary and must not be read as
one; giving the API layer real principals is the fix, and it is out of this route's scope.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Optional

# ``tools.bot_delivery_status`` is the local reader this route mirrors and is stdlib-only at
# import time. ``tools.bot_live_delivery`` (the receipt writer) pulls in hermes_cli and is loaded
# lazily instead, the way the rest of the gateway loads it.
from tools.bot_delivery_status import delivery_state, stored_live_state

logger = logging.getLogger(__name__)

# The vocabulary ``tools.bot_delivery_status`` publishes, plus the receipt's own terminal word for
# a settled delivery (``delivery_state`` returns None for it — the local strip drops a finished
# row, but a remote sender still has to be told the turn is done).
DELIVERY_STATES = frozenset({"queued", "working", "waiting_on_you", "claimed", "failed",
                             "settled", "unknown"})

# ``(admission status, waiting_on)`` for one receipt.
LiveState = Callable[[str, Path, dict], tuple[Optional[str], Optional[str]]]


def _receipt_author_id(record: dict[str, Any]) -> str:
    """The sender the owner stamped on the receipt, or ``""`` when it carries no author."""
    author = record.get("author")
    return str(author.get("id") or "") if isinstance(author, dict) else ""


def _receipt_since(home: Path, delivery_id: str) -> float | None:
    """When the receipt last changed — the same ``mtime`` the local strip sorts on (the path is
    spelled out here exactly as ``bot_delivery_status._receipts`` spells it)."""
    try:
        return (home / "runtime" / "bot_live_delivery" / f"{delivery_id}.json").stat().st_mtime
    except OSError:
        return None


def _queue_position(home: Path, admission_id: str) -> int | None:
    """How many admissions sit ahead of this one in its session's FIFO (``0`` = next up).

    None when the store cannot be read or the row is gone. ``list`` is ordered by ``seq`` and
    keeps the started/unknown rows, so an admission ahead of this one counts whether it is
    waiting or already running."""
    from persistence_assembly import open_persistence_reader, profile_scope, store_exists

    if not store_exists(profile_scope(home=home)):
        return None
    with open_persistence_reader(home) as store:
        row = store.admissions.get(admission_id=admission_id)
        if row is None or row.status != "queued":
            return None
        pending = [r.admission_id for r in store.admissions.list(
            session_id=row.target_session_id, pending_only=True)]
    return pending.index(admission_id) if admission_id in pending else None


def read_delivery_state(home: Path | str, delivery_id: str, author_id: str,
                        *, live_state: LiveState = stored_live_state) -> dict[str, Any] | None:
    """The state payload for *delivery_id*, or None when it is absent or not *author_id*'s.

    Blocking (receipt file + store reads): callers run it off the event loop. One None for both
    "no such delivery" and "not yours" is deliberate — see the module docstring.
    """
    from tools.bot_live_delivery import read_delivery_result

    home = Path(home)
    record = read_delivery_result(home, delivery_id)
    if not isinstance(record, dict):
        return None
    if not author_id or _receipt_author_id(record) != author_id:
        return None
    status = str(record.get("status") or "")
    # A retry supersedes the original admission, so it is the one whose state answers (the same
    # row ``bot_delivery_status.stored_live_state`` follows).
    admission_id = str(record.get("retry_admission_id") or record.get("admission_id") or "")
    # The legacy no-authority owner mailbox writes a receipt with no admission at all: its status
    # IS the whole answer, and ``delivery_state`` already reads a missing join that way. Asking
    # the store for an admission that was never created would only raise.
    admission_status, waiting_on = live_state("", home, record) if admission_id else (None, None)
    state = delivery_state(status, admission_status, waiting_on)
    if state is None:
        state = "settled" if status == "settled" else "unknown"
    return {
        "delivery_id": delivery_id,
        "state": state,
        "admission_id": admission_id or None,
        "queue_position": _queue_position(home, admission_id) if admission_status == "queued" else None,
        "since": _receipt_since(home, delivery_id),
        # Only the state that means it: a prompt open on some other turn in the same chat is not
        # this sender's to answer.
        "waiting_on": waiting_on if state == "waiting_on_you" else None,
    }


async def _profile_home(adapter) -> Path | None:
    """The served profile's home — the same resolution ``_admit_to_live_bot_chat`` uses, so the
    receipt this route reads is the one that lane wrote. None when there is no store to read.

    On the loop thread: the profile scope that picks the home is invisible inside ``to_thread``
    (see ``_ensure_store_async``)."""
    if getattr(adapter.gateway_runner, "session_authority", None) is not None:
        from gateway.platforms.api_server_store import authority_store
        from gateway.session_authorities import active_authority

        authority = active_authority(adapter.gateway_runner)
        return Path(authority_store(authority).scope.profile_dir) if authority is not None else None
    store = adapter._store_beside(await adapter._ensure_store_async())
    return Path(store.scope.profile_dir) if store is not None else None


def _request_live_state(adapter) -> LiveState:
    """The admission join for this listener: through the target's own in-process authority when
    it serves one (that is the only place an open prompt is visible), else the durable row."""
    from functools import partial
    from gateway.session_teammate_waits import _target_live_state

    return partial(_target_live_state, adapter.gateway_runner)


async def _handle_get_delivery(self, request, *, _api_server):
    """GET /v1/deliveries/{delivery_id} — state of one peer delivery, for its sender."""
    import asyncio
    from aiohttp import web

    delivery_id = request.match_info["delivery_id"]
    author_id = (request.query.get("author_id") or "").strip()
    if not author_id:
        return web.json_response(_api_server._openai_error(
            "author_id is required: name the author the delivery was sent as",
            code="invalid_params"), status=400)
    home = await _profile_home(self)
    payload = None
    if home is not None:
        live_state = _request_live_state(self)
        try:
            payload = await asyncio.to_thread(
                read_delivery_state, home, delivery_id, author_id, live_state=live_state)
        except ValueError:
            payload = None  # not an id this mailbox could ever have minted: answer as "absent"
        except OSError:
            # An unreadable mailbox or store is not "no such delivery": say so, and let the
            # sender retry rather than conclude its delivery vanished.
            logger.warning("GET /v1/deliveries failed to read the mailbox", exc_info=True)
            return web.json_response(_api_server._openai_error(
                "The delivery mailbox could not be read", err_type="server_error",
                code="storage_unavailable"), status=503, headers={"Retry-After": "1"})
    if payload is None:
        # Absent, malformed and "not yours" are one answer: see the module docstring.
        return web.json_response(_api_server._openai_error(
            f"No delivery '{delivery_id}' for this author", code="not_found"), status=404)
    return web.json_response(payload)


def _http_routes(self) -> list[tuple[str, str, Any]]:
    return [("GET", "/v1/deliveries/{delivery_id}", self._handle_get_delivery)]
