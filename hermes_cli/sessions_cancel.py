"""``hermes sessions cancel``: stop a session's live turn by session ID or title, from outside it.

A running turn can be stopped from the surface that runs it (the editor's Stop, ``/stop`` in an
attached chat) and nowhere else: a busy session cannot be reopened (``session_busy``), and the
only other way out was stopping the whole gateway. This is the same owner control the editor's Stop
uses (``prompt.cancel`` on the session's ``started`` admission, which the owner turns into an
interrupt of that exact claim), followed by a bounded ``prompt.receipt`` wait until the turn has
really ended. ``--queued`` also withdraws the inputs queued behind it, so the session goes idle
instead of starting the next one.

``hermes sessions discard`` is the other half: it acknowledges a turn already lost in a gateway
crash (fenced ``unknown``). This command never touches ``unknown`` rows.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time

# Exit codes: 0 stopped (or withdrew queued input), 1 nothing live / an error, 2 confirmation needed
# on a non-interactive stdin, 3 the owner did not settle the turn within --timeout.
EXIT_OK, EXIT_NOTHING, EXIT_CONFIRM, EXIT_UNSETTLED = 0, 1, 2, 3
DEFAULT_TIMEOUT_S = 30.0
_POLL_S = 0.2
_PREVIEW_CHARS = 60


def _live_turns(pending):
    """The admissions the owner is running: ``started`` rows, except a queued row in transfer to the
    running turn (``steering``), which reads started but is not a turn of its own."""
    return [row for row in pending if row.get("status") == "started" and not row.get("steering")]


def _preview(text):
    text = " ".join(str(text or "").split())
    return text if len(text) <= _PREVIEW_CHARS else text[:_PREVIEW_CHARS - 1] + "…"


def _confirm(session_id, live, queued):
    print(f"Stop the running turn on session {session_id}?")
    for row in live:
        print(f"  running  {row['admission_id']}  {_preview(row.get('text'))}")
    for row in queued:
        print(f"  queued   {row['admission_id']}  {_preview(row.get('text'))}  (withdrawn)")
    try:
        return input("Proceed? [y/N] ").strip().lower() in {"y", "yes"}
    except EOFError:
        return False


async def _settle(client, session_id, admission_id, deadline):
    """Poll ``prompt.receipt`` until the admission reads ``terminal``; None when the deadline passes."""
    while True:
        receipt = await client.rpc("prompt.receipt", session_id=session_id, admission_id=admission_id) or {}
        if receipt.get("status") == "terminal":
            return receipt
        if time.monotonic() >= deadline:
            return None
        await asyncio.sleep(_POLL_S)


async def _stop(client, session_id, row):
    """``prompt.cancel`` the started admission. A ``stale_generation`` refusal means the claim changed
    under the read: interrupt the generation its own receipt names (never the session's current one,
    which may already belong to a successor), as the ACP adapter's Stop does."""
    from hermes_cli.gateway_client import GatewayClientError
    admission_id = row["admission_id"]
    try:
        await client.rpc("prompt.cancel", session_id=session_id, admission_id=admission_id)
    except GatewayClientError as exc:
        if str(exc) != "stale_generation":
            raise
        receipt = await client.rpc("prompt.receipt", session_id=session_id, admission_id=admission_id) or {}
        if receipt.get("status") != "started":
            return
        try:
            await client.rpc("session.interrupt", session_id=session_id,
                             execution_generation=receipt["execution_generation"])
        except GatewayClientError as interrupt_exc:
            if str(interrupt_exc) != "stale_generation":
                raise  # stale here: it settled between the receipt and the interrupt


async def _cancel(args):
    from hermes_cli.gateway_client import connect_gateway
    from hermes_cli.sessions_discard import _resume
    report = {"session_id": None, "stopped": [], "withdrawn": [], "unsettled": []}

    def emit(text, *, err=False):
        if not args.json:
            print(text, file=sys.stderr if err else sys.stdout)

    async with connect_gateway() as client:
        snapshot = await _resume(client, args.session)
        session_id = report["session_id"] = snapshot.get("session_id") or snapshot["stored_session_id"]
        pending = [row for row in snapshot.get("pending", []) if isinstance(row, dict) and row.get("admission_id")]
        live = _live_turns(pending)
        queued = [row for row in pending if row.get("status") == "queued"] if args.queued else []
        if not live and not queued:
            emit(f"Nothing to cancel: session {session_id} has no running turn"
                 + (" or queued input." if args.queued else "."))
            if args.json:
                print(json.dumps(report))
            return EXIT_NOTHING
        if not args.yes:
            if not sys.stdin.isatty():
                print("Refusing to cancel without confirmation on a non-interactive stdin; pass --yes.",
                      file=sys.stderr)
                return EXIT_CONFIRM
            if not _confirm(session_id, live, queued):
                print("Aborted; nothing was cancelled.")
                return EXIT_NOTHING
        # Queued input first: once the turn stops, the owner's drain would otherwise claim the next row.
        for row in queued:
            receipt = await client.rpc("prompt.cancel", session_id=session_id,
                                       admission_id=row["admission_id"]) or {}
            report["withdrawn"].append({"admission_id": row["admission_id"], "status": receipt.get("status"),
                                        "outcome": receipt.get("outcome")})
            emit(f"Withdrew queued {row['admission_id']}")
        deadline = time.monotonic() + args.timeout
        for row in live:
            await _stop(client, session_id, row)
        for row in live:
            settled = await _settle(client, session_id, row["admission_id"], deadline)
            if settled is None:
                report["unsettled"].append({"admission_id": row["admission_id"]})
                emit(f"Stop sent to {row['admission_id']}, but it had not ended after {args.timeout:g}s; "
                     "check again with 'hermes sessions cancel' or the session's surface.", err=True)
                continue
            report["stopped"].append({"admission_id": row["admission_id"], "outcome": settled.get("outcome")})
            emit(f"Stopped {row['admission_id']} ({settled.get('outcome') or 'ended'})")
    if args.json:
        print(json.dumps(report))
    return EXIT_UNSETTLED if report["unsettled"] else EXIT_OK


def _positive_seconds(value):
    import argparse
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number of seconds: {value!r}") from None
    if not seconds > 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return seconds


def add_cancel_parser(sessions_subparsers) -> None:
    from hermes_cli.subcommands._shared import add_yes_flag
    parser = sessions_subparsers.add_parser(
        "cancel", help="Stop a session's running turn by ID or title, from outside the session",
        description="Stop the turn a session is running right now, without attaching to it and "
            "without stopping the gateway (other sessions keep running). This is the editor's Stop "
            "for any session: the owner interrupts the running turn, and the command waits until "
            "it has ended. Inputs queued behind it then run as usual unless --queued withdraws "
            "them. Unlike `hermes sessions discard`, which acknowledges a turn already lost in a "
            "gateway crash, this stops a live one. Exit status: 0 stopped, 1 nothing running "
            "(or an error), 2 confirmation needed on a non-interactive stdin, 3 the turn did not "
            "end within --timeout.")
    parser.add_argument("session", help="Session ID or title")
    parser.add_argument("--queued", action="store_true",
        help="Also withdraw the inputs queued behind the turn, so the session goes idle")
    parser.add_argument("--timeout", type=_positive_seconds, default=DEFAULT_TIMEOUT_S, metavar="SECONDS",
        help=f"How long to wait for the turn to end after the stop (default: {DEFAULT_TIMEOUT_S:g})")
    parser.add_argument("--json", action="store_true",
        help="Print one machine-readable result object instead of text")
    add_yes_flag(parser, "Do not ask for confirmation (required when stdin is not a TTY)")


def cmd_cancel(args) -> int:
    from websockets.exceptions import WebSocketException
    from hermes_cli.gateway_client import GatewayClientError
    try:
        return asyncio.run(_cancel(args))
    except (GatewayClientError, OSError, TimeoutError, WebSocketException) as exc:
        message = str(exc) if isinstance(exc, GatewayClientError) else "Gateway connection/read failed"
        if message == "permission_denied":
            message = "permission_denied: this connection may not stop that session's turn"
        print("Error: " + message, file=sys.stderr)
        return EXIT_NOTHING
