"""A ``tools/call`` the server answers with a request instead of a result: a question for the user, or the call's
files. Each is answered and the same call sent again until a result comes."""

import asyncio
import contextvars
import logging
from typing import Optional

from tools.mcp import files as _files

logger = logging.getLogger("tools.mcp.client")

# Same cap as the MCP Python SDK's own driver (mcp.client._input_required.DEFAULT_INPUT_REQUIRED_MAX_ROUNDS).
_MAX_INPUT_REQUIRED_ROUNDS = 10


async def _answer_input_requests(session, server_name: str, tool_name: str, requests: dict, rounds: int):
    """Responses for one ``InputRequiredResult``, or None for a state-only round (after a short, growing
    pause, as the SDK driver does). One request at a time: the elicitation handler holds a single caller
    context per server. An ``ErrorData`` answer (input this client refuses or does not support) cannot
    be sent back as an input response, so the call stops there."""
    from mcp.client.session import ClientRequestContext  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    from mcp.types import ErrorData  # health: allow PLC0415 -- keep mcp SDK lazy on startup

    if not requests:
        await asyncio.sleep(0.05 * min(rounds, 5))
        return None
    logger.debug("MCP server '%s' requested input for '%s' (round %d): %s",
                 server_name, tool_name, rounds, sorted(requests))
    responses = {}
    for key, request in requests.items():
        ctx = ClientRequestContext(session=session, request_id=key, meta=getattr(request.params, "meta", None))
        answer = await session.dispatch_input_request(ctx, request)
        if isinstance(answer, ErrorData):
            raise RuntimeError(f"MCP server '{server_name}' requested input for '{tool_name}' that this "
                               f"client does not provide ({answer.message}); the server returned no result")
        responses[key] = answer
    return responses


# {"sent": bool} for the running attempt: whether a ``tools/call`` request is out and unanswered right now.
_REQUEST_OUT: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar("mcp_request_out", default=None)


async def _call_tool_answering_input(session, server_name: str, tool_name: str, args: dict, extra: dict):
    """``session.call_tool`` that completes SEP-2322 ``InputRequiredResult`` round-trips (MCP 2026-07-28,
    e.g. a server asking the user to approve the call). Embedded requests run through the session's own sampling/
    elicitation/roots callbacks (``dispatch_input_request``, the table the handshake-era server->client path
    uses), so the user gets the same form, and ``elicitation.enabled: false`` and unattended declines hold.
    The call is re-sent with identical arguments plus the answers and the server's opaque ``request_state``,
    echoed unchanged and never kept past this call: a reconnect replays the call from scratch. Answers go
    only to the server, never to the log or the model. A request for the call's files (``tools.mcp.files``)
    has no ``input_requests`` either, so it is told apart from a state-only round first."""
    responses, state, rounds, uploaded = None, None, 0, False
    files = _files.CURRENT.get() or _files.FileCall()
    request = _REQUEST_OUT.get() or {}
    while True:
        request["sent"] = True
        try:
            result = await session.call_tool(tool_name, arguments=args, input_responses=responses,
                                             request_state=state, allow_input_required=True, **extra)
        except Exception as exc:
            if uploaded and (unknown := files.lost_retry(exc)) is not None:
                return unknown
            raise
        if getattr(result, "result_type", None) != "input_required":
            return result
        if rounds == _MAX_INPUT_REQUIRED_ROUNDS:
            raise RuntimeError(f"MCP server '{server_name}' still required input for '{tool_name}' after "
                               f"{rounds} answered rounds; stopped without a result")
        rounds += 1
        request["sent"] = False  # the server answered; running out of time on the user is not a lost reply
        if files.is_upload_request(result):
            if (failure := await files.upload(result, again=uploaded)) is not None:
                return failure
            uploaded, responses, state = True, None, result.request_state
            continue
        responses = await _answer_input_requests(session, server_name, tool_name, result.input_requests or {}, rounds)
        state = result.request_state
