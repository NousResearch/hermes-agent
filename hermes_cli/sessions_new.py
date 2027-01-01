"""``hermes sessions new``: open a chat from the command line and send its first message.

The chat is an ordinary visible chat — session label ``cli``, what the app's own chats are created
with, not the hidden ``oneshot`` of a plain one-shot run — of the agent whose profile this is
(``-p/--profile``), with the model and reasoning effort given here. It talks to the session
authority in-process, like ``hermes chat`` (no child process, no argv re-parsing): the foreground
run is ``gateway_chat.launch_from_args`` with this module's emitter, and ``--background`` creates
the session, submits the prompt and waits for its admission receipt before returning, so the turn
is proven admitted and goes on running at the gateway.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
import uuid
from pathlib import Path


def _message(args) -> str:
    """The first message: the parser hands it over as the positional words."""
    message = args.message
    return " ".join(message) if isinstance(message, (list, tuple)) else str(message)


def _surface(args) -> str:
    """The session label the gateway will create the chat with (``desktop`` is its ``gui``)."""
    from agent.session_source import create_surface

    return create_surface(args.source or "cli")


def launch_args(args, message: str) -> argparse.Namespace:
    """The launch namespace ``gateway_chat`` reads: a new, quiet, finite chat with these flags."""
    return argparse.Namespace(
        query=message, source=_surface(args), model=getattr(args, "model", None),
        reasoning=getattr(args, "reasoning", None), yolo=getattr(args, "yolo", False),
        in_dir=getattr(args, "in_dir", None),
        # Finite and quiet; never a resume, a named continuation, or a reused launch key.
        quiet=True, oneshot_exit=True, oneshot=None, resume=None, continue_last=None,
        create_if_missing=False, api_key=None, usage_file=None)


class _Emitter:
    """The emitter contract ``gateway_chat`` calls, rendered for a terminal or for ``--json``."""

    def __init__(self, *, source: str, as_json: bool) -> None:
        self.source = source
        self.as_json = as_json
        self.session_id = ""

    def bind_session(self, session_id: str) -> None:
        self.session_id = session_id or self.session_id

    def on_tool_progress(self, *_args, **_kwargs) -> None:
        """A ``sessions new`` run shows the reply, not the tool feed."""

    def on_text_delta(self, _text) -> None:
        """The settled result's text is the reply; deltas are not printed live."""

    def emit_result(self, result, session_id: str = "", exit_code: int = 0) -> int:
        self.session_id = session_id or self.session_id
        exit_code = exit_code or (1 if result.get("failed") else 0)
        text = result.get("final_response") or result.get("text") or ""
        error = result.get("error") or ("interrupted" if result.get("interrupted") else "")
        if self.as_json:
            payload = {"session_id": self.session_id, "source": self.source, "response": text,
                       "exit_code": exit_code}
            if error:
                payload["error"] = str(error)
            print(json.dumps(payload, ensure_ascii=False))
        else:
            if text:
                print(text)
            if error and "completed" in result:
                # A turn the gateway settled as failed (its committed result); a launch refused
                # before the turn was admitted already printed its own ``Error:`` line.
                print(f"Error: {error}", file=sys.stderr)
        return exit_code


def _report(args, session_id: str) -> int:
    if args.json:
        print(json.dumps({"session_id": session_id, "source": _surface(args), "background": True},
                         ensure_ascii=False))
    print("Session: " + session_id, file=sys.stderr, flush=True)
    return 0


def _preflight(launch) -> None:
    """What ``launch_from_args`` checks before a chat connects — ``--background`` dials the gateway
    itself, so it runs the same option and provider checks first."""
    from hermes_cli.gateway_chat import validate_options
    from hermes_cli.gateway_chat_startup import ensure_launch_provider
    from hermes_cli.gateway_client import GatewayClientError
    from hermes_cli.process_identity import register_self

    validate_options(launch)
    register_self("cli")
    with contextlib.redirect_stdout(sys.stderr):
        try:
            configured = ensure_launch_provider(launch)
        except SystemExit:
            configured = False
    if not configured:
        raise GatewayClientError("credentials or agent init failed")


async def _background(args, launch) -> int:
    """Create the session, submit the prompt, and return once the owner has admitted the turn."""
    from agent.turn_lineage import launched_by_hermes_turn
    from hermes_cli.gateway_chat import create_gateway_session
    from hermes_cli.gateway_client import GatewayClientError, connect_gateway

    async with connect_gateway(sessions_only=True) as client:
        description = await client.rpc("runtime.describe")
        session = await create_gateway_session(client, launch, description, oneshot=True)
        session_id = session["stored_session_id"]
        if warning := (session.get("info") or {}).get("config_warning"):
            print(f"Warning: {warning}", file=sys.stderr)
        receipt = await client.rpc(
            "prompt.submit", session_id=session_id, input_id=uuid.uuid4().hex, text=launch.query,
            finite=True, **({"hermes_launched": True} if launched_by_hermes_turn() else {}))
    if not (receipt or {}).get("admission_id"):
        raise GatewayClientError(f"the gateway did not admit the message for session {session_id}")
    return _report(args, session_id)


def _error_report(args, surface: str, reason: str, exit_code: int) -> None:
    """``--json`` keeps stdout one JSON object even when the command failed before a turn."""
    if not args.json:
        return
    payload = {"session_id": "", "source": surface, "exit_code": exit_code, "error": reason}
    if args.background:
        payload["background"] = True
    print(json.dumps(payload, ensure_ascii=False))


def cmd_new(args) -> int:
    """``hermes sessions new`` handler."""
    message = _message(args)
    if not message.strip():
        print("Error: a message for the new chat is required.", file=sys.stderr)
        return 2
    if getattr(args, "in_dir", None) and not Path(args.in_dir).expanduser().is_dir():
        print(f"Error: --in {args.in_dir}: no such directory", file=sys.stderr)
        return 2
    surface = _surface(args)
    if args.background and surface == "oneshot":
        print("Error: an oneshot session cancels its turn when the client disconnects; "
              "use --source cli or tool with --background.", file=sys.stderr)
        return 2
    from websockets.exceptions import WebSocketException
    from hermes_cli.gateway_client import GatewayClientError

    launch = launch_args(args, message)
    try:
        from hermes_cli.gateway_chat import bypass_launch
        if not bypass_launch(launch):
            # Consent belongs before discovery/admission, even with --yolo — the guard the chat
            # launcher runs for an explicit -m/--model or --provider.
            from hermes_cli.main import _confirm_startup_expensive_model_override
            _confirm_startup_expensive_model_override(launch)
        if args.background:
            _preflight(launch)
            return asyncio.run(_background(args, launch))
        from hermes_cli.gateway_chat import launch_from_args
        return launch_from_args(launch, emitter=_Emitter(source=surface, as_json=args.json))
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) and exc.code else 1
        if args.json:
            _error_report(args, surface, "model override refused", code)
        return code
    except (GatewayClientError, OSError, TimeoutError, WebSocketException) as exc:
        reason = str(exc) if isinstance(exc, GatewayClientError) else "Gateway connection/read failed"
        print("Error: " + reason, file=sys.stderr)
        _error_report(args, surface, reason, 1)
        return 1
    except KeyboardInterrupt:
        print("Detached; accepted work continues at the gateway.", file=sys.stderr)
        _error_report(args, surface, "interrupted", 130)
        return 130
