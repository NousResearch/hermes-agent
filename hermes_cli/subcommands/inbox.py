"""``hermes inbox``: what waits for the user's answer across their chats, and answering it."""

from __future__ import annotations

import json
import sys


def build_inbox_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "inbox", help="List what waits for your answer across your chats, and answer it",
        description="Questions, approvals, turns a restart cut off and blocked board cards of this profile, "
                    "the oldest one that holds work up first. The answer goes to the chat that asked, which "
                    "then goes on.")
    parser.add_argument("--json", action="store_true", help="Print the list as JSON")
    parser.set_defaults(func=cmd_inbox, inbox_action=None)
    verbs = parser.add_subparsers(dest="inbox_action")
    answer = verbs.add_parser("answer", help="Answer one item")
    answer.add_argument("id", help="The id `hermes inbox` shows")
    answer.add_argument("text", nargs="+", help="An option's number or label (several apart by commas where the question takes several), or your own words")
    dismiss = verbs.add_parser("dismiss", help="Drop a question without answering it; its chat is told nothing")
    dismiss.add_argument("id", help="The id `hermes inbox` shows")


async def _call(method, **params):
    import os

    from hermes_cli.gateway_client import GatewayClientError, connect_gateway
    if os.environ.get("HERMES_TUI_GATEWAY_URL", "").strip():
        # A gateway named by URL gets no ticket bound to this profile, so the request names it.
        from hermes_cli.gateway_runtime import gateway_profile_home
        from hermes_constants import get_hermes_home, profile_name_for_home
        params["profile"] = profile_name_for_home(gateway_profile_home(get_hermes_home()))
        if not params["profile"]:
            raise GatewayClientError("This Hermes home is no profile, so the gateway cannot tell whose inbox to open")
    async with connect_gateway() as client:
        return await client.rpc(method, **params)


def _print_list(as_json: bool) -> int:
    import asyncio

    from gateway.needs_you.chat_command import render
    from gateway.needs_you.listing import Item
    rows = asyncio.run(_call("inbox.list", limit=1)).get("waiting")
    if rows is None:
        print("Error: the running gateway is older than this command. Restart it after the update.", file=sys.stderr)
        return 1
    if as_json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    print(render([Item.from_row(row) for row in rows], command="hermes inbox"))
    return 0


def _print_outcome(params) -> int:
    import asyncio

    from agent.i18n import t
    from agent.turn_lineage import launched_by_hermes_turn
    from gateway.needs_you.chat_command import outcome_text
    if launched_by_hermes_turn():
        # An answer is the user's word, and can be an approval.
        print(t("gateway.inbox.not_an_agent"), file=sys.stderr)
        return 1
    result = asyncio.run(_call("inbox.answer", **params))
    done = result["status"] in ("answered", "dismissed")
    print(outcome_text(result), file=sys.stdout if done else sys.stderr)
    return 0 if done else 1


def cmd_inbox(args) -> int:
    from websockets.exceptions import WebSocketException

    from hermes_cli.gateway_client import GatewayClientError
    requests = {"answer": lambda: {"id": args.id, "answer": " ".join(args.text)},
                "dismiss": lambda: {"id": args.id, "dismiss": True}}
    try:
        if args.inbox_action is None:
            return _print_list(args.json)
        return _print_outcome(requests[args.inbox_action]())
    except (GatewayClientError, OSError, TimeoutError, WebSocketException) as exc:
        message = str(exc) if isinstance(exc, GatewayClientError) else "Gateway connection/read failed"
        print("Error: " + message, file=sys.stderr)
        return 1
