"""Project a gateway connection operation onto one-shot editor permissions."""
from __future__ import annotations

import logging
import time
import uuid

import acp
from acp.schema import AllowedOutcome, PermissionOption

from hermes_cli.gateway_client import GatewayClientError

logger = logging.getLogger(__name__)


def _card(row):
    # Only the gateway's display-ready launch fields. Never forward a connection
    # snapshot: it can contain authorization links and credential prompts.
    launch = row.get("launch") or {}
    if (row["kind"] != "mcp" or row["action"] not in {"install", "enable", "disable", "remove"}
            or row.get("required_env") or row.get("connect_url")
            or launch.get("kind") not in {"stdio", "remote"} or not launch.get("target")):
        return None
    action = "update" if row.get("update") else row["action"]
    title = f"{action.capitalize()} MCP server {row['name']} ({launch['kind']})"
    details = [launch["target"]]
    if launch.get("previous_target"):
        details.insert(0, "Previously: " + launch["previous_target"])
    if launch.get("cwd"):
        details.append("Working directory: " + launch["cwd"])
    if launch.get("env"):
        details.append("Environment names: " + ", ".join(launch["env"]))
    text = "\n".join(details)
    return acp.update_tool_call(
        f"connection-{uuid.uuid4().hex}", title=title, kind="other", status="pending",
        content=[acp.tool_content(acp.text_block(text))], raw_input={"command": text})


async def answer_connection(gateway, session_id, op_id, ask):
    """Re-read on both sides of the editor wait. A replay is not permission to retry a failed row."""
    params = {"owner": {"type": "session", "session_id": session_id}, "op_id": op_id}
    options = [PermissionOption(option_id="allow_once", kind="allow_once", name="Allow once"),
               PermissionOption(option_id="deny", kind="reject_once", name="Deny")]
    try:
        snapshot = await gateway.rpc("connectors.operation.status", **params)
        if snapshot["settled"] or snapshot["deadline_at"] <= time.time():
            return
        answers = []
        for row in snapshot["targets"]:
            if row.get("resolved") or row["state"] != "pending":
                continue
            status = "skipped"
            card = _card(row)
            if card is not None:
                try:
                    response = await ask(card, options)
                    outcome = getattr(response, "outcome", None)
                    if isinstance(outcome, AllowedOutcome) and outcome.option_id == "allow_once":
                        status = "approved"
                except (acp.RequestError, ValueError):
                    # Editors without permission support cannot grant consent.
                    logger.info("ACP editor could not answer connection request")
            answers.append({"name": row["name"], "status": status})

        current = await gateway.rpc("connectors.operation.status", **params)
        if current["settled"] or current["deadline_at"] <= time.time():
            return
        # The owner interprets approval of a failed row as Try again. Never
        # apply an old choice to a changed operation.
        if current["seq"] != snapshot["seq"]:
            answers = []
        # Another viewer may already be running an approved local action.
        if any(row["state"] == "initiated" and row["kind"] == "mcp" and not row.get("connect_url")
               for row in current["targets"]):
            return
        # Continue releases rows requiring a richer UI (OAuth, forms, catalog, display).
        await gateway.rpc("connection.respond", **params, result={"targets": answers, "settled_by": "continue"})
    except (GatewayClientError, OSError):
        # A different viewer can close the operation between any two RPCs.
        logger.info("ACP connection operation unavailable")
