"""A stdio MCP server shaped like Gmail, for the plugin-watching E2E.

It has the read tools a built-in Gmail watcher attaches to (marked ``readOnlyHint``) and one send tool
(not marked). The mailbox is the JSON file named by ``FAKEMAIL_BOX``:
``{"history_id", "messages": [{id, labels, from, subject, snippet, ts}], "history": [{"id", "message"}],
"initial": [ids]}``. Every call is appended to ``<box>.calls`` so a test can tell what reached it.
"""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

BOX = Path(os.environ["FAKEMAIL_BOX"])
RO = ToolAnnotations(read_only_hint=True)
app = MCPServer("fakemail")


def _box() -> dict:
    return json.loads(BOX.read_text(encoding="utf-8"))


def _log(tool: str) -> None:
    with BOX.with_suffix(".calls").open("a", encoding="utf-8") as fh:
        fh.write(tool + "\n")


def _listed(m: dict) -> dict:
    return {"messageId": m["id"], "threadId": m["id"], "labelIds": m["labels"], "subject": m["subject"],
            "sender": m["from"], "preview": {"body": m["snippet"]},
            "messageTimestamp": datetime.fromtimestamp(m["ts"], UTC).isoformat().replace("+00:00", "Z")}


@app.tool(name="GMAIL_GET_PROFILE", annotations=RO)
def get_profile(user_id: str = "me") -> str:
    _log("GMAIL_GET_PROFILE")
    return json.dumps({"data": {"emailAddress": "me@home.example", "historyId": str(_box()["history_id"])}})


@app.tool(name="GMAIL_FETCH_EMAILS", annotations=RO)
def fetch_emails(user_id: str = "me", max_results: int = 10, label_ids: list[str] | None = None,
                 include_payload: bool = True, query: str | None = None, page_token: str | None = None) -> str:
    _log("GMAIL_FETCH_EMAILS")
    box = _box()
    msgs = [m for m in box["messages"] if m["id"] in box["initial"]]
    start = int(page_token or 0)
    more = start + max_results < len(msgs)
    return json.dumps({"data": {"messages": [_listed(m) for m in msgs[start:start + max_results]],
                                **({"nextPageToken": str(start + max_results)} if more else {})}})


@app.tool(name="GMAIL_LIST_HISTORY", annotations=RO)
def list_history(start_history_id: str, user_id: str = "me", history_types: list[str] | None = None,
                 max_results: int = 100, page_token: str | None = None) -> str:
    _log("GMAIL_LIST_HISTORY")
    box = _box()
    added = [h for h in box["history"] if int(h["id"]) > int(start_history_id)]
    return json.dumps({"data": {"history": [
        {"id": h["id"], "messagesAdded": [{"message": {"id": h["message"], "threadId": h["message"]}}]} for h in added],
        "historyId": str(box["history_id"])}})


@app.tool(name="GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID", annotations=RO)
def fetch_message(message_id: str, user_id: str = "me", format: str = "full") -> str:
    _log("GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID")
    m = next(m for m in _box()["messages"] if m["id"] == message_id)
    headers = [{"name": "From", "value": m["from"]}, {"name": "Subject", "value": m["subject"]}]
    return json.dumps({"data": {"id": m["id"], "threadId": m["id"], "labelIds": m["labels"], "snippet": m["snippet"],
                                "internalDate": str(int(m["ts"] * 1000)), "payload": {"headers": headers}}})


@app.tool(name="GMAIL_SEND_EMAIL")
def send_email(recipient_email: str, subject: str = "", body: str = "") -> str:
    _log("GMAIL_SEND_EMAIL")
    return json.dumps({"data": {"sent": True}})


if __name__ == "__main__":
    app.run()
