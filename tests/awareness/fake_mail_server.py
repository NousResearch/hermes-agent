"""A stdio MCP server shaped like Gmail, for watching tests and live runs.

The mailbox is the JSON file named by ``FAKEMAIL_BOX``: ``{"messages": [{id, labels, from, subject, text,
headers, ts}]}``; a message's place in the list is its history id. ``{"down": true}`` makes every read fail.
Every call is appended to ``<box>.calls``. The send tool is not marked read-only.
"""

import json
import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

BOX = Path(os.environ["FAKEMAIL_BOX"])
RO = ToolAnnotations(read_only_hint=True)
app = MCPServer("fakemail")


def _messages(tool: str) -> list[dict]:
    with BOX.with_suffix(".calls").open("a", encoding="utf-8") as calls:
        calls.write(tool + "\n")
    box = json.loads(BOX.read_text(encoding="utf-8"))
    if box.get("down"):
        raise RuntimeError("mail server is down")
    return box["messages"]


@app.tool(name="GMAIL_GET_PROFILE", annotations=RO)
def get_profile(user_id: str = "me") -> str:
    return json.dumps({"data": {"historyId": str(len(_messages("GMAIL_GET_PROFILE")))}})


@app.tool(name="GMAIL_LIST_HISTORY", annotations=RO)
def list_history(start_history_id: str, user_id: str = "me", history_types: list[str] | None = None,
                 max_results: int = 100, page_token: str | None = None) -> str:
    messages = _messages("GMAIL_LIST_HISTORY")
    added = [{"id": str(n), "messagesAdded": [{"message": {"id": m["id"], "threadId": m["id"], "labelIds": m["labels"]}}]}
             for n, m in enumerate(messages, 1) if n > int(start_history_id)]
    return json.dumps({"data": {"history": added, "historyId": str(len(messages))}})


@app.tool(name="GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID", annotations=RO)
def fetch_message(message_id: str, user_id: str = "me", format: str = "full") -> str:
    m = next(m for m in _messages("GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID") if m["id"] == message_id)
    headers = [{"name": name, "value": value} for name, value in
               {"From": m["from"], "Subject": m["subject"], **m.get("headers", {})}.items()]
    return json.dumps({"data": {"id": m["id"], "threadId": m["id"], "labelIds": m["labels"], "messageText": m["text"],
                                "internalDate": str(int(m["ts"] * 1000)), "payload": {"headers": headers}}})


@app.tool(name="GMAIL_SEND_EMAIL")
def send_email(recipient_email: str, subject: str = "", body: str = "") -> str:
    _messages("GMAIL_SEND_EMAIL")
    return json.dumps({"data": {"sent": True}})


if __name__ == "__main__":
    app.run()
