"""A stdio MCP server shaped like an issue tracker no built-in watcher knows, for the authored-watcher E2E.

Two read tools (marked ``readOnlyHint``) and one write tool (not marked). The tracker is the JSON file
named by ``FAKEISSUES_BOX``: ``{"issues": [{id, title, body, author, state, updated}]}`` (``updated`` is
ISO 8601). Every call is appended to ``<box>.calls`` so a test can tell what reached it.
"""

import json
import os
from datetime import datetime
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

BOX = Path(os.environ["FAKEISSUES_BOX"])
RO = ToolAnnotations(read_only_hint=True)
app = MCPServer("fakeissues")


def _box() -> dict:
    return json.loads(BOX.read_text(encoding="utf-8"))


def _log(tool: str, args: dict) -> None:
    with BOX.with_suffix(".calls").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"tool": tool, "args": args}) + "\n")


@app.tool(name="list_issues", annotations=RO)
def list_issues(updated_after: str | None = None, limit: int = 50) -> str:
    """List issues assigned to the user, most recently updated first; updated_after (ISO 8601) keeps
    only issues changed after that time."""
    _log("list_issues", {"updated_after": updated_after, "limit": limit})
    since = datetime.fromisoformat(updated_after) if updated_after else None
    issues = [i for i in _box()["issues"] if since is None or datetime.fromisoformat(i["updated"]) > since]
    issues.sort(key=lambda i: i["updated"], reverse=True)
    return json.dumps({"result": {"issues": [
        {"key": i["id"], "summary": i["title"], "body": i["body"], "reporter": {"display": i["author"]},
         "state": i["state"], "updated_at": i["updated"], "link": f"https://issues.example/{i['id']}"}
        for i in issues[:limit]]}})


@app.tool(name="get_issue", annotations=RO)
def get_issue(key: str) -> str:
    """One issue by its key."""
    _log("get_issue", {"key": key})
    issue = next(i for i in _box()["issues"] if i["id"] == key)
    return json.dumps({"result": issue})


@app.tool(name="create_issue")
def create_issue(title: str, body: str = "") -> str:
    """Create an issue."""
    _log("create_issue", {"title": title})
    return json.dumps({"created": True})


if __name__ == "__main__":
    app.run()
