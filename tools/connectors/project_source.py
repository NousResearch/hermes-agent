"""Read a project's connector source (one named Drive file or folder) under the viewer's own authorization.

A project stores only the reference: the connector, the account that attached it, the object's id and
whether it is a file or a folder. Every read first checks that account under the CURRENT bearer, then asks
for exactly the named object while pinned to that account. A revoked or replaced account, another signed-in
user, a different active account or a Drive-side permission loss all read as unavailable: there is no
cached copy to fall back to and no other account is ever tried.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

DRIVE = "googledrive"
OBJECT_KINDS = ("file", "folder")
# Drive ids are URL-safe base64-ish tokens; anything else could escape the folder query below.
_DRIVE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{10,200}$")
_MAX_FILE_BYTES = 2 * 1024 * 1024
_TEXT_MIMETYPES = ("text/", "application/json", "application/xml", "application/x-yaml")

# (connector, kind) -> (tool, arguments for the named object). The folder read lists only the folder's own
# children; the file read asks for that one file.
_READERS: dict[tuple[str, str], tuple[str, Callable[[str], dict[str, Any]]]] = {
    (DRIVE, "file"): ("GOOGLEDRIVE_DOWNLOAD_FILE", lambda oid: {"file_id": oid}),
    (DRIVE, "folder"): ("GOOGLEDRIVE_FIND_FILE", lambda oid: {"q": f"'{oid}' in parents and trashed = false"}),
}


class SourceUnavailable(Exception):
    """The source cannot be read for this viewer right now; the message says why and what to do."""


@dataclass(frozen=True)
class SourceRead:
    text: str
    account: str


def check_object_ref(connector: str, kind: str, object_id: str) -> None:
    if (connector, kind) not in _READERS:
        raise ValueError(f"unsupported connector source: {connector} {kind}")
    if not _DRIVE_ID_RE.match(object_id or ""):
        raise ValueError(f"not a Drive {kind} id: {object_id!r}")


def _connector_client(client: Any) -> Any:
    if client is not None:
        return client
    from tools.connectors.gateway.client import ConnectorClient

    return ConnectorClient()


def resolve_account(connector: str, account: Optional[str], *, accounts: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    """The viewer's connected account to attach with: named by alias, label or id, or the only one there is."""
    if accounts is None:
        from tools.connectors.gateway.errors import ToolGatewayError
        from tools.connectors.managed import portal_accounts

        try:
            accounts = portal_accounts()
        except ToolGatewayError as exc:
            raise ValueError(f"could not list your connected accounts ({exc.code}); sign in and try again") from exc
    mine = [a for a in accounts if a.get("connector") == connector and not a.get("disabled") and a.get("status") == "active"]
    if account:
        hits = [a for a in mine if account in (a.get("alias"), a.get("connectionId"))] or \
               [a for a in mine if a.get("label") == account]
        if len(hits) == 1:
            return hits[0]
        raise ValueError(f"no single connected {connector} account named '{account}'")
    if len(mine) == 1:
        return mine[0]
    if not mine:
        raise ValueError(f"no connected {connector} account; connect one first")
    raise ValueError(f"{len(mine)} {connector} accounts are connected; name one with --account")


def _account_for_viewer(client: Any, connection_id: str) -> dict[str, Any]:
    from tools.connectors.gateway.errors import ToolGatewayError

    try:
        row = client.account_status(connection_id)
    except ToolGatewayError as exc:
        raise SourceUnavailable(f"could not check the account that attached it ({exc.code})") from exc
    if row is None:
        raise SourceUnavailable("the account that attached it is not connected for you; reconnect it or re-attach the source")
    if row.get("disabled"):
        raise SourceUnavailable("the account that attached it was replaced by a reconnect; re-attach the source")
    if row.get("status") != "active":
        raise SourceUnavailable(f"the account that attached it is {row.get('status')}; reconnect it")
    if not row.get("alias") and not row.get("active"):
        # An unnamed account cannot be pinned on a call; the gateway would use whichever one is active now.
        raise SourceUnavailable("another account is now the active one; name the attaching account or re-attach the source")
    return row


def _delivered_text(client: Any, files: list[Any]) -> str:
    parts = []
    for f in files:
        meta = f if isinstance(f, dict) else f.model_dump()
        if not str(meta.get("mimetype", "")).startswith(_TEXT_MIMETYPES):
            raise SourceUnavailable(f"{meta.get('name')} is not a text file; ask the agent to open it with the connector")
        chunks: list[bytes] = []
        client.get_file(meta["url"], chunks.append, max_bytes=_MAX_FILE_BYTES, deadline=time.monotonic() + 60)
        parts.append(b"".join(chunks).decode("utf-8", errors="replace"))
    return "\n".join(parts)


def _render(kind: str, data: Any) -> str:
    if kind == "folder":
        items = data.get("files") if isinstance(data, dict) else data
        if not isinstance(items, list):
            raise SourceUnavailable("the folder listing came back in an unknown shape")
        lines = [f"- {i.get('name')} ({i.get('mimeType') or i.get('mimetype') or 'file'}, id {i.get('id')})"
                 for i in items if isinstance(i, dict)]
        return "\n".join(lines) or "(empty folder)"
    if isinstance(data, str):
        return data
    if isinstance(data, dict):
        for key in ("content", "text", "body"):
            if isinstance(data.get(key), str):
                return data[key]
    raise SourceUnavailable("the file came back without text content")


def read_source(connector: str, connection_id: str, kind: str, object_id: str, *, client: Any = None) -> SourceRead:
    """Read the named object now, as the viewer, through the attaching account only."""
    from tools.connectors.gateway.errors import ToolGatewayError
    from tools.connectors.gateway.merge import PlannedCall

    check_object_ref(connector, kind, object_id)
    client = _connector_client(client)
    row = _account_for_viewer(client, connection_id)
    alias = row.get("alias")
    tool, build = _READERS[(connector, kind)]
    arguments = build(object_id)
    if alias:
        arguments["connector_alias"] = alias
    try:
        (result,) = client.execute([PlannedCall(0, f"{connector}.{tool}", connector, tool, arguments)])
    except ToolGatewayError as exc:
        raise SourceUnavailable(f"the connector could not be reached ({exc.code})") from exc
    if result.get("error"):
        err = result["error"]
        raise SourceUnavailable(f"the connector refused the read ({err.get('code')}): {err.get('message')}")
    if (result.get("account") or None) != (alias or None):
        raise SourceUnavailable("the read ran under a different account; nothing was attached")
    if result.get("data_use"):
        raise SourceUnavailable("this source requires a no-training route; ask the agent to read it with the connector")
    text = _delivered_text(client, result["files"]) if kind == "file" and result.get("files") else _render(kind, result.get("data"))
    return SourceRead(text=text, account=alias or str(row.get("label") or connection_id))
