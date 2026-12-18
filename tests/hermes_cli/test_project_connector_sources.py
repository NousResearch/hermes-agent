"""Drive project sources: a named object read now, as the viewer, through the attaching account only.

The connector gateway is a local scripted HTTP server keyed by bearer token (each token is one signed-in
viewer); the real ``ConnectorClient`` talks to it over HTTP.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent.context_references import preprocess_context_references
from hermes_cli import projects_db as pdb

FOLDER, BRIEF, SIBLING = "fold_Q3planning01", "file_Q3brief0001", "file_payroll0001"


class ScriptedDrive:
    """Accounts belong to a bearer; each object lists the accounts Drive lets read it."""

    def __init__(self):
        self.accounts = {
            "ca_work": {"owner": "tok-alice", "connector": "googledrive", "status": "active", "alias": "work",
                        "label": "alice@example.test", "active": True, "disabled": False},
        }
        self.objects = {
            BRIEF: {"parent": FOLDER, "name": "brief.md", "text": "Launch on the 14th; budget 40k.", "readers": {"ca_work"}},
            SIBLING: {"parent": "fold_hr00000001", "name": "payroll.csv", "text": "SALARY TABLE", "readers": {"ca_work"}},
        }
        self.folders = {FOLDER: {"readers": {"ca_work"}}}
        self.executed: list[dict] = []

    def row(self, cid):
        a = self.accounts[cid]
        return {"connectionId": cid, "connector": a["connector"], "status": a["status"], "label": a["label"],
                "alias": a["alias"], "active": a["active"], "disabled": a["disabled"],
                "createdAt": "2026-12-01T00:00:00Z", "updatedAt": "2026-12-01T00:00:00Z"}

    def execute(self, bearer, call):
        self.executed.append(call)
        args = dict(call.get("arguments") or {})
        alias = args.pop("connector_alias", None)
        mine = [cid for cid, a in self.accounts.items() if a["owner"] == bearer and a["status"] == "active" and not a["disabled"]]
        cid = next((c for c in mine if self.accounts[c]["alias"] == alias), None) if alias else \
            next((c for c in mine if self.accounts[c]["active"]), None)
        if cid is None:
            return 409, {"code": "CONNECTION_REQUIRED", "message": "connect Google Drive"}
        if call["tool"] == "GOOGLEDRIVE_DOWNLOAD_FILE":
            obj = self.objects.get(args["file_id"])
            if obj is None or cid not in obj["readers"]:
                return 502, {"code": "PROVIDER_ERROR", "message": "File not found or permission denied"}
            data = {"name": obj["name"], "content": obj["text"]}
        else:
            folder = args["q"].split("'")[1]
            if cid not in self.folders.get(folder, {}).get("readers", ()):
                return 502, {"code": "PROVIDER_ERROR", "message": "File not found or permission denied"}
            data = {"files": [{"id": oid, "name": o["name"], "mimeType": "text/plain"}
                              for oid, o in self.objects.items() if o["parent"] == folder and cid in o["readers"]]}
        return 200, {"result": {"connector": call["connector"], "tool": call["tool"], "data": data,
                                "account": self.accounts[cid]["alias"]}}


def serve(drive: ScriptedDrive) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _reply(self, status, body):
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _bearer(self):
            return (self.headers.get("Authorization") or "").removeprefix("Bearer ").strip()

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/api/v1/connectors/accounts":
                return self._reply(200, {"accounts": [drive.row(c) for c, a in drive.accounts.items()
                                                      if a["owner"] == self._bearer()]})
            cid = path.rsplit("/", 1)[-1]
            if path.startswith("/v1/connectors/accounts/") and drive.accounts.get(cid, {}).get("owner") == self._bearer():
                return self._reply(200, drive.row(cid))
            return self._reply(404, {"error": "connection_not_found"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if self.path == "/v1/connectors/execute":
                return self._reply(*drive.execute(self._bearer(), body["call"]))
            return self._reply(404, {"error": "not_found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def drive(monkeypatch):
    d = ScriptedDrive()
    server = serve(d)
    origin = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setenv("CONNECTOR_GATEWAY_URL", origin)
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", origin)
    monkeypatch.setenv("TOOL_GATEWAY_USER_TOKEN", "tok-alice")
    yield d
    server.shutdown()


def test_drive_folder_source_reads_now_and_goes_unavailable_when_access_changes(tmp_path, drive, monkeypatch):
    from tools.connectors.project_source import resolve_account

    acct = resolve_account("googledrive", None)
    with pdb.connect_closing() as conn:
        pid = pdb.create_project(conn, name="Launch", folders=[str(tmp_path)])
        pdb.add_connector_source(conn, pid, connector="googledrive", connection_id=acct["connectionId"],
                                 object_id=FOLDER, object_kind="folder", label="q3-folder")
        pdb.add_connector_source(conn, pid, connector="googledrive", connection_id=acct["connectionId"],
                                 object_id=BRIEF, object_kind="file", label="brief")

    def attach(ref):
        return preprocess_context_references(f"use {ref}", cwd=str(tmp_path), context_length=100_000)

    assert "Launch on the 14th" in attach("@source:brief").message
    listing = attach("@source:q3-folder").message
    assert "brief.md" in listing and "payroll" not in listing  # the named folder only, never a sibling
    assert drive.executed[0]["arguments"]["connector_alias"] == "work"  # pinned to the attaching account

    # Drive-side revocation: no stale copy is served.
    drive.objects[BRIEF]["readers"].clear()
    drive.folders[FOLDER]["readers"].clear()
    for ref in ("@source:brief", "@source:q3-folder"):
        gone = attach(ref)
        assert "Launch on the 14th" not in gone.message and "brief.md" not in gone.message
        assert any("unavailable" in w and "permission denied" in w for w in gone.warnings)

    # The account replaced by a reconnect: unavailable, and the new account is never tried in its place.
    drive.objects[BRIEF]["readers"].add("ca_new")
    drive.accounts["ca_work"]["disabled"] = True
    drive.accounts["ca_new"] = dict(drive.accounts["ca_work"], disabled=False, alias="work2")
    calls = len(drive.executed)
    replaced = attach("@source:brief")
    assert "Launch on the 14th" not in replaced.message and any("replaced" in w for w in replaced.warnings)
    assert len(drive.executed) == calls

    # Another viewer signed in on this machine: the attaching account is not theirs to use.
    drive.accounts["ca_work"]["disabled"] = False
    drive.objects[BRIEF]["readers"].add("ca_work")
    monkeypatch.setenv("TOOL_GATEWAY_USER_TOKEN", "tok-bob")
    other = attach("@source:brief")
    assert "Launch on the 14th" not in other.message and any("not connected for you" in w for w in other.warnings)
    assert len(drive.executed) == calls
