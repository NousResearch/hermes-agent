"""Tests for Google Workspace gws bridge and CLI wrapper."""

import importlib.util
import json
import os
import subprocess
import sys
import types
from datetime import datetime, timedelta, timezone, UTC
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


BRIDGE_PATH = (
    Path(__file__).resolve().parents[2]
    / "optional-skills/productivity/google-workspace/scripts/gws_bridge.py"
)
API_PATH = (
    Path(__file__).resolve().parents[2]
    / "optional-skills/productivity/google-workspace/scripts/google_api.py"
)


@pytest.fixture
def bridge_module(monkeypatch, tmp_path):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    spec = importlib.util.spec_from_file_location("gws_bridge_test", BRIDGE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def api_module(monkeypatch, tmp_path):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    spec = importlib.util.spec_from_file_location("gws_api_test", API_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    # Ensure the gws CLI code path is taken even when the binary isn't
    # installed (CI).  Without this, calendar_list() falls through to the
    # Python SDK path which imports ``googleapiclient`` — not in deps.
    module._gws_binary = lambda: "/usr/bin/gws"
    # Bypass authentication check — no real token file in CI.
    module._ensure_authenticated = lambda: None
    return module


def _write_token(path: Path, *, token="ya29.test", expiry=None, **extra):
    data = {
        "token": token,
        "refresh_token": "1//refresh",
        "client_id": "123.apps.googleusercontent.com",
        "client_secret": "secret",
        "token_uri": "https://oauth2.googleapis.com/token",
        **extra,
    }
    if expiry is not None:
        data["expiry"] = expiry
    path.write_text(json.dumps(data), encoding="utf-8")


def test_bridge_main_injects_token_env(bridge_module, tmp_path):
    """main() sets GOOGLE_WORKSPACE_CLI_TOKEN in subprocess env."""
    future = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    token_path = bridge_module.get_token_path()
    _write_token(token_path, token="ya29.injected", expiry=future)

    captured = {}

    def capture_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env", {})
        return MagicMock(returncode=0)

    with patch.object(sys, "argv", ["gws_bridge.py", "gmail", "+triage"]):
        with patch.object(subprocess, "run", side_effect=capture_run):
            with pytest.raises(SystemExit):
                bridge_module.main()

    assert captured["env"]["GOOGLE_WORKSPACE_CLI_TOKEN"] == "ya29.injected"
    assert captured["cmd"] == ["gws", "gmail", "+triage"]


def test_api_calendar_list_uses_events_list(api_module):
    """calendar_list calls _run_gws with events list + params."""
    captured = {}

    def capture_run(cmd, **kwargs):
        captured["cmd"] = cmd
        return MagicMock(returncode=0, stdout="{}", stderr="")

    args = api_module.argparse.Namespace(
        start="", end="", max=25, calendar="primary", func=api_module.calendar_list,
    )

    with patch.object(api_module.subprocess, "run", side_effect=capture_run):
        api_module.calendar_list(args)

    cmd = captured["cmd"]
    # _gws_binary() returns "/usr/bin/gws", so cmd[0] is that binary
    assert cmd[0] == "/usr/bin/gws"
    assert "calendar" in cmd
    assert "events" in cmd
    assert "list" in cmd
    assert "--params" in cmd
    params = json.loads(cmd[cmd.index("--params") + 1])
    assert "timeMin" in params
    assert "timeMax" in params
    assert params["calendarId"] == "primary"












def test_api_get_credentials_refresh_persists_authorized_user_type(api_module, monkeypatch):
    token_path = api_module.TOKEN_PATH
    _write_token(token_path, token="ya29.old")
    token_path.chmod(0o644)

    class FakeCredentials:
        def __init__(self):
            self.expired = True
            self.refresh_token = "1//refresh"
            self.valid = True

        def refresh(self, request):
            self.expired = False

        def to_json(self):
            return json.dumps({
                "token": "ya29.refreshed",
                "refresh_token": "1//refresh",
                "client_id": "123.apps.googleusercontent.com",
                "client_secret": "secret",
                "token_uri": "https://oauth2.googleapis.com/token",
            })

    class FakeCredentialsModule:
        @staticmethod
        def from_authorized_user_file(filename, scopes):
            assert filename == str(token_path)
            assert scopes == api_module.SCOPES
            return FakeCredentials()

    google_module = types.ModuleType("google")
    oauth2_module = types.ModuleType("google.oauth2")
    credentials_module = types.ModuleType("google.oauth2.credentials")
    credentials_module.Credentials = FakeCredentialsModule
    transport_module = types.ModuleType("google.auth.transport")
    requests_module = types.ModuleType("google.auth.transport.requests")
    requests_module.Request = lambda: object()

    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.oauth2", oauth2_module)
    monkeypatch.setitem(sys.modules, "google.oauth2.credentials", credentials_module)
    monkeypatch.setitem(sys.modules, "google.auth.transport", transport_module)
    monkeypatch.setitem(sys.modules, "google.auth.transport.requests", requests_module)

    creds = api_module.get_credentials()

    saved = json.loads(token_path.read_text(encoding="utf-8-sig"))
    assert isinstance(creds, FakeCredentials)
    assert saved["token"] == "ya29.refreshed"
    assert saved["type"] == "authorized_user"
    if os.name == "posix":
        assert token_path.stat().st_mode & 0o777 == 0o600


class _FakeDriveFiles:
    """Minimal Drive v3 files() resource: records create bodies, serves metadata."""

    def __init__(self, files):
        self.files = files
        self.created = []
        self.media_requests = []
        self.get_requests = []
        self.updated = []

    def _exec(self, value):
        return types.SimpleNamespace(execute=lambda: value, headers={})

    def get(self, fileId, fields=None):
        request = self._exec(self.files[fileId])
        self.get_requests.append((fileId, request.headers))
        return request

    def update(self, fileId, body, fields=None):
        self.updated.append((fileId, body))
        return self._exec({"id": fileId, "webViewLink": "https://d/x", **body})

    def create(self, body, media_body=None, fields=None):
        self.created.append(body)
        return self._exec({"id": "new1", **body})

    def get_media(self, fileId):
        request = types.SimpleNamespace(headers={})
        self.media_requests.append(("get_media", fileId, request.headers))
        return request

    def export_media(self, fileId, mimeType):
        request = types.SimpleNamespace(headers={})
        self.media_requests.append(("export_media", fileId, request.headers))
        return request


def _install_fake_drive(api_module, monkeypatch, files):
    drive = _FakeDriveFiles(files)
    monkeypatch.setattr(api_module, "_gws_binary", lambda: None)
    monkeypatch.setattr(
        api_module, "build_service",
        lambda api, version: types.SimpleNamespace(files=lambda: drive),
    )

    class _Download:
        def __init__(self, fh, request):
            fh.write(repr(request).encode())

        def next_chunk(self):
            return None, True

    http = types.ModuleType("googleapiclient.http")
    http.MediaFileUpload = lambda path, mimetype=None, resumable=False: (path, mimetype)
    http.MediaIoBaseDownload = _Download
    monkeypatch.setitem(sys.modules, "googleapiclient", types.ModuleType("googleapiclient"))
    monkeypatch.setitem(sys.modules, "googleapiclient.http", http)
    return drive


def test_drive_upload_convert_imports_as_native_type(api_module, monkeypatch, tmp_path, capsys):
    """--convert asks Drive to import an Office/CSV file as its native Google
    type; a format Drive can't import fails loudly instead of uploading raw."""
    drive = _install_fake_drive(api_module, monkeypatch, {})
    src = tmp_path / "budget.xlsx"
    src.write_bytes(b"PK")
    base = dict(name="", parent="", mime_type="", convert=True)

    api_module.drive_upload(types.SimpleNamespace(path=str(src), **base))
    assert drive.created[-1] == {
        "name": "budget",
        "mimeType": "application/vnd.google-apps.spreadsheet",
    }

    png = tmp_path / "logo.png"
    png.write_bytes(b"\x89PNG")
    with pytest.raises(SystemExit):
        api_module.drive_upload(types.SimpleNamespace(path=str(png), **base))
    assert len(drive.created) == 1
    assert "--convert" in capsys.readouterr().err


def test_drive_download_follows_shortcut_to_its_target(api_module, monkeypatch, tmp_path, capsys):
    """A shortcut has no content of its own: download fetches the target's
    bytes (exporting a native target) instead of erroring on the shortcut."""
    drive = _install_fake_drive(api_module, monkeypatch, {
        "sc1": {
            "id": "sc1", "name": "Plan", "mimeType": "application/vnd.google-apps.shortcut",
            "shortcutDetails": {"targetId": "doc9"},
        },
        "doc9": {"id": "doc9", "name": "Plan", "mimeType": "application/vnd.google-apps.document"},
    })
    out = tmp_path / "plan.pdf"
    api_module.drive_download(types.SimpleNamespace(file_id="sc1", output=str(out), export_mime=""))
    assert drive.media_requests == [("export_media", "doc9", {})]
    assert json.loads(capsys.readouterr().out)["id"] == "doc9"


def test_drive_download_carries_link_shared_targets_resource_key(api_module, monkeypatch, tmp_path):
    """A shortcut to a link-shared file carries the target's resourceKey; the
    target lookup and the download both send it, or Drive says "not found"."""
    drive = _install_fake_drive(api_module, monkeypatch, {
        "sc2": {
            "id": "sc2", "name": "Scan", "mimeType": "application/vnd.google-apps.shortcut",
            "shortcutDetails": {"targetId": "pdf7", "targetResourceKey": "0-abc"},
        },
        "pdf7": {"id": "pdf7", "name": "Scan.pdf", "mimeType": "application/pdf"},
    })
    api_module.drive_download(types.SimpleNamespace(file_id="sc2", output=str(tmp_path / "s.pdf"), export_mime=""))
    key = {"X-Goog-Drive-Resource-Keys": "pdf7/0-abc"}
    assert drive.get_requests[-1] == ("pdf7", key)
    assert drive.media_requests == [("get_media", "pdf7", key)]


@pytest.mark.parametrize("backend", ["gws", "python"])
def test_drive_rename_updates_only_the_name(api_module, monkeypatch, capsys, backend):
    """rename sends a name-only update for the same file ID on either backend."""
    drive = _install_fake_drive(api_module, monkeypatch, {})
    calls = []
    if backend == "gws":
        monkeypatch.setattr(api_module, "_gws_binary", lambda: "gws")
        monkeypatch.setattr(
            api_module, "_run_gws",
            lambda cmd, params=None, body=None: calls.append((cmd, params, body))
            or {"id": params["fileId"], "name": body["name"], "webViewLink": "https://d/x"},
        )
    api_module.drive_rename(types.SimpleNamespace(file_id="f1", name="Q3 plan"))
    if backend == "gws":
        assert calls == [(["drive", "files", "update"],
                          {"fileId": "f1", "fields": "id, name, webViewLink"}, {"name": "Q3 plan"})]
    else:
        assert drive.updated == [("f1", {"name": "Q3 plan"})]
    out = json.loads(capsys.readouterr().out)
    assert (out["status"], out["id"], out["name"]) == ("renamed", "f1", "Q3 plan")


def test_docs_add_tab_sends_add_document_tab_and_reports_new_id(api_module, monkeypatch, capsys):
    """add-tab is one addDocumentTab request carrying only the placement asked
    for, and reports the tabId Docs assigned so later writes can target it."""
    calls = []

    def fake_gws(parts, params=None, body=None):
        calls.append((parts, params, body))
        return {"replies": [{"addDocumentTab": {"tabProperties": {"tabId": "t.new", "title": "Notes"}}}]}

    monkeypatch.setattr(api_module, "_run_gws", fake_gws)
    api_module.docs_add_tab(types.SimpleNamespace(doc_id="doc1", title="Notes", parent="t.0", index=None))
    parts, params, body = calls[-1]
    assert parts == ["docs", "documents", "batchUpdate"] and params == {"documentId": "doc1"}
    assert body == {"requests": [{"addDocumentTab": {"tabProperties": {"title": "Notes", "parentTabId": "t.0"}}}]}
    assert json.loads(capsys.readouterr().out)["tabId"] == "t.new"


def test_gmail_search_empty_result_prints_json_array(
    api_module: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Python-fallback empty search prints [] like the gws path (#131711)."""
    service = MagicMock()
    service.users().messages().list().execute.return_value = {"resultSizeEstimate": 0}
    monkeypatch.setattr(api_module, "_gws_binary", lambda: None)
    monkeypatch.setattr(api_module, "build_service", lambda *_args: service)

    api_module.gmail_search(api_module.argparse.Namespace(query="is:unread", max=10))

    assert json.loads(capsys.readouterr().out) == []


def _tabbed_doc():
    """A Doc with two tabs (one nested), as the Docs API returns with includeTabsContent."""
    def body(text):
        return {"content": [
            {"endIndex": len(text) + 2,
             "paragraph": {"elements": [{"textRun": {"content": text + "\n"}}]}},
        ]}
    return {
        "title": "Tabbed",
        "documentId": "doc1",
        "tabs": [
            {
                "tabProperties": {"tabId": "t.0", "title": "First"},
                "documentTab": {"body": body("alpha")},
                "childTabs": [
                    {
                        "tabProperties": {"tabId": "t.0.a", "title": "Nested"},
                        "documentTab": {"body": body("beta")},
                    }
                ],
            },
            {
                "tabProperties": {"tabId": "t.1", "title": "Second"},
                "documentTab": {"body": body("gamma")},
            },
        ],
    }


def test_docs_get_returns_every_tab_of_a_tabbed_doc(api_module, monkeypatch, capsys):
    """A multi-tab Doc must not lose tab content: reads traverse the tabs tree
    (preorder, nested tabs included) instead of only the legacy top-level body."""
    monkeypatch.setattr(
        api_module, "_run_gws",
        lambda parts, params=None, body=None: _tabbed_doc(),
    )
    args = types.SimpleNamespace(doc_id="doc1", tab=None)
    api_module.docs_get(args)
    result = json.loads(capsys.readouterr().out)
    tabs = {t["tabId"]: t for t in result["tabs"]}
    assert set(tabs) == {"t.0", "t.0.a", "t.1"}
    assert tabs["t.0.a"]["body"] == "beta\n"
    assert tabs["t.0.a"]["level"] == 1
    # Multi-tab docs have no single merged "body" — index spaces are independent.
    assert "body" not in result


def test_docs_append_carries_tab_id_and_refuses_ambiguous_writes(api_module, monkeypatch, capsys):
    """Each tab has its own index space, so a write must target exactly one tab:
    the insert location carries the tabId, and an un-targeted write against a
    multi-tab doc errors instead of silently landing in the first tab."""
    monkeypatch.setattr(
        api_module, "_run_gws",
        lambda parts, params=None, body=None: _tabbed_doc(),
    )
    sent = {}
    monkeypatch.setattr(
        api_module, "_docs_insert_text",
        lambda doc_id, text, index, tab_id=None: sent.update(
            {"doc_id": doc_id, "index": index, "tab_id": tab_id}
        ),
    )

    api_module.docs_append(types.SimpleNamespace(doc_id="doc1", text="more", tab="t.1"))
    assert sent["tab_id"] == "t.1"
    assert sent["index"] == len("gamma") + 1  # endIndex - 1 within THAT tab's space
    capsys.readouterr()

    with pytest.raises(SystemExit):
        api_module.docs_append(types.SimpleNamespace(doc_id="doc1", text="more", tab=None))
    err = json.loads(capsys.readouterr().err)
    assert "tabs" in err and len(err["tabs"]) == 3


def test_docs_get_renders_tables_in_document_order(api_module, monkeypatch, capsys):
    """Tables are StructuralElements with a full body per cell; a paragraph-only
    walk drops them. Each row becomes one pipe-delimited line, in place, with
    multi-paragraph and nested-table cells flattened onto that line."""
    def para(text):
        return {"paragraph": {"elements": [{"textRun": {"content": text + "\n"}}]}}

    def cell(*elements):
        return {"content": list(elements)}

    nested = {"table": {"tableRows": [{"tableCells": [cell(para("n1")), cell(para("n2"))]}]}}
    doc = {
        "title": "T", "documentId": "d",
        "body": {"content": [
            para("before"),
            {"table": {"tableRows": [
                {"tableCells": [cell(para("Name")), cell(para("Qty"))]},
                {"tableCells": [cell(para("bolt"), para("(steel)")), cell(nested)]},
            ]}},
            para("after"),
        ]},
    }
    monkeypatch.setattr(api_module, "_run_gws", lambda parts, params=None, body=None: doc)
    api_module.docs_get(types.SimpleNamespace(doc_id="d", tab=None))
    result = json.loads(capsys.readouterr().out)
    assert result["body"] == (
        "before\n"
        "| Name | Qty |\n"
        "| bolt (steel) | | n1 | n2 | |\n"
        "after\n"
    )
