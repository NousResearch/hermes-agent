"""Tests for Google Workspace gws bridge and CLI wrapper."""

import importlib.util
import json
import os
import subprocess
import sys
import types
from datetime import datetime, timedelta, timezone, UTC
from pathlib import Path, PureWindowsPath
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


@pytest.fixture
def drive_files(api_module, monkeypatch):
    """Stub Drive client: maps a file ID to its ``(name, mimeType)``; every download is one byte."""
    files = {}

    class _Drive:
        def files(self):
            return self

        def get(self, fileId, **kw):
            name, mime = files[fileId]
            return types.SimpleNamespace(execute=lambda: {"name": name, "mimeType": mime})

        def get_media(self, **kw):
            return object()

        export_media = get_media

    class _Download:
        def __init__(self, fh, request, **kw):
            fh.write(b"x")

        def next_chunk(self):
            return None, True

    http = types.ModuleType("googleapiclient.http")
    http.MediaIoBaseDownload = _Download
    monkeypatch.setitem(sys.modules, "googleapiclient", types.ModuleType("googleapiclient"))
    monkeypatch.setitem(sys.modules, "googleapiclient.http", http)
    monkeypatch.setattr(api_module, "build_service", lambda *a, **k: _Drive())
    return files


def _files_under(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
                  and ".hermes" not in p.parts)


@pytest.mark.parametrize("drive_name, saved_as", [
    ("../../evil.sh", "evil-F1.sh"),
    ("/abs/evil.sh", "evil-F1.sh"),
    ("..\\..\\evil.sh", "evil-F1.sh"),
    ("notes/2026.txt", "2026-F1.txt"),
    ("..", "F1"),
    ("report.pdf", "report.pdf"),
    (" Résumé 2026.pdf", " Résumé 2026.pdf"),  # outer space kept (leading only: Windows drops trailing ones)
    ("a/ .. ", "F1"),
])
def test_drive_download_keeps_the_default_destination_in_the_working_directory(
        api_module, drive_files, monkeypatch, tmp_path, capsys, drive_name, saved_as):
    """The Drive file name is set by the file's owner; without --output it only names a file in the
    working directory."""
    work = tmp_path / "deep" / "work"
    work.mkdir(parents=True)
    monkeypatch.chdir(work)
    drive_files["F1"] = (drive_name, "application/pdf")

    api_module.drive_download(types.SimpleNamespace(file_id="F1", output=None, export_mime=None))

    assert Path(json.loads(capsys.readouterr().out)["path"]) == work / saved_as
    assert _files_under(tmp_path) == [f"deep/work/{saved_as}"]


def test_drive_download_gives_each_shortened_name_its_own_file(
        api_module, drive_files, monkeypatch, tmp_path):
    """Drive names that differ only in the part the default destination drops must not replace each
    other; a name that is used whole stays as it is."""
    monkeypatch.chdir(tmp_path)
    doc = "application/vnd.google-apps.document"
    drive_files.update({
        "F1": ("2025/report.pdf", "application/pdf"),
        "F2": ("2026/report.pdf", "application/pdf"),
        "F3": ("report.pdf", "application/pdf"),
        "D1": ("Meeting 12/05", doc),
        "D2": ("Budget 11/05", doc),
        "D3": ("v1.0/notes", doc),
        "D4": ("notes", doc),
    })

    for _ in range(2):  # a repeated download lands on the same files
        for file_id in drive_files:
            api_module.drive_download(types.SimpleNamespace(file_id=file_id, output=None, export_mime=None))

    assert _files_under(tmp_path) == sorted([
        "report-F1.pdf", "report-F2.pdf", "report.pdf",
        "05-D1.pdf", "05-D2.pdf", "notes-D3.pdf", "notes.pdf",
    ])


@pytest.mark.parametrize("last_component", ["Meeting.", "a.b.", "...", "Meeting", ".notes", "v1.0"])
def test_drive_download_export_extension_does_not_depend_on_the_added_file_id(
        api_module, drive_files, monkeypatch, tmp_path, capsys, last_component):
    """A Google Doc whose name had to be cut gets the default export extension exactly when the same
    last component gets it as a whole name (which differs between Python versions for a trailing
    period)."""
    monkeypatch.chdir(tmp_path)
    doc = "application/vnd.google-apps.document"
    drive_files.update({"D1": (f"folder/{last_component}", doc), "D2": (last_component, doc)})

    def saved_name(file_id):
        api_module.drive_download(types.SimpleNamespace(file_id=file_id, output=None, export_mime=None))
        return Path(json.loads(capsys.readouterr().out)["path"]).name

    whole, cut = saved_name("D2"), saved_name("D1")
    assert "-D1" in cut and cut.endswith(".pdf") == whole.endswith(".pdf")


@pytest.mark.parametrize("last_component, mime, starts, ends", [
    ("n" * 236 + ".pdf", "application/pdf", "nnn", "n-{id}.pdf"),
    ("ab" + "会" * 80, "application/vnd.google-apps.document", "ab会", "会-{id}.pdf"),  # cut inside a character
    ("n" * 300 + ".pdf", "application/pdf", "nnn", "n-{id}.pdf"),
    ("a" + "." * 230 + ".pdf", "application/pdf", "a..", ".-{id}.pdf"),
])
def test_drive_download_keeps_a_long_shortened_name_within_the_file_name_limit(
        api_module, drive_files, monkeypatch, tmp_path, last_component, mime, starts, ends):
    """The added file ID must not make a name too long to save: the part before it gives way."""
    monkeypatch.chdir(tmp_path)
    file_id = "1AbCdEfGhIjKlMnOpQrStUvWxYz0123456"
    drive_files[file_id] = (f"x/{last_component}", mime)

    api_module.drive_download(types.SimpleNamespace(file_id=file_id, output=None, export_mime=None))

    (saved,) = _files_under(tmp_path)
    assert saved.startswith(starts) and saved.endswith(ends.format(id=file_id))
    assert 253 <= len(saved.encode()) <= 255


@pytest.mark.parametrize("drive_name, saved_as", [
    ("a/C:report.pdf", "report-F1.pdf"),
    ("C:report.pdf", "report-F1.pdf"),
    ("C:\\Users\\x\\report.pdf", "report-F1.pdf"),
    ("a/C:E:report.pdf", "report-F1.pdf"),
    ("a/C:", "F1"),
    ("//server/share/report.pdf", "report-F1.pdf"),
    ("report.pdf", "report.pdf"),
])
def test_default_download_path_ignores_a_windows_drive_in_the_drive_name(api_module, drive_name, saved_as):
    """On Windows a name component such as ``C:report.pdf`` names a file on drive C: once it is
    joined to a directory on another drive. The path rules are data here: the class of ``cwd``."""
    cwd = PureWindowsPath("D:/work")

    assert api_module._default_download_path(cwd, drive_name, "F1") == cwd / saved_as
