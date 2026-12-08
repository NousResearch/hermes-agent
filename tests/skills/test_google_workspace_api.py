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


def test_sheets_row_and_column_edits_target_the_named_tab(api_module, monkeypatch, capsys):
    """Tab refs resolve by case-insensitive title or sheetId (never a guess), user-facing
    1-based rows / column letters become 0-based Sheets ranges, and an insert at the top
    does not ask to inherit formatting from a row that does not exist (Google rejects it)."""
    sheets = {"sheets": [
        {"properties": {"sheetId": 0, "title": "Budget", "index": 0, "gridProperties": {"rowCount": 100}}},
        {"properties": {"sheetId": 812, "title": "Raw data", "index": 1}},
        {"properties": {"sheetId": 77, "title": "0", "index": 2}},
    ]}
    sent = []

    def fake_gws(parts, params=None, body=None):
        if parts[-1] == "batchUpdate":
            sent.extend(body["requests"])
            return {"replies": [{}]}
        return sheets

    monkeypatch.setattr(api_module, "_run_gws", fake_gws)
    lines = api_module.sheets_lines
    lines(types.SimpleNamespace(sheet_id="s", tab="budget", at="1", count=2, op="insert", axis="ROWS"))
    lines(types.SimpleNamespace(sheet_id="s", tab="812", at="AB", count=1, op="delete", axis="COLUMNS"))
    assert sent == [
        {"insertDimension": {"range": {"sheetId": 0, "dimension": "ROWS", "startIndex": 0, "endIndex": 2},
                             "inheritFromBefore": False}},
        {"deleteDimension": {"range": {"sheetId": 812, "dimension": "COLUMNS", "startIndex": 27, "endIndex": 28}}},
    ]
    capsys.readouterr()

    # Unknown, and "0" which is Budget's sheetId but another tab's title: refuse, listing the tabs.
    for ref in ("Sheet1", "0"):
        with pytest.raises(SystemExit):
            api_module.sheets_delete_tab(types.SimpleNamespace(sheet_id="s", tab=ref))
        assert [t["title"] for t in json.loads(capsys.readouterr().err)["tabs"]] == ["Budget", "Raw data", "0"]
    assert len(sent) == 2


def _fake_sheets_gws(calls, grid_data=None):
    def run(parts, params=None, body=None):
        calls.append((parts, params, body))
        if parts[-1] == "batchUpdate":
            return {"replies": [{}]}
        if params.get("fields") == "sheets.properties":
            return {"sheets": [{"properties": {"sheetId": 7, "title": "Q4", "index": 0}}]}
        return grid_data or {}
    return run


def test_sheets_format_masks_only_the_given_properties(api_module, monkeypatch, capsys):
    """repeatCell with a bare userEnteredFormat mask resets every other property of
    the range, so the mask names exactly the options passed, on the tab's GridRange."""
    calls = []
    monkeypatch.setattr(api_module, "_run_gws", _fake_sheets_gws(calls))
    monkeypatch.setattr(sys, "argv", [
        "google_api.py", "sheets", "format", "s1", "q4", "B2:C3", "--bold", "--bg-color", "#FF0000",
        "--number-format", "0%", "--number-type", "PERCENT", "--borders", "SOLID"])
    api_module.main()
    repeat, borders = calls[-1][2]["requests"]
    assert repeat["repeatCell"]["range"] == {"sheetId": 7, "startColumnIndex": 1, "endColumnIndex": 3,
                                             "startRowIndex": 1, "endRowIndex": 3}
    assert repeat["repeatCell"]["fields"].split(",") == [
        "userEnteredFormat.textFormat.bold", "userEnteredFormat.backgroundColorStyle",
        "userEnteredFormat.numberFormat"]
    assert repeat["repeatCell"]["cell"]["userEnteredFormat"]["backgroundColorStyle"]["rgbColor"]["red"] == 1
    assert borders["updateBorders"]["innerVertical"] == {"style": "SOLID"}
    assert api_module._grid_range(7, "C:C") == {"sheetId": 7, "startColumnIndex": 2, "endColumnIndex": 3}
    for bad in ("A1:C", "Q4!A1", ""):
        with pytest.raises(SystemExit):
            api_module._grid_range(7, bad)


def test_sheets_formats_reads_cells_with_a1_labels(api_module, monkeypatch, capsys):
    grid = {"sheets": [{"data": [{"startRow": 1, "startColumn": 25, "rowData": [{"values": [
        {"formattedValue": "12%", "userEnteredFormat": {
            "textFormat": {"bold": True, "foregroundColorStyle": {"rgbColor": {"red": 1}}},
            "numberFormat": {"type": "PERCENT", "pattern": "0%"}}},
        {},
        {"formattedValue": "x"},
    ]}]}]}]}
    calls = []
    monkeypatch.setattr(api_module, "_run_gws", _fake_sheets_gws(calls, grid))
    monkeypatch.setattr(sys, "argv", ["google_api.py", "sheets", "formats", "s1", "Q4", "Z2:AB2"])
    api_module.main()
    assert calls[-1][1]["ranges"] == ["'Q4'!Z2:AB2"]
    cells = json.loads(capsys.readouterr().out)["cells"]
    assert [c["cell"] for c in cells] == ["Z2", "AB2"]
    assert cells[0]["format"] == {"bold": True, "color": "#FF0000",
                                  "numberFormat": {"type": "PERCENT", "pattern": "0%"}}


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
