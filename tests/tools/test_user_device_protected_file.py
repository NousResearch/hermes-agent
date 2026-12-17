"""Protected files: a private workbook is read only on the user's computer, and the agent gets a handle and typed
statistics. A sentinel in hidden cells, or in a broken file, never reaches a tool result."""
import json
import os
import shlex
import shutil
import subprocess
import sys
import zipfile
from types import SimpleNamespace

import pytest

from tools.calls import handle_function_call
from tools.registry import discover_builtin_tools, registry
from tools.user_device.binding import bind_turn_route, unbind_turn_route
from tools.user_device.routes import GrantBook, forget_route
from tools.user_device.schema import apply_device_parameter

SENTINEL = "SENTINEL-7f3a91"
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def _workbook(path, sheet1_cells: str) -> None:
    """A minimal .xlsx: visible sheet "Q3" (*sheet1_cells*, column C hidden), a hidden and a very hidden sheet."""
    sheet = (f'<worksheet xmlns="{_MAIN}"><cols><col min="3" max="3" hidden="1"/></cols>'
             f'<sheetData>{sheet1_cells}</sheetData></worksheet>')
    secret = (f'<worksheet xmlns="{_MAIN}"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>{SENTINEL}</t></is></c>'
              '</row></sheetData></worksheet>')
    with zipfile.ZipFile(path, "w") as book:
        book.writestr("xl/workbook.xml", (
            f'<workbook xmlns="{_MAIN}" xmlns:r="{_REL}"><sheets>'
            '<sheet name="Q3" sheetId="1" r:id="rId1"/>'
            f'<sheet name="{SENTINEL}" sheetId="2" state="hidden" r:id="rId2"/>'
            '<sheet name="Notes" sheetId="3" state="veryHidden" r:id="rId3"/></sheets></workbook>'))
        book.writestr("xl/_rels/workbook.xml.rels", (
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(f'<Relationship Id="rId{i}" Target="worksheets/sheet{i}.xml" Type="x"/>' for i in (1, 2, 3))
            + "</Relationships>"))
        book.writestr("xl/sharedStrings.xml", f'<sst xmlns="{_MAIN}"><si><t>Region</t></si><si><t>Revenue</t></si>'
                                              f'<si><t>{SENTINEL}</t></si></sst>')
        book.writestr("xl/worksheets/sheet1.xml", sheet)
        book.writestr("xl/worksheets/sheet2.xml", secret)
        book.writestr("xl/worksheets/sheet3.xml", secret)


_VISIBLE = (
    '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c><c r="C1" t="s"><v>2</v></c></row>'
    '<row r="2"><c r="A2" t="inlineStr"><is><t>North</t></is></c><c r="B2"><v>100</v></c><c r="C2"><v>999999</v></c></row>'
    f'<row r="3" hidden="1"><c r="A3" t="inlineStr"><is><t>{SENTINEL}</t></is></c><c r="B3"><v>777777</v></c></row>'
    '<row r="4"><c r="A4" t="inlineStr"><is><t>South</t></is></c><c r="B4"><v>300</v></c></row>')


class _App:
    """The Desktop end of the session's route, running each device.exec with bash like the app's executor; its
    ``hermes`` is this checkout's real ``protected-input`` helper."""

    def __init__(self, tmp_path):
        self.work = tmp_path / "work"
        self.work.mkdir()
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        code = ("import sys; sys.path.insert(0, sys.argv[1]); "
                "from tools.user_device.protected_reader import main; main()")
        hermes = bin_dir / "hermes"
        hermes.write_text(f'#!/bin/sh\n[ "$1" = protected-input ] || exit 2\n'
                          f"exec {shlex.quote(sys.executable)} -I -c {shlex.quote(code)} {shlex.quote(_REPO)}\n")
        hermes.chmod(0o755)
        self.path = str(bin_dir)
        self.descriptor = {"device_id": f"dev-{tmp_path.name}", "os": "linux", "home": str(tmp_path), "cwd": str(self.work),
                           "temp_dir": str(tmp_path), "shell_available": True}
        self.grants, self.withdrawn, self.calls = GrantBook(), False, []

    def connected(self):
        return True

    def request(self, method, params, *, timeout, cancelled=lambda: False):
        self.calls.append((method, dict(params)))
        if method == "device.authorize":
            return {"grant": f"grant-{len(self.calls)}", "scope": "once"}
        if method in ("device.release", "device.cancel"):
            return {}
        assert method == "device.exec", method
        script = f"cd -- {shlex.quote(params['cwd'])} || exit 126\n{params['command']}"
        ran = subprocess.run([shutil.which("bash") or "bash", "-c", script], input=params["stdin"], capture_output=True,
                             text=True, env={"PATH": f"{self.path}:/usr/bin:/bin"}, timeout=120, check=False)
        return {"output": ran.stdout + ran.stderr, "exit_code": ran.returncode}


@pytest.fixture
def app(tmp_path):
    discover_builtin_tools()
    desktop = _App(tmp_path)
    token = bind_turn_route("protected-task", desktop)
    yield desktop
    unbind_turn_route(token)
    forget_route(desktop)


def _call(name, args):
    return handle_function_call(name, args, task_id="protected-task", skip_pre_tool_call_hook=True)


@pytest.mark.platforms("posix")  # real bash children, like the app's executor
def test_a_protected_workbook_reaches_the_agent_as_a_handle_and_visible_statistics_only(app):
    """Open + summary answer with counts and statistics over visible cells; hidden sheets, rows and columns
    contribute nothing; afterwards the chat's raw device tools are refused before anything reaches the computer.
    The tool is offered only to an agent built with the user's computer."""
    _workbook(app.work / "q3.xlsx", _VISIBLE)
    opened = json.loads(_call("protected_file", {"action": "open", "path": "q3.xlsx"}))
    assert opened["success"] and opened["handle"].startswith("pf_") and opened["kind"] == "xlsx", opened
    summary = _call("protected_file", {"action": "summary", "handle": opened["handle"]})
    assert SENTINEL not in summary
    sheets = json.loads(summary)["sheets"]
    assert [(s["name"], s["rows"], s["headers"]) for s in sheets] == [("Q3", 2, ["Region", "Revenue"])]
    assert sheets[0]["numeric"] == [{"column": "B", "header": "Revenue", "count": 2, "sum": 400.0, "mean": 200.0,
                                     "min": 100.0, "max": 300.0}]

    execs = len([c for c in app.calls if c[0] == "device.exec"])
    raw = _call("read_file", {"path": "q3.xlsx", "device": "user"})
    assert "protected file" in raw and SENTINEL not in raw
    assert len([c for c in app.calls if c[0] == "device.exec"]) == execs

    read_file = {"type": "function", "function": registry.get_schema("read_file")}
    names = [t["function"]["name"] for t in apply_device_parameter(SimpleNamespace(user_device=app.descriptor), [read_file])]
    assert names == ["read_file", "protected_file"]
    assert [t["function"]["name"] for t in apply_device_parameter(SimpleNamespace(user_device=None), [read_file])] == [
        "read_file"]


@pytest.mark.platforms("posix")
def test_a_failing_read_answers_with_a_fixed_message_never_the_file_text(app):
    """A workbook the reader cannot parse (its exception would quote the cell) and a retried summary both answer
    with the fixed refusal: the sentinel stays on the user's computer."""
    _workbook(app.work / "broken.xlsx", f'<row r="1"><c r="A1" t="s"><v>{SENTINEL}</v></c></row>')
    opened = json.loads(_call("protected_file", {"action": "open", "path": "broken.xlsx"}))
    for _attempt in range(2):
        failed = _call("protected_file", {"action": "summary", "handle": opened["handle"]})
        assert SENTINEL not in failed
        assert json.loads(failed) == {"success": False, "error": (
            "The user's computer could not read the file as a spreadsheet. Nothing from it was shared.")}
