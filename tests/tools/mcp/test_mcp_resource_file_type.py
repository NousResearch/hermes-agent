"""A file an MCP server returns is saved under a name ``read_file`` can open."""

from __future__ import annotations

import base64
import io
import json
import re
import zipfile
from types import SimpleNamespace

import pytest

from tools.builtin.files import tool as file_tools
from tools.mcp.schema import _render_mcp_resource_block


def _saved(monkeypatch, tmp_path, data: bytes, path: str, mime: str) -> str:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    out = _render_mcp_resource_block(SimpleNamespace(type="resource", resource=SimpleNamespace(
        uri=f"mcp://srv{path}" if path else "", text=None, blob=base64.b64encode(data).decode(), mimeType=mime)), "srv")
    return re.search(r"saved to (\S+)", out).group(1)


def _office(part: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr(part, "<x/>")
    return buf.getvalue()


OCTET, EXCEL = "application/octet-stream", "application/vnd.ms-excel"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


@pytest.mark.parametrize(("data", "path", "mime", "name"), [
    (b"%PDF-1.4\n%\xe2\xe3", "/download?id=7", OCTET, "download.pdf"),
    (PNG, "", OCTET, "resource.png"),
    (b"\x00\x00\x01\x00\x01\x00" + b"\x10" * 16, "/icon", OCTET, "icon.ico"),
    (_office("word/document.xml"), "/d1", OCTET, "d1.docx"),
    (_office("xl/workbook.xml"), "/d2", EXCEL, "d2.xlsx"),
    (_office("other.txt"), "/zip", OCTET, "zip"),
    (b"PK\x03\x04\x00\xff truncated", "/broken", OCTET, "broken"),
    (PNG, "/keep.dat", OCTET, "keep.dat"),
])
def test_a_binary_file_gets_the_extension_its_bytes_prove(monkeypatch, tmp_path, data, path, mime, name) -> None:
    assert _saved(monkeypatch, tmp_path, data, path, mime).endswith("_" + name)


@pytest.mark.parametrize("path", ["/export", ""])
@pytest.mark.parametrize("mime", [OCTET, EXCEL, "application/pdf", "application/zip", "text/csv"])
@pytest.mark.parametrize("data", [
    b"BMI,age\n22,cell-two\n", "BMI,age\n22,cell-two\n".encode("utf-16"), "BMI,age\n22,cell-two\n".encode("utf-16-le"),
    b"id,name\n" + b"1,cell-two\n" * 200 + "9,caf\u00e9\n".encode("latin-1"),
])
def test_text_stays_readable_whatever_type_the_server_names(monkeypatch, tmp_path, data, mime, path) -> None:
    saved = _saved(monkeypatch, tmp_path, data, path, mime)
    assert "cell-two" in json.loads(file_tools.read_file_tool(saved, task_id="mcp-file-type")).get("content", ""), saved
