"""read_file shows the characters Word and Excel show when the meaning is in the formatting: symbol fonts, raised and lowered runs."""

import json
import zipfile
from pathlib import Path

import pytest

from tools.builtin.files.extract import extract_document_text
from tools.builtin.files.tool import read_file_tool

pytest.importorskip("defusedxml")

_NS_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_NS_S = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_SYMBOL = '<w:rFonts w:ascii="Symbol" w:hAnsi="Symbol"/>'
_SUP, _SUB = '<w:vertAlign w:val="superscript"/>', '<w:vertAlign w:val="subscript"/>'


def _run(text: str, props: str = "") -> str:
    return f'<w:r><w:rPr>{props}</w:rPr><w:t xml:space="preserve">{text}</w:t></w:r>'


def _sym(code: str, font: str) -> str:
    return f'<w:r><w:sym w:font="{font}" w:char="{code}"/></w:r>'


def _docx(path: Path, *paragraphs: str) -> str:
    body = "".join(f"<w:p>{p}</w:p>" for p in paragraphs)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", f'<w:document xmlns:w="{_NS_W}"><w:body>{body}</w:body></w:document>')
    return str(path)


def test_docx_symbol_characters_read_as_word_shows_them(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    doc = _docx(
        tmp_path / "dose.docx",
        _run("25 ") + _sym("F06D", "Symbol") + _run("g"),
        _run("25 ") + _run("m", _SYMBOL) + _run("g"),
        _run("25 ") + _run("\uf06d", _SYMBOL) + _run("g, 5 mg"),
        # The font slot of plain letters is w:ascii; w:hAnsi alone does not restyle them.
        _run("5 mg", '<w:rFonts w:hAnsi="Symbol"/>'),
        _sym("F0FE", "Wingdings") + _run(" yes ") + _sym("F0A8", "Wingdings") + _run(" no"),
        _sym("F028", "Wingdings") + _run(" 555"),  # no mapping: still visible, and named
        # The old unit of a tracked change is left out, as deleted text is.
        _run("25 ") + "<w:del>" + _sym("F06D", "Symbol") + "</w:del>" + _run("mg"),
    )
    content = json.loads(read_file_tool(doc, task_id="tsym"))["content"]
    assert [line.split("|", 1)[1] for line in content.splitlines()] == [
        "25 μg", "25 μg", "25 μg, 5 mg", "5 mg", "☑ yes ☐ no", "[symbol Wingdings F028] 555", "25 mg"]


def test_docx_raised_and_lowered_runs_convert_whole_or_not_at_all(tmp_path):
    doc = _docx(
        tmp_path / "science.docx",
        _run("10") + _run("-", _SUP) + _run("6", _SUP) + _run(" M"),
        _run("10") + f"<w:r><w:rPr>{_SUP}</w:rPr><w:noBreakHyphen/><w:t>6</w:t></w:r>",
        _run("10") + _run("-", _SYMBOL + _SUP) + _run("6", _SUP),
        _run("log") + _run("2", _SUB) + _run("8"),
        _run("word") + _run("1", _SUP) + _run(" x") + _run("n", _SUP),
        _run("the 1") + _run("st", _SUP) + _run(", 2") + _run("n", _SUP) + _run("d", _SUP),
        _run("cited") + _run("1", _SUP) + _run(",", _SUP) + _run("2", _SUP),
        _run("T") + _run("max", _SUB) + _run(" 106"),
    )
    assert extract_document_text(doc).splitlines() == [
        "10⁻⁶ M", "10⁻⁶", "10⁻⁶", "log₂8", "word¹ xⁿ", "the 1st, 2nd", "cited1,2", "Tmax 106"]


def test_xlsx_rich_text_keeps_symbols_and_levels(tmp_path):
    def item(tag: str, *runs: tuple[str, str]) -> str:
        return f"<{tag}>" + "".join(f"<r><rPr>{props}</rPr><t>{text}</t></r>" for text, props in runs) + f"</{tag}>"

    sup = '<vertAlign val="superscript"/>'
    shared = item("si", ("m", ""), ("2", sup)) + item("si", ("25", ""), ("m", '<rFont val="Symbol"/>'), ("g", ""))
    inline = item("is", ("10", ""), ("-6", sup))
    path = tmp_path / "units.xlsx"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", f'<workbook xmlns="{_NS_S}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                   '<sheets><sheet name="S1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr("xl/sharedStrings.xml", f'<sst xmlns="{_NS_S}">{shared}</sst>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{_NS_S}"><sheetData><row><c t="s"><v>0</v></c><c t="s"><v>1</v></c>'
                   f'<c t="inlineStr">{inline}</c><c><v>106</v></c></row></sheetData></worksheet>')
    assert extract_document_text(str(path)).splitlines()[1] == "m²\t25μg\t10⁻⁶\t106"
