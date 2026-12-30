"""search_files must not be blind to the text inside PDFs and Office documents.

ripgrep skips binary files while read_file extracts them, so a content search
over a folder of paperwork returned a confident zero while the answer sat in the
.docx next to the searched .txt (#101427).
"""

import json
import zipfile

from tools.builtin.files.tool import read_file_tool, search_tool


def _docx(path, paragraphs):
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", (
            '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="xml" ContentType="application/xml"/></Types>'))
        z.writestr("word/document.xml", (
            '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/'
            f'wordprocessingml/2006/main"><w:body>{body}</w:body></w:document>'))


def test_content_search_finds_document_text_at_read_file_line_numbers(tmp_path):
    (tmp_path / "cover_letter.txt").write_text("nothing relevant here\n")
    doc = tmp_path / "violations.docx"
    _docx(doc, ["Case file 2026-114", "Background.", "Notice of violation issued by OATH and the ECB."])

    out = json.loads(search_tool(pattern="OATH", target="content", path=str(tmp_path)))
    assert f"{doc}\n  3: Notice of violation issued by OATH" in out["document_matches"]
    # The reported line is the line read_file shows for that path.
    assert "3|Notice of violation issued by OATH" in read_file_tool(path=str(doc), offset=3, limit=1)

    # The document itself as the search root is searched the same way.
    single = json.loads(search_tool(pattern="OATH", target="content", path=str(doc)))
    assert "3: Notice of violation" in single["document_matches"]

    # A search narrowed to source files never walks or reports documents, while a
    # name-pinned document glob still reaches it.
    scoped = json.loads(search_tool(pattern="OATH", target="content", path=str(tmp_path),
                                    file_glob="*.py"))
    assert not any(key.startswith(("document", "_documents")) for key in scoped)
    pinned = json.loads(search_tool(pattern="OATH", target="content", path=str(tmp_path),
                                    file_glob="viol*.docx"))
    assert "3: Notice of violation" in pinned["document_matches"]


def test_documents_that_cannot_be_extracted_are_named_not_dropped(tmp_path):
    (tmp_path / "notes.txt").write_text("OATH appears in plain text too\n")
    (tmp_path / "tickets.pdf").write_bytes(b"%PDF-1.4 binary")
    (tmp_path / "sheet.xlsx").write_bytes(b"PK\x03\x04")

    # Named even when the text files matched: the unread PDF may hold the better answer.
    out = json.loads(search_tool(pattern="OATH", target="content", path=str(tmp_path)))
    hint = out["_documents_not_searched"]
    assert "tickets.pdf" in hint and "sheet.xlsx" in hint
    assert "document_matches" not in out


def test_document_search_keeps_the_text_searchs_ignore_rules_and_makes_no_false_completeness_claim(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".gitignore").write_text("vendor/\n")
    (tmp_path / "vendor").mkdir()
    _docx(tmp_path / "vendor" / "ignored.docx", ["OATH ignored"])
    _docx(tmp_path / "KEPT.DOCX", ["OATH kept"])
    (tmp_path / "scan.pdf").write_bytes(b"%PDF-1.4 binary")

    for glob in (None, "*.[dD][oO][cC][xX]"):
        out = json.loads(search_tool(pattern="OATH", target="content", path=str(tmp_path), file_glob=glob))
        assert "KEPT.DOCX" in out["document_matches"] and "ignored.docx" not in out["document_matches"]
        # An unread PDF in scope means the answer may be missing something.
        assert ("complete" in out) is (glob is not None)
        # "0 rows in 0 files" beside a document hit must not read as "nothing found".
        assert glob is None or "documents that match are listed separately" in out["complete"]


def test_snippets_never_show_part_of_a_secret(tmp_path):
    key = "MIIEowIBAAKCAQEA1234567890abcdefghijklmnopqrstuvwxyzBODYLINE111111"
    _docx(tmp_path / "setup.docx", [
        "Use the key sk-proj-" + "A1b2C3d4" * 24 + "TAILMARKER99", "Then save:",
        "-----BEGIN RSA PRIVATE KEY-----", key, key[::-1], "-----END RSA PRIVATE KEY-----", "Ordinary HELLO line."])
    for pattern, secret in (("TAILMARKER99", "A1b2C3d4A1b2C3d4"), ("BODYLINE111111", "MIIEowIBAAKCAQEA")):
        out = search_tool(pattern=pattern, target="content", path=str(tmp_path))
        assert "setup.docx" in out and secret not in out
    assert "7: Ordinary HELLO line." in search_tool(pattern="HELLO", target="content", path=str(tmp_path))


def test_one_unreadable_document_costs_only_itself(tmp_path, monkeypatch):
    from tools.builtin.files import document_search
    (tmp_path / "notes.txt").write_text("OATH here\n")
    _docx(tmp_path / "good.docx", ["OATH too"])
    _docx(tmp_path / "locked.docx", ["OATH locked"])
    real = document_search.extract_document_bytes

    def extract(data, path):
        if "locked" in path:
            raise RuntimeError("File 'word/document.xml' is encrypted")
        return real(data, path)
    monkeypatch.setattr(document_search, "extract_document_bytes", extract)
    out = json.loads(search_tool(pattern="OATH", target="content", path=str(tmp_path), file_glob="!*.py"))
    assert out["total_count"] == 1 and "good.docx" in out["document_matches"]
    assert "locked.docx" in out["_documents_not_searched"]
