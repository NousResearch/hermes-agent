"""Generate realistic Office fixtures for the WORK-018 document preview tests.

Real python-docx / openpyxl / python-pptx output, then minimal package surgery
(zip re-write) to add the active content a hostile or macro-enabled file would
carry: an external image relationship, a VBA project part, an OLE embedding,
and a reordered slide list. Run with the documents env python.
"""
import io
import sys
import zipfile
from datetime import date
from pathlib import Path

import docx
import openpyxl
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from pptx import Presentation
from pptx.util import Inches

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)


def rezip(data: bytes, extra: dict[str, bytes], patch=None) -> bytes:
    src = zipfile.ZipFile(io.BytesIO(data))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as dst:
        for info in src.infolist():
            body = src.read(info.filename)
            if patch:
                body = patch(info.filename, body)
            dst.writestr(info.filename, body)
        for name, body in extra.items():
            dst.writestr(name, body)
    return buf.getvalue()


# --- DOCX: heading, duplicate sentences, list, table, external link + remote image
d = docx.Document()
d.add_heading("Quarterly review", level=1)
d.add_paragraph("Revenue grew in every region.")
d.add_paragraph("Revenue grew in every region.")
d.add_paragraph("Ship the beta", style="List Bullet")
t = d.add_table(rows=2, cols=2)
t.cell(0, 0).text = "Region"
t.cell(0, 1).text = "Growth"
t.cell(1, 0).text = "EMEA"
t.cell(1, 1).text = "12%"
p = d.add_paragraph("See ")
rid = d.part.relate_to("https://tracker.example.invalid/pixel", RT.HYPERLINK, is_external=True)
link = OxmlElement("w:hyperlink")
link.set(qn("r:id"), rid)
run = OxmlElement("w:r")
text = OxmlElement("w:t")
text.text = "the dashboard <script>alert(1)</script>"
run.append(text)
link.append(run)
p._p.append(link)
img_rid = d.part.relate_to("https://tracker.example.invalid/remote.png", RT.IMAGE, is_external=True)
d.add_paragraph("Remote image follows:")
buf = io.BytesIO()
d.save(buf)


def docx_patch(name: str, body: bytes) -> bytes:
    if name == "word/document.xml":
        # A linked (not embedded) picture: <a:blip r:link=...> must never be fetched.
        drawing = (
            '<w:p><w:r><w:drawing><wp:inline xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">'
            '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData>'
            '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:blipFill>'
            f'<a:blip r:link="{img_rid}"/></pic:blipFill></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'
        ).encode()
        return body.replace(b"<w:sectPr", drawing + b"<w:sectPr", 1)
    return body


(out / "quarterly-review.docx").write_bytes(rezip(buf.getvalue(), {}, docx_patch))

# --- XLSM: two sheets, date, quoted-literal number format, plus a VBA project part
wb = openpyxl.Workbook()
ws = wb.active
ws.title = "Budget"
ws.append(["Item", "Due", "Distance"])
ws.append(["Launch", date(2026, 12, 9), 42])
ws["B2"].number_format = "yyyy-mm-dd"
ws["C2"].number_format = '#,##0" m"'
ws.append(["Formula", None, "=C2*2"])
notes = wb.create_sheet("Notes")
notes["A1"] = "Owner"
notes["B1"] = "Finance"
buf = io.BytesIO()
wb.save(buf)
(out / "budget.xlsm").write_bytes(rezip(buf.getvalue(), {"xl/vbaProject.bin": b"\xd0\xcf\x11\xe0VBA-PROJECT-STUB"}))

# --- PPTX: three slides, a:br line break, a table, reordered sldIdLst, OLE embedding
prs = Presentation()
for title, body in [("Intro", "Welcome"), ("Plan", "First line\vSecond line"), ("Wrap-up", "Questions")]:
    s = prs.slides.add_slide(prs.slide_layouts[1])
    s.shapes.title.text = title
    s.placeholders[1].text = body
tbl = prs.slides[2].shapes.add_table(2, 2, Inches(1), Inches(4), Inches(4), Inches(1)).table
tbl.cell(0, 0).text = "Owner"
tbl.cell(0, 1).text = "Date"
tbl.cell(1, 0).text = "Ana"
tbl.cell(1, 1).text = "Q1"
# Show "Wrap-up" (slide3.xml) second: deck order != part-file order.
lst = prs.slides._sldIdLst
ids = list(lst)
lst.remove(ids[2])
lst.insert(1, ids[2])
buf = io.BytesIO()
prs.save(buf)
(out / "roadmap.pptx").write_bytes(rezip(buf.getvalue(), {"ppt/embeddings/oleObject1.bin": b"\xd0\xcf\x11\xe0OLE-STUB"}))

# --- Encrypted DOCX (real Agile encryption) when msoffcrypto is available
try:
    import msoffcrypto  # type: ignore
    from msoffcrypto.format.ooxml import OOXMLFile  # type: ignore

    plain = io.BytesIO((out / "quarterly-review.docx").read_bytes())
    enc = io.BytesIO()
    OOXMLFile(plain).encrypt("hunter2", enc)
    (out / "protected.docx").write_bytes(enc.getvalue())
    print("encrypted fixture: real")
except ImportError:
    print("encrypted fixture: SKIPPED (no msoffcrypto)")

for f in sorted(out.iterdir()):
    print(f.name, f.stat().st_size)
