#!/usr/bin/env python
"""Convert the integrated Markdown into DOCX (and optionally PDF).

Usage:
    python to_docx.py <input.md> <output.docx> [--font "맑은 고딕"]
                      [--render-dir DIR]

Requires python-docx. Install if missing:
    python3 -m pip install python-docx

Headings (#, ##, ###) map to Word heading styles; "- " lines map to
List Bullet; "| a | b |" lines map to a simple table; everything else is
a normal paragraph. A page marker line (<!-- page N -->) becomes a
small grey label so the original pagination stays visible in the output.

```mermaid blocks are rendered to images (via scripts/mermaid_render.js,
which drives the local mermaid npm package in a headless Chrome) and
embedded when --render-dir is given; otherwise the Mermaid source is
preserved as a monospaced code block so nothing is lost.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

try:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor
except ImportError:
    sys.exit("python-docx not installed. Run: python3 -m pip install python-docx")

PAGE_MARK = re.compile(r"^<!--\s*page\s*(\d+)\s*-->\s*$")
HTML_COMMENT = re.compile(r"^<!--.*-->\s*$")
MD_IMAGE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")
BOLD = re.compile(r"\*\*([^*]+)\*\*")
TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
TABLE_SEP = re.compile(r"^\s*\|[\s:|-]+\|\s*$")
FENCE_OPEN = re.compile(r"^```(\w*)\s*$")
FENCE_CLOSE = re.compile(r"^```\s*$")


def add_code_block(doc, code, lang=""):
    """Monospaced, shaded block for code / Mermaid source."""
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Pt(12)
    run = p.add_run(code.rstrip())
    run.font.name = "Consolas"
    run.font.size = Pt(9)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    for attr in ("w:ascii", "w:hAnsi"):
        rfonts.set(qn(attr), "Consolas")
    if lang:
        tag = doc.add_paragraph()
        tr = tag.add_run(f"[{lang}]")
        tr.font.size = Pt(8)
        tr.font.color.rgb = RGBColor(0x88, 0x88, 0x88)
    return p


def add_rich_text(paragraph, text):
    """Add text to a paragraph, honouring **bold** spans."""
    pos = 0
    for m in BOLD.finditer(text):
        if m.start() > pos:
            paragraph.add_run(text[pos:m.start()])
        run = paragraph.add_run(m.group(1))
        run.bold = True
        pos = m.end()
    if pos < len(text):
        paragraph.add_run(text[pos:])
    if not text:
        paragraph.add_run("")


def add_image(doc, md_path, target, alt, width_in=6.2):
    """Embed a local image referenced by the markdown."""
    if "://" in target:
        return False
    base = os.path.dirname(os.path.abspath(md_path))
    full = os.path.normpath(os.path.join(base, target))
    if not os.path.exists(full):
        return False
    try:
        doc.add_picture(full, width=Inches(width_in))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        if alt:
            cap = doc.add_paragraph()
            run = cap.add_run(alt)
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        return True
    except Exception:
        return False


def add_table(doc, rows):
    ncol = max(r.count("|") - 1 for r in rows)
    if ncol < 1:
        return
    table = doc.add_table(rows=len(rows), cols=ncol)
    table.style = "Table Grid"
    for i, row in enumerate(rows):
        cells = [c.strip() for c in row.strip().strip("|").split("|")]
        for j in range(ncol):
            text = cells[j] if j < len(cells) else ""
            cell = table.cell(i, j)
            cell.text = text
            if i == 0:
                for p in cell.paragraphs:
                    for r in p.runs:
                        r.bold = True


def convert(md_path, docx_path, font="맑은 고딕", render_dir=None):
    with open(md_path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = font
    style.font.size = Pt(10.5)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    for attr in ("w:eastAsia", "w:ascii", "w:hAnsi"):
        rfonts.set(qn(attr), font)

    i = 0
    table_buf = []
    node = shutil.which("node")
    renderer = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mermaid_render.js")
    use_mermaid = bool(render_dir) and node and os.path.exists(renderer)
    mmd_dir = os.path.join(render_dir, "mmd") if render_dir else None
    img_dir = os.path.join(render_dir, "img") if render_dir else None
    if mmd_dir:
        os.makedirs(mmd_dir, exist_ok=True)
        os.makedirs(img_dir, exist_ok=True)
    dia_no = 0
    while i < len(lines):
        line = lines[i].rstrip()
        fence = FENCE_OPEN.match(line)
        if fence:
            lang = fence.group(1).lower()
            body = []
            i += 1
            while i < len(lines) and not FENCE_CLOSE.match(lines[i]):
                body.append(lines[i])
                i += 1
            i += 1  # skip closing fence
            src = "\n".join(body)
            if table_buf:
                add_table(doc, table_buf)
                table_buf = []
            if lang == "mermaid" and use_mermaid:
                dia_no += 1
                mmd_path = os.path.join(mmd_dir, f"diagram_{dia_no:02d}.mmd")
                with open(mmd_path, "w", encoding="utf-8") as fh:
                    fh.write(src + "\n")
                proc = subprocess.run(
                    [node, renderer, mmd_path, img_dir, "--png"],
                    capture_output=True, timeout=300, check=False)
                png = os.path.join(img_dir, f"diagram_{dia_no:02d}.png")
                if proc.returncode == 0 and os.path.exists(png):
                    doc.add_picture(png, width=Inches(6.2))
                    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                else:
                    err = (proc.stderr or b"").decode("utf-8", "replace")[:300]
                    doc.add_paragraph(f"[mermaid 렌더 실패: {err}]")
                    add_code_block(doc, src, "mermaid")
            else:
                add_code_block(doc, src, lang or "code")
            continue
        m = PAGE_MARK.match(line)
        if m:
            if table_buf:
                add_table(doc, table_buf)
                table_buf = []
            p = doc.add_paragraph()
            run = p.add_run(f"[원문 {m.group(1)}쪽]")
            run.font.size = Pt(8)
            run.font.color.rgb = RGBColor(0x88, 0x88, 0x88)
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            i += 1
            continue
        if HTML_COMMENT.match(line):
            # figure-intent annotations and other HTML comments stay in the
            # Markdown but are not printed in the Word document
            i += 1
            continue
        if TABLE_ROW.match(line):
            if not TABLE_SEP.match(line):
                table_buf.append(line)
            i += 1
            continue
        if table_buf:
            add_table(doc, table_buf)
            table_buf = []
        if not line.strip():
            i += 1
            continue
        mimg = MD_IMAGE.match(line)
        if mimg:
            alt, target = mimg.group(1), mimg.group(2)
            if not add_image(doc, md_path, target, alt):
                add_rich_text(doc.add_paragraph(), line)
            i += 1
            continue
        h = re.match(r"^(#{1,6})\s+(.*)$", line)
        if h:
            lvl = min(len(h.group(1)), 4)
            doc.add_heading(h.group(2).strip(), level=lvl)
        elif re.match(r"^\s*[-*]\s+", line):
            body = re.sub(r"^\s*[-*]\s+", "", line)
            # "- **key**: value" is front-matter metadata, not a bullet list item
            if body.startswith("**") and "**:" in body:
                p = doc.add_paragraph()
                key, _, val = body.partition("**:")
                r1 = p.add_run(key.strip("*") + ": ")
                r1.bold = True
                p.add_run(val.strip())
            else:
                add_rich_text(doc.add_paragraph(style="List Bullet"), body)
        elif re.match(r"^\s*\d+[.)]\s+", line):
            doc.add_paragraph(re.sub(r"^\s*\d+[.)]\s+", "", line), style="List Number")
        elif line.startswith(">"):
            add_rich_text(doc.add_paragraph(), line.lstrip("> ").strip())
        else:
            add_rich_text(doc.add_paragraph(), line)
        i += 1
    if table_buf:
        add_table(doc, table_buf)

    doc.save(docx_path)
    return docx_path


def to_pdf(docx_path):
    soffice = None
    for cand in (
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
    ):
        if os.path.exists(cand):
            soffice = cand
            break
    if not soffice:
        return None
    outdir = os.path.dirname(os.path.abspath(docx_path))
    subprocess.run(
        [soffice, "--headless", "--convert-to", "pdf", "--outdir", outdir, docx_path],
        check=False, capture_output=True, timeout=300,
    )
    pdf = os.path.splitext(docx_path)[0] + ".pdf"
    return pdf if os.path.exists(pdf) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--font", default="맑은 고딕")
    ap.add_argument("--pdf", action="store_true", help="also try LibreOffice PDF export")
    ap.add_argument("--render-dir", help="directory for mermaid .mmd/.png (needs mmdc on PATH)")
    args = ap.parse_args()

    if args.render_dir:
        os.makedirs(args.render_dir, exist_ok=True)

    path = convert(args.input, args.output, args.font, args.render_dir)
    print(f"DOCX={path}")
    print(f"BYTES={os.path.getsize(path)}")
    if args.pdf:
        pdf = to_pdf(path)
        print("PDF=" + (pdf or "FAILED (LibreOffice not installed)"))


if __name__ == "__main__":
    main()