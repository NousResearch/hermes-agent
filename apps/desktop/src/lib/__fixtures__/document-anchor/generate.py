"""Generate real Office/PDF fixtures for the WORK-019 selection-anchor tests.

- report.docx: two identical sentences in two paragraphs, plus a sibling
  report-edited.docx where the FIRST sentence changed (same paragraph count),
  so a stale anchor would land on the wrong text if it were not refused.
- forecast.xlsx: a small grid for sheet-range selections.
- charts.pptx: a slide with a title, a body and a real clustered column chart.
- brief.pdf: two pages, the same sentence on both.

Run with the documents env python: python generate.py <out dir>
"""
import io
import sys
from pathlib import Path

import docx
import openpyxl
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE
from pptx.util import Inches
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
SENTENCE = "Margins improved after the pricing change."


def word(first: str) -> bytes:
    d = docx.Document()
    d.add_heading("Pricing memo", level=1)
    d.add_paragraph(first)
    d.add_paragraph("Support costs stayed flat.")
    d.add_paragraph(SENTENCE)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


(out / "report.docx").write_bytes(word(SENTENCE))
(out / "report-edited.docx").write_bytes(word("Margins fell after the pricing change."))

wb = openpyxl.Workbook()
ws = wb.active
ws.title = "Forecast"
ws.append(["Region", "Q1", "Q2"])
ws.append(["EMEA", 10, 12])
ws.append(["APAC", 8, 9])
buf = io.BytesIO()
wb.save(buf)
(out / "forecast.xlsx").write_bytes(buf.getvalue())

prs = Presentation()
slide = prs.slides.add_slide(prs.slide_layouts[5])
slide.shapes.title.text = "Revenue by quarter"
data = CategoryChartData()
data.categories = ["Q1", "Q2", "Q3"]
data.add_series("Revenue", (1.2, 1.8, 2.4))
chart = slide.shapes.add_chart(
    XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(1), Inches(1.6), Inches(6), Inches(4), data
)
chart.name = "Revenue chart"
second = prs.slides.add_slide(prs.slide_layouts[1])
second.shapes.title.text = "Next steps"
second.placeholders[1].text = SENTENCE
buf = io.BytesIO()
prs.save(buf)
(out / "charts.pptx").write_bytes(buf.getvalue())

buf = io.BytesIO()
c = canvas.Canvas(buf, pagesize=letter)
for page in (1, 2):
    c.drawString(72, 720, f"Brief page {page}")
    c.drawString(72, 700, SENTENCE)
    c.showPage()
c.save()
(out / "brief.pdf").write_bytes(buf.getvalue())

for f in sorted(out.iterdir()):
    print(f.name, f.stat().st_size)
