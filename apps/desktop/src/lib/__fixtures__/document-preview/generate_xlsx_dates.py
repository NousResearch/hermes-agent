"""Generate the XLSX date/time/formula fixtures for document-preview.xlsx-dates.test.ts.

Usage: <documents env python> generate_xlsx_dates.py <out dir> <scratch dir>

- timesheet-1904.xlsx: openpyxl output in the 1904 date system, with time,
  12-hour, sub-second and elapsed-duration formats, plus formulas openpyxl saves
  without any cached result.
- recalculated.xlsx: a 1900-system openpyxl workbook opened and re-saved by
  LibreOffice headless, so every formula carries a real cached result, including
  a string result (t="str") in a date-formatted cell.
"""
import subprocess
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path

import openpyxl
from openpyxl.utils.datetime import CALENDAR_MAC_1904

out = Path(sys.argv[1])
scratch = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
scratch.mkdir(parents=True, exist_ok=True)

# --- 1904 date system: dates, clock times and durations
wb = openpyxl.Workbook()
wb.epoch = CALENDAR_MAC_1904
ws = wb.active
ws.title = "Timesheet"
ws.append(["Day", "Start", "Logged", "Lap", "Shift end", "Total", "Label"])
ws.append([date(2026, 12, 9), time(9, 5, 7), timedelta(hours=60), timedelta(minutes=1, seconds=2.3),
           datetime(2026, 12, 9, 17, 30), None, None])
ws["A2"].number_format = "yyyy-mm-dd"
ws["B2"].number_format = "h:mm:ss AM/PM"
ws["C2"].number_format = "[h]:mm:ss"
ws["D2"].number_format = "mm:ss.0"
ws["E2"].number_format = "yyyy-mm-dd hh:mm"
ws["F2"] = "=SUM(C2:D2)"
ws["F2"].number_format = "[h]:mm:ss"
ws["G2"] = '="Week "&TEXT(A2,"ww")'
ws["G2"].number_format = "yyyy-mm-dd"
wb.save(out / "timesheet-1904.xlsx")

# --- 1900 system, recalculated by a real spreadsheet application
wb = openpyxl.Workbook()
ws = wb.active
ws.title = "Results"
ws.append(["Label", "Year text", "Hours", "Due", "Blank text"])
ws.append(["Row", '=TEXT(2024,"0")', "=2.5", date(1900, 2, 28), '=""'])
ws["B2"].number_format = "yyyy-mm-dd"
ws["C2"].number_format = "[h]:mm"
ws["D2"].number_format = "yyyy-mm-dd"
ws["E2"].number_format = "yyyy-mm-dd"
source = scratch / "recalculated.xlsx"
wb.save(source)
converted = scratch / "converted"
converted.mkdir(exist_ok=True)
subprocess.run(
    [
        "soffice",
        f"-env:UserInstallation=file://{scratch / 'lo-profile'}",
        "--headless",
        "--convert-to",
        "xlsx:Calc MS Excel 2007 XML",
        "--outdir",
        str(converted),
        str(source),
    ],
    check=True,
    timeout=90,
)
(out / "recalculated.xlsx").write_bytes((converted / "recalculated.xlsx").read_bytes())

for name in ("timesheet-1904.xlsx", "recalculated.xlsx"):
    print(name, (out / name).stat().st_size)
