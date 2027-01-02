"""Regression for #172468 in the Microsoft Office report exporter."""

import sys
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import unittest
from importlib.util import find_spec
from tempfile import TemporaryDirectory
from unittest.mock import patch


@unittest.skipUnless(find_spec("docx"), "requires python-docx")
class OfficeReportLinksTest(unittest.TestCase):
    def test_docx_query_separator(self):
        scripts = Path(__file__).resolve().parents[2] / "skills/productivity/microsoft-office/scripts"
        with patch.object(sys, "path", [str(scripts), *sys.path]), TemporaryDirectory() as directory:
            from report_export import parse_report, verify_docx, write_docx

            for separator in ("&amp;", "&"):
                markdown = f"[Data](https://example.org/report?id=7{separator}year=2024)"
                report = parse_report(markdown)
                output = Path(directory) / "report.docx"
                write_docx(report, output)
                result = verify_docx(report, output, markdown)
                self.assertTrue(result["verified"])
                (target,) = result["link_targets"]
                self.assertEqual(parse_qsl(urlsplit(target).query), [("id", "7"), ("year", "2024")])
