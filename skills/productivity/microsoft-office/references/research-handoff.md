# Export a cited Markdown report

Input: the approved Markdown report, with `[n]` citations and a Sources
block (`grounded-citations`: `sources.py render --replace-in report.md`;
footnote definitions `[^n]: URL — title` work too).

```bash
"$PY" scripts/report_export.py report.md --out-dir out/ --formats md,docx,pdf
```

- In the Desktop app the user can do the same from the **Export** menu on a
  rendered `.md` preview; it runs this script on the computer running Hermes
  and writes `<name>-export/` next to the report. `--preflight` prints what
  this computer can write without writing anything.
- All formats come from one snapshot; its sha256 is in `out/report.export.json`.
  Re-export after any edit so the formats never drift apart.
- Word: `[n]` becomes a superscript link to its Sources entry (repeated
  citations all point to the same entry), Sources entries and inline links
  are real hyperlinks, pipe tables become Word tables.
- PDF is LibreOffice's conversion of that Word file, so links survive.
- Converters are checked before any write. A missing one is listed under
  `unavailable` with the reason; the Markdown copy (and Word, if possible)
  is still written. Say which format is missing and why. `--require-all`
  exits 3 with nothing written instead.
- A `[n]` with no Sources entry exits 2 before writing: fix the report.
- Evidence quotes under a source (`render --style evidence`) stay under that
  source in Word and PDF.
- `outputs.<fmt>.verified` is the reopen check: every Sources URL and every
  `[text](url)` target in the raw Markdown is a link target in that file, and
  each evidence quote is in the Word text. Report any `missing_link_targets`
  or `missing_quotes`.
