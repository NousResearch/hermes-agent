# Research to Office handoff

Two helpers carry a sourced research result into Office files without
losing citations, links or caveats. Both print JSON and exit non-zero when
something is wrong; read the `problems`, `unavailable` or `conflicts` field
and tell the user what it says instead of delivering anyway.

## One cited report in several formats: `report_export.py`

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

## One fact table, three outputs that agree: `handoff_pack.py`

Use when one prompt must produce a narrative brief, a spreadsheet and a deck
from the same evidence.

1. **Collect evidence first** with `grounded-citations`, using one ledger per
   report (`--ledger`), and attach quotes for the figures you will use.
2. **Write `pack.json`** with `write_file`: `sources` copied from the
   ledger (`sources.py list --json`: id → url, title), one entry per figure
   in `facts`: `id`, `case` (the case or evidence ID that makes it
   verifiable), `claim`, `value`, `unit`, `as_of`, `source`, `maturity`
   (`pilot`, `trial`, `prototype`, `production`, ...) and a `caveat` saying
   what must not be overstated. Bump `version` on every change.
3. **Write the templates.** `brief.template.md` is the narrative with
   `{{fact:ID}}` wherever a figure goes; `deck.template.json` is a
   `pptx_create.py` spec using the same tokens (or a slide-level
   `"facts": [IDs]`). Never type a figure by hand in either. Deck chart
   values are tokens too (`"series": {"Uptime {{fact:uptime}}":
   ["{{fact:uptime}}"]}`): the token plots the fact's number, and `build`
   refuses a literal number because it would keep plotting the old figure.
4. **Build**: `"$PY" scripts/handoff_pack.py build pack.json --out-dir out/`.
   It writes `facts.xlsx` (Facts sheet, chart, Sources sheet), `brief.md`
   (with a Sources block) and `deck.pptx`. Each slide's speaker notes list
   case ID, claim, value, date, source and the caveat of its own facts, so
   they travel with the slide when slides are reordered. A slide gets a
   "Verified: <case IDs>" badge only when every fact on it has a case ID.
   The build manifest maps each template slide to its PowerPoint slide ID,
   so `check` finds the slide wherever it moved and compares it with the
   fact table, never with what its own notes claim.
5. **Read the result.** `deliverable: false` means do not deliver. Problems
   name the output and fact: a deleted fact slide, notes missing a case ID,
   claim, figure, source URL or caveat, a slide calling a pilot figure
   production ("not in production" and "pre-production" are fine; a title
   with no figure, such as "Now rolled out in production", speaks for every
   pilot figure on its slide unless that line itself compares the stages,
   as in "Pilot versus production"; "measured against baseline" elsewhere on
   the slide excuses nothing), a badge without a case ID, a workbook chart
   whose series points at the wrong cells, a deck chart whose reopened
   plotted numbers differ from the table (correct labels do not hide this)
   or whose slide does not show the plotted fact's date, a repeated figure in the brief or on a slide
   (chart legend labels included) that went stale, or an output that
   disagrees with the table.
6. **Export the brief** with `report_export.py out/brief.md` for Word/PDF.

### Changing a figure

Edit `pack.json` (value, date, source, `chart` list) and run `build` again.
Only outputs whose facts, template or (for the workbook) chart selection,
sources or version changed are rebuilt (`rebuild` vs `unchanged`). They are
written to a staging folder first: if one fails (a missing slide image),
`build` exits 2 with `error` and the delivered files are untouched.
If an affected output was edited by hand since the last build, `build`
exits 2 with nothing written (`conflicts`): merge the edit into the
template or table, or rerun with `--force` to discard it. `check` on its own
re-verifies the outputs against the current table, e.g. after someone
edited the deck.
