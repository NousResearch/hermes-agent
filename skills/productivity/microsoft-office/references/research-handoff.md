# Export a cited Markdown report

Input: the approved Markdown report, with `[n]` citations and a Sources
block (`grounded-citations`: `sources.py render --replace-in report.md`;
footnote definitions `[^n]: URL — title` work too).

```bash
"$PY" scripts/report_export.py report.md --out-dir out/ --formats md,docx,pdf
```

- `sources.py render --style evidence` marks each ledger excerpt with
  `    > [evidence:N] > ` (N is its line count)
  and each continuation (including blank lines) with `    > |`. Keep these
  markers intact. For ambiguous older excerpts, render again from the original
  ledger and replace just the quoted lines, preserving any following caveats.
  Export uses the approved Markdown, not a potentially stale adjacent ledger.
- Desktop's **Export** menu on a rendered `.md` preview saves the text shown
  when the menu opened. The first delivery is `<name>-export/` beside the
  report; later deliveries use a fresh suffix. The CLI uses a fresh subfolder
  if `--out-dir` already exists. Use the returned `out_dir` and output paths,
  not paths guessed from an earlier export.
- `--preflight` checks converters without writing. `--plan` lists the files
  that would be published and the images to read; it does not open images.
- Only selected formats are published. Word needs python-docx; PDF also
  needs LibreOffice and pypdf. A PDF-only export uses a private Word file.
  If a converter is missing, report `unavailable` and deliver only the other
  selected formats. `--require-all` or no available selection exits 3 without
  a delivery. Do not substitute Markdown unless it was selected.
- Use a unique Sources entry for each numeric id. Repeat citations in prose
  as needed; they become superscript links to the same entry. Fenced and
  inline code is literal. Use pipe tables, inline `[label](https://...)`
  links and local `![chart](charts/plot.png)` images (PNG/JPEG/GIF/BMP).
  Each chart must decode with Pillow (included in the documents environment):
  up to 32 MiB, 256 frames and 25 million pixels summed across frames.
  No remote images, symlinks, parent traversal or reference-style links.
- All formats use one snapshot and private copies of its images. Word and
  PDF are reopened to check links, chart counts and evidence quotes from
  `render --style evidence`. The Markdown copy is checked byte for byte.
  The delivery includes `<name>.export.json` with the snapshot SHA-256 and
  relative output paths. Invalid citations, unsupported links, bad charts,
  conversion or verification failures stop publication (exit 2). Correct
  the report or converter and export again; earlier deliveries are untouched.
