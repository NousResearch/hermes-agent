---
title: "Desktop Content Extraction — Extract app-rendered pages into Markdown with tables"
sidebar_label: "Desktop Content Extraction"
description: "Extract app-rendered pages into Markdown with tables"
---

{/* This page is auto-generated from the skill's SKILL.md by website/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. */}

# Desktop Content Extraction

Extract app-rendered pages into Markdown with tables.

## Skill metadata

| | |
|---|---|
| Source | Bundled (installed by default) |
| Path | `skills/productivity/desktop-content-extraction` |
| Version | `1.2.0` |
| Author | Nous Research |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `desktop`, `extraction`, `ocr`, `drm`, `documents`, `computer-use`, `markdown`, `mermaid` |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

<!-- 변경 이력
v1.2.0 (2026-12-01): 전체 책 추출 대응 — 대량 추출 절차(팩 분할→파동 디스패치→수리 루프) 추가, 판독 중복 수리 절차 추가, check_sync.py 추가, DRM 뷰어 네이티브 해상도 캡처·UIA 네비게이션 절차 추가.
v1.1.0 (2026-11-29): 저작권 안전 재구성 규칙 추가 — 산출물은 원문 출처를 인용하지 않고 원문의 의도만 간략 요약. 판독 검사(verbatim_check) 게이트 도입.
v1.0.0 (2026-11-29): 최초 작성 — 데스크톱 앱 렌더 콘텐츠 추출 → 표/Mermaid 포함 Markdown 통합 본.
-->

# Desktop content extraction → integrated document

## When to Use

- The content lives **inside a running desktop app** — e-book viewer, PDF
  reader, IDE preview, proprietary document app.
- The goal is to turn a page/section range into one structured final
  document (Markdown, DOCX, PDF), not a one-off question about the content.

Rule it out with the section **When NOT to use this skill** at the bottom.

Use when the source content lives **inside a running desktop app** (e-book
viewer, PDF reader, IDE preview, proprietary document app) and the goal is to
turn a page range into one clean, structured final document.

Governing idea: **pick the highest-fidelity channel that is actually
available, and prove it works before committing to it.** Never assume a
channel is blocked or open — test it and read the evidence.

Second governing idea: **the deliverable is a derived work, not a
copy.** The source is read and understood, then restated in the user's
own words, reorganised around the user's own logic, with the source
book never named. Two checkers (`verbatim_check.py`,
`structure_check.py`) catch mechanical copies; they do **not** certify
copyright safety — that judgement belongs to the human. See
`references/copyright-safe-rewriting.md`.

## Step 0 — Scope and consent (do this BEFORE touching the app)

Collect: which document/app, which page range, what output format, and whether
the result is for personal study or for redistribution.

**If the user asked only for feasibility ("가능성만", "can this be done?")**,
stop at read-only recon: `list_windows`, `capture`, and filesystem inspection.
Do NOT send keys/clicks to their foreground window — foreground input
briefly raises the window and can interrupt typing. Report the option table
and ask for the page range + approval. Read-only recon is enough to answer
feasibility, and it answers it with evidence rather than opinion.

Foreground input needs its own approval anyway (it is a visible focus
change), so bundle the request: "extraction needs to briefly raise the
viewer window — OK?"

## Step 1 — Channel recon (in fidelity order)

> **The tool names below are Hermes-specific.** On another agent use
> whatever provides the same capability (screenshot / accessibility tree
> / keyboard). `references/tool-adapters.md` maps them to Claude Code,
> Codex, Gemini CLI, Cursor and generic agents. The procedure is what
> matters, not the tool name.

| Channel | Fidelity | When to use |
|---|---|---|
| A. Original files on disk | best | App caches the document locally — find the cache dir first |
| B. App's own export / print / copy | best | Only if the user authorizes and the app offers it |
| C. Accessibility (AX) tree of the rendered surface | high, structural | `computer_use(action="capture", mode="ax", app=…)` — gives headings, paragraphs, table captions as text |
| D. Screenshot → direct transcription (you read the pixels) | highest fidelity, slowest | Final pass, tables, code blocks, pages the AX tree mangles |
| E. OCR (tesseract / cloud OCR) | medium | Only if no other channel exists and volume is high |

Run A and B probes first (fast, no user disruption), then C, then decide
between C and D per page.

### Channel A — look for the app's cache directory

Many readers (e-book stores, note apps, mail clients) keep the document in
a per-document folder under the user's Documents/profile dir, named by a
UUID, with a `rights.xml` and a `thumb/` sidecar. Search the profile dir
rather than guessing the app's install path.

**Test extraction with a real tool before planning around it.** If
`pdftotext` reports "Couldn't read xref table" / "file is damaged", the file
is encrypted or obfuscated (common with DRM readers) — that is a signal to
move to the rendered-surface channels, not to keep retrying parsers.
An `encryption.xml` naming an algorithm URI like `…/enc#yspc` means the
EPUB parts are encrypted too. See `references/drm-protected-viewers.md`.

### Channel C — AX tree text extraction

`capture(mode="ax")` returns the element list, and the tool ALSO saves the
full tree (with untruncated labels) to a JSON file whose path is returned in
`elements_file`. **Parse that JSON instead of transcribing the inline
summary** — the inline list truncates long labels, the file does not.

Use `scripts/ax_content_map.py` to turn that JSON into ordered text
grouped into columns/pages, with each block tagged by role (paragraph /
heading / bullet / caption). Use `scripts/ax_text_extract.py` for the
raw ordered text.

Observed limits of AX text on a book reader: each paragraph arrives as
its own element, and long paragraphs are truncated per element (a few
hundred chars), often mid-sentence. Headings, table captions, and short
paragraphs are complete. So AX text alone yields **structured
fragments**, not a clean continuous document.

Captions matter more than they look: `▼ 표 2-5` is a separate element
from its title ` 에이전트 4대 요소`. The caption tells you a table
follows on that page — and the table body itself is an image in some
books, meaning the AX tree will NOT contain its cells. A table is then
reconstructed by reading a cropped, upscaled region of the page image
(`scripts/crop_region.py`).

### Channel D — direct transcription

When a page must be exact (definitions, code, tables, or a page where AX
truncation breaks a sentence), read the screenshot yourself and write the
text. Combine D with C: AX gives the heading/table skeleton and page
ordering; your reading of the pixels gives the sentences.

## Step 2 — Extraction loop

**Two outputs, kept apart.** The captured text is *raw material for
reading*; the deliverable is a *rewrite*. Keep them in separate folders
so the rewrite can never accidentally ship the original wording:

```
<job_dir>/
  source/page_0042.md    # verbatim capture - internal reading copy, NEVER shipped
  sections/section_001.md # rewritten deliverable sections - what ships
  scratch/               # working images
  images/                # substitute figures
  final.md               # the deliverable
```

The `source/` copy exists so the verbatim checker has something to
compare against, and so you can re-read the original wording while
rewriting. It stays internal.

For each page in the range:

1. Capture the page (`mode="vision"` for pixels, `mode="ax"` for text —
   one call can serve both needs; `mode="som"` returns both).
2. **Classify the blocks** with `scripts/ax_content_map.py <elements.json>`
   → each block tagged `paragraph` / `heading` / `bullet` / `caption`
   (`▼ 표 2-5`). A caption is a promise: if `▼ 표 2-5` appears, a table
   must follow on that page.
3. Save the **verbatim** capture to `source/page_NNNN.md` following
   `templates/page-template.md` — one block per content type, with
   `<!-- type: text|table|figure|diagram|code|callout -->` markers.
   Append-only files survive timeouts and let you resume.
4. **Rewrite into `sections/section_NNN.md`** as you go. Restate the
   content in your own words while preserving the author's intent and
   technical accuracy — never paste the source prose.
   `references/copyright-safe-rewriting.md` has the rules; the short
   version: change the words and the structure, keep the claim and the
   facts.
   **No source citation in the shipped section** — no book title, no
   author, no page number. If the original's intent needs mentioning,
   state it in one line without identifying the source.
   **Rewrite the heading too.** Section titles are the author's most
   protected expression — copy them and the document reads as a copy.
   **Reorganise.** Group by your own logic, not the book's chapter
   order.
5. **Tables**: crop the table region out of the page image and upscale
   it before reading (`scripts/crop_region.py`), then rebuild the table
   as a GFM pipe table with a caption in the document's own words
   (`**에이전트 4대 요소**`). Cell *values* are facts and may be kept;
   descriptive cell wording is the author's expression and must be
   rewritten. Cells that stay unreadable are marked `[판독 불가]`,
   never guessed.
6. **Figures**: replace the figure with a substitute — Mermaid (1),
   published free image (2), or a generated figure (3). Never insert the
   cropped page. Annotate every figure slot with the figure's intent,
   in one line, with no source reference (`references/figure-sourcing.md`).
7. Advance the page with the app's own navigation control found in the AX
   tree (`NextNaviButton`, `pageSlider`, a TOC list) — element indices
   beat raw keypresses. Verify the page indicator changed before
   continuing.
8. Spot-check: after 2–3 pages, re-read your rewritten section against
   the captured source — confirm the claim survives and the wording does
   not. A silently empty channel (clipboard blocked, DRM-encrypted
   file) wastes far more time than an early check.

Append each batch to disk, then aggregate programmatically — do not count
or concatenate pages in your head.

### Reading a region of the page image

Cell text in a two-up page capture is ~7px tall — unreadable in the
full-page image. Crop and upscale first:

```
python3 scripts/crop_region.py page.png out.png --x0 0.02 --y0 0.30 --x1 0.48 --y1 0.80 --scale 3
```

Coordinates are **fractions of the image** (0..1), so one command works
for any capture size; `--grid` overlays a labelled 10% grid for
finding the region. Then read `out.png` with your vision capability
(Hermes: `vision_analyze`).

Do not try to convert AX bounds into crop coordinates: AX reports
native desktop pixels spanning **all** windows of the app (a reader
renders several pages side by side, some at negative x) while a window
capture is resized to that window — the two do not line up. Pick the
region from the image.

## Step 2b — Large books: chunk, delegate, repair

Past roughly 10 sections, one agent writing one section does not
scale. Split the source into **rewrite packs** first, then dispatch the
packs as parallel subagents, then run an assembly-and-repair loop until
the gate passes.

The full procedure — pack boundaries, the rewrite brief, wave sizing,
rate-limit handling, assembly with heading demotion, and the repair
loop — is in **`references/large-scale-extraction.md`**. Load it before
starting a whole-book job.

The short version:

1. **Chunk** the source into `packs/pack_NN.md` by chapter topic (not
   by page count), ~20–40 KB each, with a `manifest.json` recording the
   page range of every pack.
2. **Write the rewrite brief once** — self-contained, including the
   OCR-confusion table found in this book and the absolute
   prohibitions (no title, no author, no page number, no source URL).
3. **Pilot one pack** with one agent and check it yourself before
   dispatching the rest.
4. **Dispatch in waves of 8–10.** A 30-agent fan-out hits provider rate
   limits (`HTTP 429`) and wastes a wave. Re-dispatch only the failures,
   smaller, after the limit resets.
5. **Assemble** in your own order, demote every heading level by one so
   the document keeps a single H1, and build the TOC from the sections'
   own H1s with GitHub-slug anchors.
6. **Repair loop**: assemble → gate → per-file repair briefs → dispatch
   repairs → **re-assemble** → gate → until `VERBATIM=0`.

Each agent must write a **distinct output file**; two agents on one file
will clobber each other. See `references/verbatim-overlap-repair.md` for
the repair mechanics.

## Step 3 — Assemble the final document

**Default deliverable is Markdown** (`final.md`), where each kind of
source content keeps its own Markdown form: paragraphs as prose,
headings as `##`/`###`, lists as `- `, **tables as GFM pipe tables**
with the book's caption, and **figures replaced by substitutes**
(Mermaid / free image / generated figure) — never by the captured page.
See `references/content-blocks.md` for the full mapping and
`references/figure-sourcing.md` for the figure policy.

The deliverable is a **derived work** — study notes / teaching material
that can be redistributed. It contains no reproduced source prose.

1. Merge the rewritten sections in order:

   ```
   python3 scripts/assemble_final.py sections final.md \
     --glob "section_*.md" --title "…" --toc \
     --note "AI 에이전트의 구성 요소와 동작 원리를 정리한 학습 자료" \
     --use-note "개인 학습 및 교육·참고자료" \
     --license "CC BY 4.0" \
     --marker section
   ```

   The front matter states what the document is and its license — **not**
   where it came from. `--source-book` / `--range` / `--derived-note`
   exist but are only emitted with `--show-source-meta`, for the user's
   own internal copy.
2. Normalize: unify heading levels, keep the wording of the rewritten
   body, keep each caption with its table/figure, and make sure no
   section names the source book or a page number.
3. Verify everything before delivery:
   - `scripts/verbatim_check.py final.md --source source/ --min-run 40`
     → **`VERBATIM=0` is the release gate.** Any 40+ character run
     matching the source must be rewritten. 30–39 char runs are
     `REVIEW`: look, and rewrite unless it is a marked quotation.
   - `scripts/structure_check.py final.md --source source/`
     → **`VERDICT=PASS`.** Catches what the prose check cannot: copied
     section headings, tables reproduced cell for cell, identical code
     blocks, copied bullet lines. A deliverable whose prose was
     rewritten but whose heading and table were kept passes the prose
     check and fails this one — that hole was found and closed during
     development.
   - `scripts/mermaid_check.py final.md --render out/` → `ISSUES=0` and an
     `.svg`/`.png` per block. A diagram that does not render is worse
     than no diagram.
   - `scripts/table_check.py final.md` → `ISSUES=0`: header separator,
     row/header column count, empty cells, unescaped `|`, and tables
     glued to prose without a blank line.
   - `scripts/check_sync.py final.md --sections sections/` → every
     section body is present in the assembled document. Run this after
     any repair pass: a repair that lands in a section but not in
     `final.md` leaves the deliverable carrying the old wording.
   - **Then make the judgement the scripts cannot make** — substance,
     transformation, publisher licence terms. See
     `references/copyright-safe-rewriting.md` → "Beyond the mechanical
     checks". A passing run means *no mechanical copy was found*, not
     *the document is cleared*.
   - **Audit the deliverable for source metadata** — book title, author,
     page numbers, "원문", "이 책", the author's repository URL, and
     process words like "OCR" must all be **0**. This is a separate
     check from the gate scripts; run it with a regex sweep.
   - **The gate needs `source/`.** Run every check *before* the cleanup
     in Step 4 — once the capture is deleted the deliverable can no
     longer be re-verified.
4. Optional other formats (`scripts/to_docx.py final.md final.docx
   [--render-dir out/]`) — check availability first (`python-docx`,
   `pymupdf`); install what is missing (`python3 -m pip install
   python-docx`) rather than downgrading the deliverable to plain
   Markdown without saying so. Note: `python` and `python3` can be
   different environments on this machine — check `sys.executable` and
   use the one that has pip.

### What ships and what does not

| Folder | Ships? |
|---|---|
| `sections/` | yes — the rewritten content |
| `images/` | yes — substitute figures only |
| `SOURCES.md` | yes — external image provenance (about the images, not the book) |
| `final.md` | yes — the deliverable |
| `source/` | **no** — verbatim capture, internal only |
| `packs/` | **no** — rewrite units, internal only |
| `scratch/` | **no** — working images and scripts, deleted |

Delete `source/`, `packs/` and `scratch/` before handing the document
over. The verbatim source copy next to a redistributable document
defeats the whole point of the rewrite.

**Keep a copy of `final.md` and `sections/` outside the job directory**
before cleaning up. If the delivery folder is later emptied, the
deliverable can be re-staged from the job directory without re-running
the extraction.

### Combined channel (recommended default)

Run C and D together rather than picking one. AX gives the structure and
most of the prose cheaply; reading the screenshot fixes the truncated
paragraphs, tables, and code. Transcribe from the image, use the AX text
as the skeleton and a cross-check — the two disagreeing is the signal that
one of them cut something.

## Step 4 — Clean up the capture artifacts

**Captured images are working material, not deliverables. Delete them
once their content is in the Markdown.**

A single book page yields several images: the window screenshot, the
cropped table region, the upscaled crop, the rendered diagram PNG. Kept
around they are pure disk weight — and, worse, they are copies of
copyrighted book content sitting next to the extracted text.

Work inside one directory per job (e.g. `<job>/pages/`, `<job>/images/`)
so cleanup is unambiguous, then run:

```
python3 scripts/cleanup_captures.py <job_dir> --keep-final          # dry run
python3 scripts/cleanup_captures.py <job_dir> --keep-final --apply  # delete
```

- `--keep-final` keeps every image referenced from a `.md` in the job
  directory (the **substitute** figures you created or downloaded) and
  deletes the rest: page captures, table crops, upscaled crops.
- The script is a **dry run by default** and logs every deletion to
  `<job_dir>/cleanup.log`.
- Only image files inside the given directory are touched. Never point
  it at a folder holding the user's own files — it is scoped to
  extraction artifacts by design.
- Report the reclaimed size in the final summary.

Order of operations: crop and read first, substitute the figure, write
the Markdown, verify, **then** delete. Deleting before the content is
transcribed loses the evidence you would need to re-check a cell.

Because captured regions are never embedded, the deliverable normally
holds only generated figures and properly licensed free images. If the
document needs no images at all, delete the whole `images/` folder and
run the script without `--keep-final`.

## App-specific runbooks

Load the reference for the concrete app when one exists:
`references/yes24-ebook-runbook.md` — YES24 eBook viewer on Windows
(two-up spreads, AX element indices for page navigation, background
input being refused, DRM cache layout).

`references/mermaid-authoring.md` — diagram-type choice, the label
quoting rules that actually break the Mermaid parser, and the
verify-before-deliver loop.

`references/content-blocks.md` — how each kind of source content
(text / table / figure / diagram / code / callout) maps to Markdown,
plus the table-reading and figure-embedding procedures.

`templates/page-template.md` — the per-page capture contract: one
`<!-- type: ... -->` marker per content block, with the caption and
source-page rules that must hold.

`references/tool-adapters.md` — how to run this workflow on Claude Code,
Codex, Gemini CLI, Cursor or any other agent: which capability maps to
which tool, and what to do when the AX tree is unavailable.

`references/cleanup-policy.md` — what counts as a disposable capture
artifact, what must survive, and the order of operations (transcribe →
verify → delete).

`references/figure-sourcing.md` — the figure substitute order (Mermaid
→ free image → generated), the licence rules for free images, and the
`<!-- figure-intent -->` annotation format.

`references/copyright-safe-rewriting.md` — how to restate the source
without reproducing it, what must stay unchanged, the release
checklist, and the front-matter template for a redistributable derived
work.

`references/large-scale-extraction.md` — whole-book extraction: chunking
the source into rewrite packs, the shared rewrite brief, dispatching
subagents in waves without hitting rate limits, assembling with heading
demotion, and the repair loop.

`references/verbatim-overlap-repair.md` — clearing the release gate in
bulk: how the checker measures, how to calibrate before editing, the
code-block/table/sentence repair patterns, and how to brief a repair
agent safely.

`references/drm-protected-viewers.md` — reading a DRM book from the
rendered surface: native-resolution capture, OCR tuning, and UIA
navigation when mouse coordinates do not work.

`templates/figure-slot.md` — copy-ready blocks for each substitute
method plus the annotation field checklist.

## Portability

The skill follows the open **Agent Skills** specification
(https://agentskills.io/specification), so the same folder installs into
Claude Code (`~/.claude/skills/`), Codex / Cursor / Copilot / Gemini CLI
(`~/.agents/skills/`), and Hermes.

Export a portable copy with spec-compliant frontmatter (this directory
carries Hermes-only fields that the spec validator rejects):

```
python3 scripts/export_portable.py <out_dir> --zip
skills-ref validate <out_dir>/desktop-content-extraction
```

`scripts/export_portable.py` rewrites the frontmatter into the spec
shape, relaxes the machine-specific Mermaid renderer path into a
relative one, and adds an `INSTALL.md` with the install table. The
`scripts/` are plain Python and Node — no Hermes dependency.

## Pitfalls

- **Do not assume clipboard copy works.** Copy is frequently blocked in
  DRM/proprietary readers; verify by reading the clipboard back, and fall
  back to the AX tree instead of trying more key combinations.
- **Do not assume the local file is the plain document.** Readers that
  enforce DRM ship encrypted/derived copies; a parser failure here means
  "switch channel", not "install more parsers".
- **Do not send foreground input during a feasibility-only question.**
- **Do not page through without verifying the page indicator** — readers
  often show two pages per screen and reset to a stored position on reload.
- **Do not OCR when the text is selectable.** OCR on crisp rendered text
  introduces errors that a direct reading or AX extraction avoids.
- **Do not trust one capture's element indices.** They are only valid for
  that capture; re-capture AX after every page advance.
- **Do not assume background key input works.** Some reader window
  classes refuse it (`code: "background_unavailable"`); ask for the
  one-time foreground approval instead of retrying in a loop.
- **Do not fight DRM.** An unreadable local file plus a blocked clipboard
  means the rendered surface is the channel — that is a switch, not a
  failure.
- **Do not ship an unrendered Mermaid block.** Parse errors are silent in
  Markdown viewers (the block just disappears or shows raw text). Always
  run `scripts/mermaid_check.py` before delivery.
- **Do not invent diagram content.** Diagrams must be reconstructions of
  what the extracted text says, captioned with the figure's intent —
  never with the source book, author or page number.
- **Do not ship an unverified table.** Run `scripts/table_check.py` —
  a row/header column mismatch silently breaks the table in some
  renderers and misleads in others.
- **Do not guess an unreadable cell.** Mark it `[판독 불가]`; a guessed
  number in a spec table is worse than a blank.
- **Do not emit a caption without its content.** `▼ 표 2-5` with no
  table under it is a broken promise.
- **Do not let a raw `|` sit inside a table cell.** A pipe inside a
  code span (`` `|| plan mode on` ``) splits the cell and breaks the
  row count — escape it as `\|\|`. `table_check.py` catches this as
  "row has N cells, header has M".
- **Do not leave a Mermaid node label unquoted when it contains
  brackets or parentheses.** `A[작업 분석(Analysis)]` and
  `A([작업 분석])` both fail to parse. Normalise to `A["작업 분석"]`.
- **Do not convert chart data into a Mermaid diagram.** Photos, charts
  and screenshots stay images; only flows get redrawn.
- **Do not embed the captured page.** A cropped region of a commercial
  book is protected content. Substitute it — Mermaid (1), published
  free image (2), or a generated figure (3) — and record the original's
  intent in a `<!-- figure-intent: ... -->` annotation.
- **Do not skip the intent annotation.** A substituted figure without a
  recorded intent is an unexplained change to the source document.
- **Do not use a paid or unclear-license image.** Free sources with
  explicit licenses only (Wikimedia Commons, Unsplash, Pexels, Pixabay,
  Openverse), and record URL + license in `SOURCES.md`.
- **Do not leave capture images behind.** They are working material.
  After the Markdown is written and verified, delete them with
  `scripts/cleanup_captures.py` (dry run first). Copyrighted page images
  sitting next to the extracted text is a liability, not a backup.
- **Do not paste the source prose.** The deliverable must be a
  transformation: change the words and the structure, keep the claim,
  the facts and the technical accuracy. A copied paragraph makes the
  document a reproduction, not a redistributable derived work.
- **Do not cite the source book in the deliverable.** No book title,
  no author, no page number, no "원문 …쪽". The document stands on its
  own as the user's own material about the subject. Where the original's
  intent needs noting, state it in one line without identifying it.
  (The license of a *downloaded image* still needs its credit line.)
- **Do not skip the verbatim check.** `scripts/verbatim_check.py` with
  `VERBATIM=0` is the release gate. Run it after every rewrite pass — and
  run it on the **assembled** `final.md`, not on the individual sections:
  the checker joins consecutive bullets into one paragraph, so a match can
  span two bullets that each look clean on their own.
- **Do not skip the structure check.** `scripts/structure_check.py` with
  `VERDICT=PASS`. A rewritten paragraph that keeps the source's heading
  and table passes the prose check and fails this one.
- **Do not treat a passing check as a legal clearance.** It means *no
  mechanical copy was found*. Substance, transformation and the
  publisher's licence terms are your judgement — or a lawyer's, for
  anything published or sold.
- **Do not ship the `source/` folder.** The verbatim capture is
  internal reading material; shipping it next to a rewritten document
  defeats the rewrite.
- **Do not paraphrase away the substance.** Intent is the invariant:
  the reader must come away with the author's actual claim, not a
  vaguer version of it.
- **Do not delete before transcribing.** The crop is the only evidence
  for a cell you are not sure about. Read first, then clean up.
- **Do not delete `source/` before the release gate.** The gate
  compares the deliverable against the capture. Once `source/` is gone
  the document cannot be re-verified, and a later repair wave has
  nothing to check against. Gate first, then clean up.
- **Do not run the gate on the section files.** Run it on the assembled
  `final.md` — the checker joins consecutive bullets into one paragraph,
  so a match can span two bullets that each look clean alone.
- **Do not dispatch more than ~10 agents at once.** Provider rate
  limits turn a large fan-out into a wave of `HTTP 429` failures.
- **Do not give two agents the same output file.** They will clobber
  each other, and the loser's edit can silently undo the winner's.
- **Do not identify a repair by line number alone.** Section files
  change while other agents work on them. Match on the text, assert
  the match is unique, and re-verify after saving.
- **Do not repair sections without re-assembling.** `final.md` is a
  separate artifact; the gate will keep failing on wording that no
  longer exists in `sections/`. Run `scripts/check_sync.py` to catch it.
- **Do not trust a delegated agent's "saved successfully".** It is a
  self-report. Check the file exists, has content, and passes the
  gates before telling the user the work is done.
- **Do not assume the deliverable folder still exists.** If a step
  fails with a missing path, re-copy from the job directory rather
  than re-running the extraction.

## When NOT to use this skill

- The document is a plain file on disk (use `pdf`, `microsoft-office`, or
  `read_file`).
- The content is a web page (use `browser_exec` / `web_extract`).
- The user wants a summary of one short document (just read and answer).
