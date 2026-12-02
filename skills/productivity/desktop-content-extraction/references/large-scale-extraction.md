# Large-scale extraction — 30+ sections, whole books

Extracting a whole book is not the same job as extracting a chapter.
The SKILL.md flow assumes one agent writes one section. Past roughly
10 sections you must **split the work across agents** and add an
assembly and repair loop.

## Shape of the job

```
<job_dir>/
  source/page_NNNN.md     # verbatim capture, internal only
  packs/pack_NN.md        # a rewrite unit: source pages + brief
  packs/manifest.json     # id, title, page range, byte size
  sections/section_NN.md  # rewritten deliverable sections
  scratch/                # scripts, briefs, backups — all deleted at the end
  final.md                # the deliverable
```

`packs/` is the key idea: **the source is chunked into self-contained
rewrite units before any rewriting starts.** Each pack carries its own
page range so an agent can work on it without seeing the whole book.

## Step 1 — Chunk the source into packs

Build packs from the **chapter structure**, not by page count. First
recover the table of contents from the captured front matter, then split
each chapter so no pack crosses a topic boundary.

```python
# manifest entry
{"id": "14a", "title": "채팅 API 구현 - 설계와 검증",
 "first": 415, "last": 438, "bytes": 41230}
```

Rules that matter:

- **A pack is one agent's whole job.** Too small wastes setup; too large
  risks a truncated section. Roughly 20–40 KB of source per pack worked
  well.
- **Keep the page range contiguous.** Verify with `manifest.json` that
  the ranges tile the range with no gaps and no overlaps.
- **Split a chapter that is too big** into `NNa` / `NNb` with a title
  that states the split (`- 설계와 검증`, `- 완성도와 통합`).
- The title in the manifest is a **working label**. The final section
  heading is the agent's own, rewritten wording.

## Step 2 — Write the rewrite brief once

One brief file, given to every agent. It must be self-contained: an
agent sees only its pack and the brief.

Contents:

1. **What to produce** — a Korean-language study document for that pack.
2. **Rewrite rules** — change the words and the structure, keep the
   claim, the facts and the technical accuracy.
3. **Absolute prohibitions** — no source title, no author, no page
   number, no "원문 …쪽", no author repository URL.
4. **OCR repair** — a table of the recurring OCR confusions found in
   *this* book (dotted numbers losing their dots, Latin brand names read
   as Hangul, `l`/`I`/`1`/`|` swapped inside identifiers). Handing this
   list to the agent saves a round trip and prevents the garbled tokens
   from reaching the deliverable.
5. **How to mark damage** — `[판독 불가]` for unreadable cells,
   `[복원]` on a reconstructed code block. Never guess.
6. **Length** — 60–85% of the pack's unique source content. Measure
   against the *deduplicated* length: a two-up spread captured twice
   inflates the raw byte count.
7. **Structure** — one H1, `##` per topic, `###` below that; tables as
   GFM pipe tables with re-ordered columns; figures as Mermaid with a
   `<!-- figure-intent: … -->` annotation; example prompts as `- "…"`
   or as fenced blocks.
8. **Tooling notes** — `read_file`/`write_file` may fail with
   "Terminal environment unavailable"; use `execute_code` with
   `open(path, encoding="utf-8")` instead.

## Step 3 — Dispatch in waves

Dispatch the packs as parallel subagents, **in waves of 8–10**, not all
at once. A single 30-agent fan-out will hit provider rate limits
(`HTTP 429: too many concurrent requests`) and burn a wave on failures.

- Give each agent: the pack path, the brief path, the output path, and
  the OCR-confusion list.
- Give each agent **a distinct output file**. Two agents writing the
  same file will clobber each other.
- Have the agent report the saved path and a summary.

### When a wave comes back with failures

Do not re-dispatch immediately into the same saturation. Wait for the
rate limit to reset, then re-dispatch **only the failed packs**, in a
smaller wave. Verify afterwards that every expected section file exists
and is non-empty.

### Sanity-check a pilot first

Run one pack through one agent before dispatching the rest, and check
the result yourself: does it follow the brief? are the OCR errors
corrected? is the structure right? A bad brief discovered after 30
sections costs 30 rewrites.

## Step 4 — Assemble

Concatenate the sections in your own order — **not** the book's chapter
order. Write the order to a TSV (`id<TAB>title`) so it is editable.

Each section file starts with its own H1. In the assembled document that
becomes H2, and **every heading level shifts down by one** so the
document keeps a single H1:

```python
for line in text.splitlines():
    m = re.match(r"^(#{1,5})\s+(.*)$", line)
    out.append("#" * (len(m.group(1)) + 1) + " " + m.group(2).strip()
               if m else line)
```

Build the table of contents from the **sections' own H1s**, and derive
the anchor with the GitHub slug rule: lowercase, non-word characters to
`-`, trim the edges. Korean characters survive as word characters.

```python
def slug(t): return re.sub(r"[^\w가-힣]+", "-", t).strip("-").lower()
```

Verify every TOC anchor resolves to an existing H2 — a broken anchor is
a dead link in the deliverable.

## Step 5 — Repair the gate

Assemble, then run the gate. It will not be zero on the first pass —
expect a few hundred findings across 30 sections.

Follow `references/verbatim-overlap-repair.md`. The loop is:

```
assemble → gate → build per-file repair briefs → dispatch repairs
        → re-assemble → gate → …  until VERBATIM=0
```

The **re-assembly step is mandatory after every repair wave.** Repairs
land in the section files; `final.md` is a separate artifact.

### What to put in the brief

Per finding: the file, the current text of the line, the matched
fragment, and the rule. Give the agent the **text**, not only the line
number — section files drift while other agents work on them.

### Budget for several rounds

Clear the bulk mechanically (prompts into code blocks, identifier lists
into tables), then spend the remaining findings on genuine sentence
rewrites. A 40-character run inside a long paragraph is usually a
technical term and can stay; a run covering ≥75% of a short paragraph
is a copied sentence and must go.

## Step 6 — Verify and deliver

1. `verbatim_check final.md --source source/ --min-run 40` → `VERBATIM=0`
2. `structure_check final.md --source source/` → `VERDICT=PASS`
3. `table_check final.md` → `ISSUES=0`
4. `mermaid_check final.md --render out/` → `ISSUES=0`
5. `scripts/check_sync.py final.md --sections sections/` → every section
   body present in the assembled document.
6. Metadata audit — book title, author, page numbers, "원문", "이 책",
   author repository URL, and OCR-process words like "OCR" all must be
   **0**.
7. Structural audit — one H1, TOC anchors all resolve, code fences
   balanced.
8. Export DOCX with the diagrams rendered:
   `scripts/to_docx.py final.md out.docx --render-dir out/`.
   Without `--render-dir` the Mermaid source is left as text.
9. Copy `final.md`, the DOCX and `sections/` to the delivery folder.
   Write a `SOURCES.md` recording that all figures are Mermaid
   reconstructions and that no external image was used.
10. **Only now** delete `source/`, `scratch/`, the capture folder and
    any OCR virtualenv. Report the reclaimed size.

## Pitfalls that cost real time here

- **A stale line number in a brief.** Sections change between the
  finding and the repair. Anchor on text, assert a unique match, and
  re-verify after saving.
- **Two agents on one file.** Give each agent its own output path.
- **One giant fan-out.** Rate limits turn it into a wave of failures.
- **Repairing sections but not re-assembling.** `final.md` keeps the
  old wording and the gate keeps failing.
- **Deleting `source/` before the gate.** The gate needs it; once it is
  gone the deliverable cannot be re-verified.
- **Counting pages by file.** A two-up spread yields one file holding
  two pages — verify coverage as `files × 2` against the page total,
  and check the first/last page numbers in the capture metadata.
- **Trusting a delegated summary.** "Saved successfully" is a
  self-report. Check the file exists, has content, and passes the
  gates before reporting the work as done.
- **Letting a delegated agent's report become your answer.** When a
  late notification arrives for a batch you already consumed, verify
  the artifact instead of re-doing the work.