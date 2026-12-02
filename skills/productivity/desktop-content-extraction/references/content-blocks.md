# Content-block mapping: text, tables, figures → Markdown

A captured book page mixes three kinds of content. Each needs a different
Markdown form, and mixing them up is what makes an extracted document
unreadable.

| Source content | Markdown form |
|---|---|
| paragraph | plain paragraph |
| section heading | `##` / `###` (level from the AX block role) |
| bullet list | `- ` items |
| **table** | GFM pipe table + bold caption line above it |
| **flow / architecture diagram** | ```mermaid block |
| **photo, screenshot, chart, scanned figure** | substitute figure (Mermaid / free image / generated) + `<!-- figure-intent -->` annotation |
| code / command | fenced code block with the language tag |
| callout / note box | `> ` blockquote |

## Step 1 — classify every block before writing

`scripts/ax_content_map.py <elements.json>` prints each block tagged:

```
[CAP] ▼ 표 2-5          <- table caption: a table follows here
[CAP+] 에이전트 4대 요소  <- the caption's title, same visual line
[H2 ] 판단력: LLM 기반 추론 엔진   <- heading
[BUL] • 단기 기억(Short-term): ...  <- bullet
[   ] 본문 문장...        <- paragraph
```

Height alone misclassifies (a 3-line paragraph is taller than a
one-line heading), so the script combines box height with text length and
the `▼ 표 N-M` / `▼ 그림 N-M` caption marker.

**A caption is a promise.** `▼ 표 2-5` means a table follows on that
page. If you write the caption but no table, the document lies. Either
transcribe the table or say the table could not be read.

## Step 2 — tables

### Caption format

Keep the book's own numbering so the reader can find the table in the
original:

```markdown
**표 2-5 에이전트 4대 요소**

| 요소 | 설명 | 핵심 |
|---|---|---|
| 판단력 | LLM 기반 추론 엔진 | 의사결정 |
```

- The book prints the caption as `▼ 표 2-5` + a separate title element.
  Merge them into one line: `**표 2-5 에이전트 4대 요소**`.
- Put the caption **above** the table (GitHub renders a caption below
  the table, but book convention is above, and readers of an extracted
  document expect the numbering first).
- Add the source page under the table:
  `> **에이전트 4대 요소**`

### Reading a table accurately

Table cells in a two-up page capture are ~7px tall — not reliably
readable in a full-page screenshot. Crop and upscale the table region
first:

```
python3 scripts/crop_region.py page.png table.png --x0 0.02 --y0 0.30 --x1 0.48 --y1 0.80 --scale 3
```

Coordinates are **fractions of the image** (0..1) so the same command
works for any capture size. Use `--grid` once to get a labelled 10%
grid, read the region off it, then crop without the grid.

Read the cropped image and transcribe cell by cell. Never guess a cell
that is unreadable — write `—` or `[판독 불가]` and keep going.

### Table rules

- Every row must have the same number of cells as the header. A row that
  looks short usually means a cell contained a raw `|` that split it.
- A `|` inside a cell must be escaped: `a \| b`.
- Empty cells stay empty, but the column count must still match.
- No merged cells in GFM. If the original has merged cells, repeat the
  value in each spanned row, or add a note below the table.
- Very wide tables (>6 columns) or tables that only make sense as a
  grid: split into two tables ("앞부분/뒷부분") and note the split.
- Long cell text: keep it in the cell, do not truncate. If a cell
  contains a list, use `<br>` between items.
- Numeric columns: right-align with `---:` only when it aids reading;
  do not change the values.

### Verify

```
python3 scripts/table_check.py final.md
```

Reports: missing header separator, row/header column mismatch, empty
cells, unescaped pipes, and a table glued to a prose line without a
blank line. Must be `ISSUES=0` before delivery.

## Step 3 — figures and diagrams

**Never insert the captured page region into the deliverable.** The
substitute order is fixed:

1. **Mermaid redraw** — flow, architecture, sequence, lifecycle, model
2. **Published free image** — photo, real chart, logo (URL + license)
3. **Generated similar figure** — authored HTML rendered to PNG
   (`scripts/render_html.js`)

Full policy, licence guidance and the annotation format:
`references/figure-sourcing.md`. Copy-ready blocks:
`templates/figure-slot.md`.

### The intent annotation

Every figure slot carries a comment above it recording what the
original conveyed and how it was replaced:

```markdown
<!-- figure-intent: 에이전트를 구성하는 네 가지 요소와 각 요소가 맡는 역할 -->
```

Fields: what / why / method / source (method 2) / page.

### Using a free image

```
python3 scripts/crop_region.py page.png scratch/table_2_5.png --x0 0.02 --y0 0.30 --x1 0.48 --y1 0.78 --scale 2
```

is for READING only. The substitute is a different file:

```markdown
![멀티 에이전트 시스템 구조](images/fig_3_2_multiagent.png)

> 출처: Wikimedia Commons (CC BY-SA 4.0)
```

- Alt text describes the content, not the file.
- Image paths are **relative** to the .md file, so the folder travels
  with the document.
- Keep the image and its caption adjacent.
- Record every external image in `SOURCES.md` (URL, author, license).

### Generating a figure

```
node scripts/render_html.js figures/fig_2_5.html images/fig_2_5.png --width 1400 --height 700
```

Korean renders correctly with `font-family: 'Malgun Gothic', sans-serif`.
Put the source note inside the figure too, so provenance survives a copy.

### Captured images are temporary

The window capture, the cropped region and the upscaled crop are working
material for READING. Keep them in a `scratch/` subfolder of the job
directory and delete them once the substitute is in place and the
document is verified:

```
python3 scripts/cleanup_captures.py <job_dir> --keep-final --apply
```

Only the substitute figures referenced by the final Markdown survive.
See `references/cleanup-policy.md`.

### Tables and figures together

A table may be delivered as a reconstructed Markdown table (readable,
searchable) **plus** a Mermaid or generated figure that shows its
structure. Say so in the caption. Never pair it with the cropped
original.

## Ordering rules for the integrated document

- Keep the book's reading order (left page then right page; a two-up
  spread is two pages, not one).
- A table caption and its table stay together — never split them with
  a heading or a diagram.
- A figure and its caption stay together.
- Do not let a section heading become the last thing on a page: if a
  heading has no body under it yet, either pull the following page's
  body up or move the heading down.
