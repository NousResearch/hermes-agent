# Figure sourcing policy — never embed the captured page

**Captured images are never inserted into the deliverable.** A cropped
region of a commercial book page is a copy of protected content. The
Markdown gets a *substitute* figure, and the substitute is annotated
with the **intent** of the original — no source, no page number.

## The order (do not skip ahead)

| # | Method | Use when | Cost |
|---|---|---|---|
| 1 | **Redraw as Mermaid** | the figure is a flow, architecture, sequence, lifecycle, hierarchy, or data model | free, editable, text-searchable |
| 2 | **Use a published free image** | the figure is a photo, a real chart with real data, a logo, or a screenshot of a product | needs a search + license check |
| 3 | **Generate a similar figure** | the figure is a conceptual layout / infographic that has no free equivalent and cannot be expressed as Mermaid | needs authored HTML/CSS, rendered to PNG |

Applied in that order. A flow diagram does not become a stock photo
because method 2 was easier.

## The intent annotation (required for every substitute)

Every figure slot in the deliverable carries an HTML comment stating
what the figure conveys — and nothing else:

```markdown
<!-- figure-intent: 에이전트를 구성하는 네 가지 요소와 각 요소가 맡는 역할 -->

```mermaid
flowchart LR
    ...
```

> **에이전트 4대 요소**
```

The comment is invisible in the rendered document but records the
decision for a reviewer and for anyone regenerating the document later.
Keep it immediately **above** the figure.

**Do not put the source in it.** No book title, no author, no page
number, no "원문", no "출처". The document reads as the user's own
material about the subject; an attribution would turn it into a
derivative of that book.

Field checklist:

- **what** — what the figure conveys, in the document's own terms
- **why it matters** — the point it makes (optional but useful)

The provenance of the *image* (method 2) is a different matter and does
need recording — see below.

## Method 2 — published free images

Sources with licenses that permit reuse (check each item's license):

| Source | License | Note |
|---|---|---|
| Wikimedia Commons | mostly CC / public domain | per-file license, attribution usually required |
| Unsplash | Unsplash License | free, no attribution required (appreciated) |
| Pexels | Pexels License | free, no attribution required |
| Pixabay | Pixabay Content License | free |
| Openverse | aggregated CC-licensed media | search across sources, per-item license |

Rules:

- Record the **URL, author and license** of the image in a `SOURCES.md`
  next to the document, and keep a short credit line under the figure.
  That credit is about the *image*, not the book.
- Prefer public domain / CC0 / CC-BY over anything with "no derivatives"
  or a non-commercial clause.
- Do not use an image whose content is a screenshot of the same book.
- Search by the *concept* (e.g. "server room", "team collaboration"),
  not by the book's caption.
- Download the file into `images/` and keep it.

```markdown
<!-- figure-intent: 여러 AI 에이전트가 중앙 오케스트레이터를 통해 사용자와
     상호작용하는 멀티 에이전트 시스템의 구조 -->

![멀티 에이전트 시스템 구조 - 중앙 오케스트레이터를 통해 동작하는 여러 AI 에이전트](images/fig_3_2_multiagent.png)

> 출처: Wikimedia Commons (CC BY-SA 4.0)
```

## Method 3 — generated figures

When neither Mermaid nor a free image fits (a conceptual layout,
a comparison infographic, a teaching diagram), author an HTML/CSS figure
and render it:

```
node scripts/render_html.js figures/fig_2_5.html images/fig_2_5.png --width 1400 --height 700
```

- Author the HTML yourself; the output is original work.
- Korean renders correctly with `font-family: 'Malgun Gothic', sans-serif`.
- Keep the layout flat and legible; no decorative gradients.
- Add the source note inside the figure itself (small, muted) so the
  image carries its provenance even when copied out of the document.
- `--full-page` captures the natural height instead of a fixed viewport.

## Method 1 — Mermaid details

See `references/mermaid-authoring.md` for diagram-type selection, the
label-quoting rules that break the Mermaid parser, and the
verify-before-deliver loop.

## What is NOT allowed

- Inserting the cropped page region as `![](images/...)`.
- Embedding the full page screenshot.
- Naming the source book, author or page number in the figure slot,
  the caption or the intent annotation.
- Using a book-cover image or a publisher marketing image.
- Using a paid/stock image without a license.
- Leaving a figure slot with no substitute and no annotation — if a
  figure genuinely cannot be substituted, write a one-line description in
  its place and say so in the annotation.

## Cleanup consequence

Because captured regions are never embedded, the deliverable normally
contains only:
- figures that were **generated** (yours, safe to keep), and
- figures that were **downloaded from a free source** (licensed, keep
  and credit).

Everything else — page captures, crops, upscaled regions — is deleted
by `scripts/cleanup_captures.py`. Run it with `--keep-final` so the
substitute figures survive.
