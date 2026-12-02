# Mermaid diagrams in extracted documents

The final deliverable is **Markdown**. Mermaid fenced blocks render as
diagrams on GitHub, VS Code, Obsidian, Notion, and in this chat app, so
flowcharts / architecture / sequence / state / class / gantt / ER
diagrams go straight into the `.md` file.

## Hard rules (verified against mermaid 11.17.2 by rendering)

| Label content unquoted | Result |
|---|---|
| `,` `;` `:` `#` plain words | renders fine |
| `(` `)` `{` `}` `[` `]` `|` | **Parse error** -> must be quoted: `X["괄호 (포함)"]` |

### The bracket-shape trap

The quoting rule is about the **label**, but the delimiters around it
also encode the node *shape*, and the two get confused easily:

| Written | Shape | Problem |
|---|---|---|
| `A[작업 분석]` | rectangle | brackets inside the label break it -> `A["작업 분석]"` |
| `A([작업 분석])` | stadium/rounded | the `([` reads as a bracketed label -> `A["작업 분석"]` |
| `A[(데이터)]` | cylinder/database | the label contains parens -> `A["데이터"]` |
| `A["작업 분석"]` | rectangle | **safe** — the shape is not worth losing |

Normalising every shape to a plain quoted rectangle
(`A["…"]`) is the reliable move: it renders, and the reader loses
nothing that the caption does not already say. When you do want the
shape, quote the label and keep the delimiters: `A[("데이터")]`.

- Node ids must not be Mermaid keywords: `end`, `graph`, `subgraph`,
  `class`, `style`, `click`, `direction`, `note`, `loop`, `alt`, `par`,
  `rect`, `state`, `activate`. Use `flow_end`, `grp_client`, etc.
- `flowchart` needs a direction on the first line: `flowchart TD`,
  `flowchart LR`, `flowchart TB`.
- A label containing `:` is fine unquoted, but a label containing `:` AND
  an edge on the same line can confuse the parser — quote it anyway.
- Korean text renders correctly (tested, Malgun Gothic present).
- A table cell or prose line containing `(` next to a node label can be
  misread as a shape — quote labels defensively when the surrounding
  text is dense with brackets.

## Diagram type selection

| Content shape | Type |
|---|---|
| process / decision flow | `flowchart TD` |
| component / system structure | `flowchart LR` with `subgraph` |
| message exchange over time | `sequenceDiagram` |
| lifecycle / mode changes | `stateDiagram-v2` |
| data model | `classDiagram` or `erDiagram` |
| schedule / plan | `gantt` |
| proportions | `pie` |
| hierarchy | `mindmap` |

## Authoring rules for book-derived diagrams

1. **Diagrams must be derived, not invented.** Every node and edge must
   trace back to the extracted text. If the book describes a 3-step
   loop, the diagram has 3 nodes — do not pad it with plausible-sounding
   extras.
2. **Annotate the figure's intent, not its origin.** Use the
   `<!-- figure-intent: … -->` comment. Never name the source book,
   author or page number — the deliverable must stand on its own. The
   shipped annotation reads like
   `<!-- figure-intent: <what the diagram shows, in the document's own terms> -->`
3. **Keep node labels short** (under ~20 Korean chars). Long labels make
   wide diagrams; split into two nodes with an edge instead.
4. **One concept per diagram.** A diagram that mixes 3 unrelated ideas
   should be 3 diagrams.
5. **Mark reconstructed diagrams explicitly** — the book's own figures
   are transcribed as images, yours are reconstructions. Say so in one
   line without identifying the source.

## Verification (always run before delivery)

```
python3 scripts/mermaid_check.py <final.md> --render <outdir>
```

This statically checks diagram type, direction, quoting and reserved
words, then renders every block with the real Mermaid parser and prints
the exact parse error for anything broken. Fix and re-run until
`ISSUES=0` and every block produced an `.svg`/`.png`.

The renderer is `scripts/mermaid_render.js` — mermaid 11.17.2 +
puppeteer-core driving the locally installed Chrome. Env:
`MERMAID_ENV` (defaults to the renderer directory's own
`.mermaid-render`, with `~/.mermaid-render` and the Hermes tools
directory as fallbacks — it resolves the path at runtime, so no machine
path is baked in), `CHROME_PATH` (auto-detected).

## Delivering

- **Markdown (primary)**: keep the ```mermaid block inline. It renders in
  GitHub-flavored Markdown and in the desktop app.
- **DOCX**: `scripts/to_docx.py final.md final.docx --render-dir out`
  renders each diagram to PNG and embeds it; the Mermaid source is kept
  as a monospaced block when the renderer is unavailable.
- Attach the `.md` with `MEDIA:` in the chat reply.
