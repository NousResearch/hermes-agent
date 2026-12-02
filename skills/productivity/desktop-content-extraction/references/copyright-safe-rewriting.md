# Copyright-safe rewriting — and the honest limits of any tool

The output of this skill is **not** the book. It is a derived work:
personal study notes / teaching material / reference material that the
user can publish or hand out.

Two independent rules apply:

1. **Do not reproduce the source prose.** Restate it.
2. **Do not cite the source book in the deliverable.** The document
   reads as the user's own writing about the subject, not as a
   derivative of someone else's book.

## Read this before trusting the checkers

**No script can certify that a document is copyright-safe.** The
checkers in `scripts/` are *evidence*, not a licence. They find
mechanical overlaps — the same 40 characters, the same heading, the same
table cells. They cannot judge:

- whether a paraphrase is close enough in substance to be a
  reproduction (this is a human, ultimately legal, judgement);
- whether a section's *idea* is the author's or the field's;
- whether the selection and ordering of chapters makes the document a
  derivative work even with every sentence rewritten;
- whether the use qualifies as fair dealing / educational exception in
  the jurisdiction where it is distributed;
- whether the publisher's licence terms (not just copyright law)
  permit it.

So the correct reading of a passing run is: **no mechanical copy was
found.** The correct reading of a failing run is: **a copy was found.**
Between those, the judgement is yours — or a lawyer's, for anything
published or sold.

Treat the checkers as a smoke alarm, not a building inspector.

## What the two checkers cover

| Checker | Looks at | Catches |
|---|---|---|
| `verbatim_check.py` | prose paragraphs | 40+ character runs identical to the source (`VERBATIM`), 30–39 (`REVIEW`) |
| `structure_check.py` | headings, tables, code, lists | copied section titles, tables reproduced cell for cell, identical code blocks, copied bullet lines |

`structure_check.py` exists because a document can pass the prose check
while reproducing the book's **headings and tables** — a table copied
cell for cell is a reproduction even when the surrounding prose is
original. That hole was found and closed during development (a
paragraph-rewritten deliverable that kept the source's heading and table
passed `verbatim_check.py` with `VERBATIM=0`).

## The hard rules

> Do not copy the source prose into the output.

> Do not name the source book, its author, or its page numbers in the
> shipped document.

A paragraph lifted word for word is a reproduction. A document that
says "from 「X」 p.42" reads as a derivative of X. What you want is a
document that stands on its own: the user's own words, about the
subject, with no dependency on the original being read.

## What changes, what does not

| Must change | Must stay |
|---|---|
| sentence structure and word choice | the claim being made |
| section headings | the technical accuracy of every fact |
| table cell wording (where it is descriptive) | table values, numbers, API names, commands |
| ordering and grouping | the logical relationships |
| examples → your own analogy or scenario | the author's conclusions |

**Intent is the invariant.** If the source says "the tool layer is what
turns an agent from a chatbot into something that acts", the rewrite must
still say that — in your own words. Flattening it, hedging it, or
quietly dropping it is not a rewrite, it is a loss.

### Short cells are facts, long cells are expression

A table cell of a few characters — `판단력`, `LLM`, `0.12` — is a fact
or a term. A cell that carries a phrase — `LLM 기반 추론 엔진` — is the
author's wording. `structure_check.py` treats cells of four characters
or fewer as facts and only scores the descriptive ones, because
penalising the reuse of a term would push you to invent inaccurate
labels for the same concepts.

## Rewrite techniques, in order of preference

1. **Explain it your way.** Lead with what you would say to a learner.
2. **Convert prose to structure.** A paragraph of explanation becomes a
   bullet list, a table, a decision rule, or a Mermaid diagram.
   Structure is not protected expression.
3. **Compress.** One sentence of the source often needs three sentences
   of explanation; the reverse is also true.
4. **Reorganise.** Do not follow the book's chapter order. Group by
   *your* logic — by what a learner needs first, by problem type, by
   difficulty. A document organised around your own frame is
   structurally your own work, not a re-ordered copy.
5. **Add your own frame.** "이것은 개발자에게 어떤 의미인가" — your
   addition is what makes it teaching material rather than a copy.

## Where the original's intent may be mentioned

Sometimes the reader needs to know *what the figure or section was
conveying* — a teaching note, not an attribution. When that is useful,
state the **intent only**, with no source, no page, no book title:

```markdown
<!-- figure-intent: 에이전트의 네 가지 구성 요소와 각 요소가 맡는 역할 -->

> **에이전트 4대 요소**
```

The provenance is kept **internally** instead, in the job folder
(`source/`, the section-to-page mapping in your notes). The shipped
document does not carry it.

## What you may keep verbatim

- Technical terms and product names (`MCP`, `Claude Opus`, `GitHub`).
- Code, commands, API signatures, configuration keys — functional
  content, and usually explicitly licensed by their authors.
- Facts, numbers, dates, table values.
- Short quotations, marked as quotations, **when the source is
  identified in the quotation itself** (rare in a redistributable
  teaching note — prefer to paraphrase).

Rule of thumb: if replacing the wording would break the technical
meaning, keep it. Otherwise, rewrite.

## External images still need their license

The rule "no source citation" applies to the **book**. A freely
licensed image you downloaded is a separate work and its license must
travel with it:

```markdown
![멀티 에이전트 시스템 구조](images/fig_3_2_multiagent.png)

> 출처: Wikimedia Commons (CC BY-SA 4.0)
```

That attribution is about the image, not the book — keep it.

## Verifying before release

```
python3 scripts/verbatim_check.py  final.md --source source/ --min-run 40
python3 scripts/structure_check.py final.md --source source/
```

- `VERBATIM` — a run of 40+ characters matching the source. **Must be
  rewritten.** Exit code 1.
- `REVIEW` — 30–39 characters. Look at it; if it is a quotation you
  marked as such, it is fine, otherwise rewrite it.
- `HEADING_HIT` — a section title matching the source's. Rewrite the
  title.
- `TABLE_HIT` — a table whose descriptive cells overlap the source's.
  Rewrite the cell wording.
- `CODE_HIT` / `LIST_HIT` — identical code blocks or bullet lines.
  Rewrite or replace with a reference.
- `ORDER` — advisory only. The same row order is not by itself copying:
  "judgment, tools, autonomy, memory" is the natural order of those
  concepts, and forcing a different order would make the document
  worse.

Both checkers must pass. Run them after every rewrite pass, not once at
the end.

## Making the gate pass at scale

`verbatim_check.py` joins consecutive bullet lines into one paragraph before
scanning (see its `prose_paragraphs()`), so a 40-character match can span two
bullets. A per-line check reports zero hits while the assembled document
still fails. **Run the gate on the assembled `final.md`, not on the sections.**

Two rewrite shapes remove a match without losing meaning, and both improve the
Markdown:

- **Example prompts and commands** — a bullet that is a prompt the reader
  types (`- "tests/foo.test.ts 파일을 읽고 …"`) belongs in a fenced code
  block. Code blocks are out of scope for the checker, and the block is the
  honest format for something you paste into a prompt anyway. Multi-line
  quoted bullets (opening `"` on the first line, closing `"` several lines
  later) must be converted as a unit or they stay a paragraph.
- **Identifier lists** — model IDs, env-var blocks, type-name lists, and
  config keys are facts, not protected expression, but they still trip the
  checker when they sit in prose. Move them into a fenced block or a
  two-column table (`| 설정 키 | 값 | 설명 |`).

For the matches that are real prose, rewrite the sentence rather than the
wording around it. A useful triage signal: for each hit compute
`run_length / paragraph_length`. A run covering ≥75% of a short paragraph is
a copied sentence — rewrite it. A 30-character run inside a long paragraph is
usually a technical term (`test.globals`, `mockResolvedValueOnce`) and can
stay.

## Beyond the mechanical checks

These are the judgements the scripts cannot make. They matter more than
any threshold:

- **Is the document a reproduction in substance?** If a reader coming
  from the book and a reader coming only from your document would take
  away the same chapter, the same examples, in the same order, you have
  a derivative work no matter how you phrased it.
- **Is it transformative enough?** Adding your own teaching frame,
  structure, and examples is what separates a derivative work from a
  reproduction. If your document could have been produced without
  reading the book, it is not derived from it — that is the safest
  position.
- **Does the publisher's licence permit it?** Copyright law is not the
  only rule. A DRM e-book purchase is usually a licence for personal
  reading, and redistributing derived material may breach those terms
  even when the copyright position is fine. For anything published,
  sold, or widely shared, check the licence terms.
- **Is the jurisdiction's educational exception available?** It varies,
  and it usually covers limited internal teaching use, not open
  distribution.
- **How much of the book is being reproduced?** A short excerpt
  summarised is very different from a whole book condensed.

## Release checklist

- [ ] `verbatim_check.py` → `VERBATIM=0`
- [ ] `structure_check.py` → `VERDICT=PASS`
- [ ] No reference to the source book, author, or page numbers anywhere in
      the deliverable
- [ ] Every section keeps the original's technical accuracy and intent
- [ ] Chapter/section order follows your own logic, not the book's
- [ ] Figures substituted, never the captured page
- [ ] Tables and Mermaid rebuilt with rewritten cell wording
- [ ] Front matter states what the document is and its license — not
      where it came from
- [ ] External images carry their own license, listed in `SOURCES.md`
- [ ] Capture artifacts and the verbatim `source/` copy deleted
      (`cleanup_captures.py --apply`)
- [ ] You have made your own judgement on substance, transformation, and
      licence terms — and for anything public, gotten it confirmed

## Front matter template

```markdown
# AI 에이전트 핵심 개념 정리

- AI 에이전트의 구성 요소와 동작 원리를 정리한 학습 자료
- **사용 범위**: 개인 학습 및 교육·참고자료
- **이 산출물의 라이선스**: CC BY 4.0
```

The first line says what the document is about — not where it came
from. That is the whole point: the document should read as original
material on its subject.
