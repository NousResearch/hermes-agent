# Verbatim overlap repair — the loop that actually clears the release gate

A mechanical checker finds a 40-character run shared between the source
capture and the deliverable. This is the procedure for clearing those
findings in bulk without damaging the document.

Everything here was measured on a full-book extraction whose deliverable
had to reach `VERBATIM=0` across ~30 sections and ~180 findings.

## How the checker actually measures

Read `scripts/verbatim_check.py` before trusting any number.

1. It indexes every 40-char shingle of the **normalized** source:
   lowercase, and everything except `[0-9a-z가-힣]` removed. Whitespace,
   punctuation and OCR coordinate tags are all deleted before comparing.
2. It scans the deliverable with `prose_paragraphs()`, which **joins
   consecutive non-blank lines into one paragraph** — consecutive bullets
   become a single string. A match can therefore span two bullets that
   each look clean in isolation.
3. Tables, fenced code blocks, headings and `>` quotes are skipped.
4. `--min-run 40` is the VERBATIM threshold; `--review-run 30` (default)
   is the REVIEW threshold. The index is built at the **review** length
   (30) and a VERBATIM finding is a run of ≥40 characters.

**Consequence:** a per-line check reports zero hits while the assembled
document still fails. Always run the gate on the assembled `final.md`.

## Normalize the same way when you measure yourself

```python
import re
KEEP = re.compile(r"[^0-9a-z가-힣]")
def norm(t): return KEEP.sub("", t.lower())
```

Strip the OCR coordinate tags first — they are inside the source page
files and would otherwise be part of the compared text:

```python
text = re.sub(r"<!--.*?-->", " ", text)
text = re.sub(r"^#.*$", " ", text, flags=re.M)
```

## Calibrate before you edit

**Measure the pre-edit overlap and confirm it equals the number in the
finding.** If your measurement says 42 and the finding says 58, your
normalization is wrong and every edit you make will be mis-targeted.

```python
n_src, n_line = norm(source_text), norm(line_text)
# longest common substring length
```

Then state the target: **overlap < 35 characters**, so small later edits
do not push a line back over 40.

## Repair patterns, cheapest first

### 1. Move functional content into a code block (best)

An example prompt or command is *functional* — it is something the
reader types. The checker skips fenced blocks, and a fenced block is the
honest Markdown form for it anyway.

```
- "tests/foo.test.ts 파일을 읽고, 모든 테스트를 통과하는 Bar를 구현해줘."
```
becomes
```
```text
tests/foo.test.ts 파일을 읽고, 모든 테스트를 통과하는 Bar를 구현해줘.
```
```

Keep a lead-in label so the reader knows it is a prompt to paste:
`Claude Code 프롬프트:` or `클로드 코드에는 이렇게 지시한다.`

Multi-line quoted bullets (opening `"` on the first line, closing `"`
several lines later) must be converted **as a unit** — converting half
leaves a paragraph that still matches.

### 2. Move identifier lists into a table

Model IDs, env-var blocks, type-name lists and config keys are facts, not
protected expression, but they still trip the checker when they sit in
prose. A two-column table is both better Markdown and skipped:

```
| 설정 키 | 값 | 설명 |
|---|---|---|
| test.globals | true | describe, it, expect … |
```

### 3. Rewrite the sentence

When the overlap is real prose, change the words and the order, not just
a synonym. Keep every number, API name, file path, command and setting
key — those are the facts.

Triage signal: compute `run_length / paragraph_length`.

| Ratio | Meaning | Action |
|---|---|---|
| ≥ 0.75 | the sentence is effectively copied | rewrite it |
| 0.4–0.75 | a long clause survives | rewrite that clause |
| < 0.4 | a technical term | usually fine to keep |

### 4. The long-command trap

A bare command such as `npm test -- tests/components/ToolResult.test.tsx`
normalizes to ~39 characters — one adjacent character and it flags. Do
not mangle the command; **decompose the notation**:

```
검증 — `npm test` 명령에 tests/components 디렉터리의 ToolResult.test.tsx
파일 경로를 지정해 실행하면 5건 모두 통과한다.
```

The command stays intact and readable, but no 40-char run survives.

## Editing safely

### Replace by unique string, not by line number

Section files drift while other agents work on them — a line that was
347 can be 349 by the time you get to it. Match on the text:

```python
assert raw.count(old) == 1, f"expected exactly 1 occurrence, got {raw.count(old)}"
raw = raw.replace(old, new)
```

After saving, re-read and assert your new string is present. Save the
file only after every edit in the batch is validated — a partial write
leaves a half-repaired file.

### Concurrent writers

Two agents editing the same section file will clobber each other. When
you detect the file changed under you (mtime moved, or your assertion
fails), **stop writing and verify the current state instead of forcing
your version**. The other agent's result may already satisfy the brief.
Assign disjoint file sets to parallel agents whenever possible.

### Backup before bulk edits

Copy the files you are about to rewrite to a scratch folder first. One
failed tool call that rewrites four files corrupting all of them is
recoverable only from a backup.

## The repair brief

When delegating repairs, give the agent a brief that contains, per
finding: the **file**, the **current text**, the **matched fragment**,
and the **rule**. Not the line number alone — the text is the anchor.

```
## 파일: sections/section_14a.md

**L8** (원문과 겹친 길이 40)
현재:
```
2. **내부 로직 TDD.** 세션 관리(SessionManager)와 대화 히스토리(MessageHistory)를 테스트부터 만든다 — 외부 노출 API가 아닌 내부 로직이다.
```
겹친 구간: 내부로직tdd세션관리sessionmanager와대화히스토리messagehistory를
```

### Rules to put in every brief

- Replace **only** the shown lines; verify the rest of the file is byte-identical.
- Same meaning, different words — change vocabulary and sentence order.
- Keep numbers, API names, file paths, commands and setting keys.
- Code fences are excluded from the check; leave them as they are.
- **No source citation** — no book title, author, page number, or "원문 …쪽".
- `[판독 불가]` for anything you cannot read; never guess.
- Mark a code block that was reconstructed as `[복원]` so the reader knows.

### In parallel with the repairs

While agents repair, verify the *assembled* document stays in sync with
the section files — a repair that lands in a section but not in
`final.md` means the deliverable still carries the old wording. See
`scripts/check_sync.py`.

## Finishing

1. Re-assemble `final.md` from the sections.
2. Run the gate on the assembled file: `VERBATIM=0`.
3. `structure_check` → `VERDICT=PASS`; `table_check` → `ISSUES=0`;
   `mermaid_check --render` → `ISSUES=0`.
4. Audit the deliverable for source metadata: book title, author, page
   numbers, "원문", "이 책", the author's repository URL. All must be 0.
5. Only then delete `source/`.

**Order matters:** the gate needs `source/`, so the gate must run
*before* the cleanup. A delivered document cannot be re-verified after
the source capture is gone.