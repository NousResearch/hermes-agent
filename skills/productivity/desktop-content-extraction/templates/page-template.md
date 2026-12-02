# Per-page capture template — TWO files per page

The captured text and the deliverable are separate artifacts. Never let
the verbatim capture become the deliverable.

```
<job_dir>/
  source/page_0042.md     # 1. VERBATIM capture - internal reading copy
  sections/section_001.md # 2. REWRITTEN section - what ships
```

## 1. `source/page_NNNN.md` — verbatim capture (internal only)

Copy the source text as read, for reading and for the verbatim
checker. **Never shipped.** It may name the book and the page — it stays
internal.

````markdown
# 원문 42쪽

<!-- type: text -->
판단력은 에이전트의 두뇌입니다. LLM(대규모 언어 모델)이 이 역할을 담당합니다. 단순한 키워드 매칭이나 규칙 기반 로직이 아니라, 자연어를 이해하고 상황에 맞는 행동을 결정하는 진짜 이해 능력입니다.

<!-- type: table -->
**표 2-5 에이전트 4대 요소**

| 요소 | 설명 | 핵심 |
|---|---|---|
| 판단력 | LLM 기반 추론 엔진 | 의사결정 |

<!-- type: figure -->
▼ 그림 2-3 멀티 에이전트 시스템 구조
````

## 2. `sections/section_NNN.md` — rewritten section (ships)

Restate it. Same claim, your words, your structure.

**No source citation.** The shipped section names no book, no author, no
page number. The intent of the original figure may be noted in one line.

````markdown
# 판단력 — 에이전트가 스스로 결정하는 힘

에이전트를 챗봇과 구분하는 핵심은 판단력이다. 대규모 언어 모델이 이 역할을 맡으며, 미리 정해둔 키워드 규칙을 쓰는 방식과 달리 문장의 뜻을 파악한 뒤 상황에 알맞은 행동을 고른다.

<!-- figure-intent: 여러 AI 에이전트가 중앙 오케스트레이터를 통해 사용자와
     상호작용하는 멀티 에이전트 시스템의 구조 -->

```mermaid
flowchart TD
    ...
```

> **멀티 에이전트 시스템 구조**
````

## Rewrite rules for the section file

- **Change the words.** No sentence may reproduce the source wording.
  The verbatim checker is the gate: `VERBATIM=0`.
- **Keep the substance.** The claim, the technical accuracy, the
  numbers, the API names, the commands, the author's conclusions.
  Paraphrasing must not flatten or hedge the point.
- **Change the structure freely.** Prose → bullets, a table, a
  decision rule, a Mermaid diagram. Structure is not protected.
- **No source attribution.** No book title, no author, no page number,
  no "원문 …쪽", no "출처: 「책 제목」". If you want to acknowledge the
  material, describe its intent in one line instead.
- **One section per idea.** Split a page into as many sections as it
  carries.

## Type markers

`<!-- type: text|table|figure|diagram|code|callout -->` marks the block
type. Use them in the `source/` copy. In the `sections/` copy the
Markdown itself should make the type obvious — the markers are only
needed where the type is ambiguous.

`scripts/assemble_final.py` merges the `sections/` copy; it does not
interpret the markers. The markers are for you — they keep the source
file honest about what the page actually contained.
