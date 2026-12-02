# figure-slot template — the substitute + its intent annotation

Copy this block wherever the source had a figure. Fill in the intent,
then the substitute itself.

**No source citation in the shipped document.** The annotation states
what the figure conveys — not where it came from.

## Method 1 — Mermaid redraw (preferred)

```markdown
<!-- figure-intent: 에이전트를 구성하는 네 가지 요소와 각 요소가 맡는 역할 -->

```mermaid
flowchart TD
    A[에이전트] --> B[판단력]
    A --> C[도구 사용]
    A --> D[자율성]
    A --> E[기억력]
```

> **에이전트 4대 요소**
```

## Method 2 — published free image

```markdown
<!-- figure-intent: 여러 AI 에이전트가 중앙 오케스트레이터를 통해 사용자와
     상호작용하는 멀티 에이전트 시스템의 구조 -->

![멀티 에이전트 시스템 구조 - 중앙 오케스트레이터를 통해 동작하는 여러 AI 에이전트](images/fig_3_2_multiagent.png)

> 출처: Wikimedia Commons (CC BY-SA 4.0)
```

The license line is about **the image**, not the book — keep it.
Also add a `SOURCES.md` next to the document listing every external
figure, its URL, author and license.

## Method 3 — generated figure

Author HTML in `figures/`, then render it:

```markdown
<!-- figure-intent: 에이전트를 구성하는 네 가지 요소와 각 요소가 맡는 역할 -->

![에이전트 4대 요소 - 판단력, 도구 사용, 자율성, 기억력](images/fig_2_5_elements.png)

> **에이전트 4대 요소**
```

```
node scripts/render_html.js figures/fig_2_5.html images/fig_2_5_elements.png --width 1400 --height 700
```

## When no substitute is possible

Do not embed the capture. Describe the figure in one line instead:

```markdown
<!-- figure-intent: 실습 환경의 물리 서버 랙 배치 -->

> 실습 환경의 물리 서버 랙 배치. (원본 사진 대신 구성 요소를 텍스트로 안내함)
```

## Annotation field checklist

- **what** — what the figure conveys, in the document's own terms
- **why** — the point it makes (helpful, optional)

Do NOT include: source book, author, page number, "원문", "출처" of
the book. Those turn the document into a derivative of the book.

The annotation goes immediately ABOVE the figure. It is an HTML comment:
invisible in the rendered document, visible in the Markdown source.
