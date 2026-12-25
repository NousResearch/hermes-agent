/**
 * Reasoning-summary models (OpenAI's gpt-5.x family, and anything relaying the
 * Responses API onto the OpenAI chat wire) emit one delta per *completed*
 * summary part, each opening with a bold markdown heading:
 *
 *   **Investigating likely culprit PRs**
 *   **Inspecting message schema**
 *
 * The Responses API delimits those parts with `summary_index`; the chat wire
 * carries no such field, so concatenated deltas glue into
 * `...PRs****Inspecting...` — a `****` run markdown reads as neither a bold
 * close nor a bold open, leaving one unbroken, unspaced, half-bold paragraph.
 * The AI SDK hit the same bug (vercel/ai#6742).
 *
 * The backend now inserts the break as the deltas arrive. This repairs the text
 * we display: reasoning persisted before that fix, and any provider still
 * gluing its parts. Idempotent — a break already present is left alone.
 */

// A heading butting straight onto the previous part, in the two shapes the
// wire produces:
//   1. heading-onto-heading — `**One****Two**`, a bare `****` run.
//   2. prose-onto-heading   — `interaction!**Two**`.
// Emphasis that legitimately follows whitespace is left alone, and a heading
// must close on its own line to count as a summary part.
const GLUED_HEADING_RUN = /(?<!\*)\*{4}(?!\*)/g
// A `[^*` + newline + `]*` body never crosses a bold delimiter, so a match is
// one complete pair; `(?=\s*$)` (with `m`) honors the line-final contract
// above — an inline bold followed by more sentence (`**A**（text）…`) is left
// alone. The previous lazy any-character body spanned pair boundaries and,
// because CJK sets no inter-word spaces, fired on practically every CJK
// inline bold, splitting prose mid-sentence (#107813).
const GLUED_AFTER_PROSE = /(?<=[^\s*])(\*\*(?=[^\s*])[^*\n]*\*\*)(?=\s*$)/gm

export function separateGluedReasoningBlocks(text: string): string {
  if (!text.includes('**')) {
    return text
  }

  const withHeadingBreaks = text.includes('****') ? text.replace(GLUED_HEADING_RUN, '**\n\n**') : text

  return withHeadingBreaks.replace(GLUED_AFTER_PROSE, '\n\n$1')
}

// Same tag set as agent/think_scrubber.py THINK_TAG_NAMES, plus desktop-only
// `scratchpad`/`analysis`. Markdown preprocessing drops these blocks from answers.
export const REASONING_TAGS = 'think|thinking|reasoning|thought|reasoning_scratchpad|scratchpad|analysis'

const INVISIBLE_CHARS = '\\u00ad\\u180e\\u200b-\\u200f\\u202a-\\u202e\\u2060-\\u2064\\ufeff'
// Unwrap exactly the tags markdown preprocessing would drop with their text (markdown-preprocess.ts
// REASONING_BLOCK_RE / OPEN_REASONING_BLOCK_RE): every closed block, and an opening tag that starts
// a line. A lone tag the model names mid-sentence ("search for `<think>` in the parser") survives
// preprocessing, so it stays. Leftover closers are dropped where they close the text or a line.
const CLOSED_BLOCK_RE = new RegExp(`<(${REASONING_TAGS})>([\\s\\S]*?)</\\1>`, 'gi')
const LINE_OPEN_TAG_RE = new RegExp(`^([ \\t${INVISIBLE_CHARS}]*)<(?:${REASONING_TAGS})>`, 'gim')
const STRAY_CLOSE_TAG_RE = new RegExp(
  `</(?:${REASONING_TAGS})>(?=[ \\t${INVISIBLE_CHARS}]*$)|^[ \\t]*</(?:${REASONING_TAGS})>`,
  'gim'
)
// Characters and markup that take up a line but paint nothing.
const INVISIBLE_RE = new RegExp(`[${INVISIBLE_CHARS}]|<!--[\\s\\S]*?-->`, 'g')

/** Reasoning as the Thought disclosure renders it. Some providers send the `<think>` wrapper inside
 * their reasoning channel; the reasoning is the text between the tags, and leaving them in let the
 * markdown preprocessing drop the whole block, so the row expanded to nothing. */
export function reasoningDisplayText(text: string): string {
  const unwrapped = text.includes('<')
    ? text.replace(CLOSED_BLOCK_RE, '$2').replace(LINE_OPEN_TAG_RE, '$1').replace(STRAY_CLOSE_TAG_RE, '')
    : text

  return separateGluedReasoningBlocks(unwrapped.trimStart())
}

const ASCII_VISIBLE_RE = /[A-Za-z0-9]/

/** Whether a reasoning part has text a reader can see once rendered. A part that is only wrapper
 * tags or zero-width characters must not draw an expandable Thought row. */
export function hasReadableReasoning(text: string): boolean {
  if (!text) {
    return false
  }

  // Fast path: when there are no angle brackets (no wrapper tags or HTML comments),
  // any ASCII letter/digit guarantees visible content without running 6 regex passes.
  if (!text.includes('<') && ASCII_VISIBLE_RE.test(text)) {
    return true
  }

  return reasoningDisplayText(text).replace(INVISIBLE_RE, '').trim().length > 0
}
