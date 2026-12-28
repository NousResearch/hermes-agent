import { TERMUX_TUI_MODE } from '../config/env.js'
import { INLINE_IMAGE_MAX_ROWS } from '../config/limits.js'
import { summarizeDiff } from '../domain/diffSummary.js'
import type { DetailsMode, Msg } from '../types.js'

import { composerPromptWidth, transcriptBodyWidth } from './inputMetrics.js'

const hashText = (text: string) => {
  let h = 5381

  for (let i = 0; i < text.length; i++) {
    h = ((h << 5) + h) ^ text.charCodeAt(i)
  }

  return (h >>> 0).toString(36)
}

export const messageHeightKey = (msg: Msg) => {
  const todoSig = msg.todos?.map(t => `${t.status}:${t.content}`).join('\u0001') ?? ''

  const panelSig =
    msg.panelData?.sections
      .map(s => `${s.title ?? ''}:${s.text?.length ?? 0}:${s.items?.length ?? 0}:${s.rows?.length ?? 0}`)
      .join('\u0001') ?? ''

  const introSig = msg.kind === 'intro' ? (msg.info?.version ?? '') : ''

  return [
    msg.role,
    msg.kind ?? '',
    hashText([msg.text, msg.thinking ?? '', msg.tools?.join('\n') ?? '', todoSig, panelSig, introSig].join('\0'))
  ].join(':')
}

// Hard cap on rows the estimator will count. Each row above this is
// invisible to the estimator (gets clipped to MAX_ESTIMATE_LINES), but
// post-mount Yoga measurement converges to the real height on first
// render. Without this, a long assistant turn (10k+ chars) costs O(text)
// per offset rebuild × every uncached item — cold-mounting a 1000-row
// transcript becomes a multi-million-char wrap walk that blocks the UI.
//
// 800 covers any realistic assistant message (the prior history-clip
// ceiling was 16 lines, then full text — this is the sane middle).
const MAX_ESTIMATE_LINES = 800

// One bucket per layout that changes row heights (width, prompt, compact, inline
// images, details, click capability for folded diffs).
export function heightCacheBucket(
  ui: {
    compact?: boolean
    inlineImages?: boolean
    mouseTracking?: string
    sid?: null | string
    theme: { brand: { prompt: string } }
  },
  cols: number,
  detailsLayoutKey: string
): string {
  const flags = `${ui.compact ? '1' : '0'}:${ui.inlineImages ? '1' : '0'}:${ui.mouseTracking === 'off' ? '0' : '1'}`

  return `${ui.sid ?? 'draft'}:${cols}:${composerPromptWidth(ui.theme.brand.prompt)}:${flags}:${detailsLayoutKey}`
}

export const wrappedLines = (text: string, width: number, maxLines: number = MAX_ESTIMATE_LINES) => {
  const w = Math.max(1, width)
  // Worst case: every cell is its own row at width=1, plus a small
  // slack for the trailing partial line. Walking past this byte budget
  // cannot increase n any further once n is already past maxLines, so
  // bail. Saves O(text) walks on multi-megabyte single-line messages.
  const budget = Math.min(text.length, maxLines * w + maxLines)
  let n = 0
  let start = 0

  for (let i = 0; i <= budget; i++) {
    if (i === text.length || i === budget || text.charCodeAt(i) === 10) {
      const rows = Math.max(1, Math.ceil((i - start) / w))
      n += rows >= maxLines - n ? maxLines - n : rows
      start = i + 1

      if (n >= maxLines) {
        return maxLines
      }
    }
  }

  return n
}

// Until an image row mounts and Yoga measures it, assume full-height images,
// unless `display.inline_images` is off and none will draw. A row's
// attachments sit under its text after a one-row gap.
const imageRows = (msg: Msg, inlineImages: boolean) =>
  inlineImages && msg.images?.length ? 1 + msg.images.length * INLINE_IMAGE_MAX_ROWS : 0

// Rows whose height doesn't depend on wrapped text; null for the rest.
const fixedKindHeight = (msg: Msg, leadGap: boolean, inlineImages: boolean): null | number => {
  if (msg.kind === 'intro') {
    return msg.info?.version ? 9 : 5
  }

  if (msg.kind === 'panel') {
    return Math.max(3, (msg.panelData?.sections.length ?? 1) * 2 + 1)
  }

  if (msg.kind === 'trail' && msg.todos?.length) {
    return msg.todoCollapsedByDefault ? 2 : Math.max(2, msg.todos.length + 2)
  }

  // A tool's image: no text line and no gap above it, only its group boundary.
  if (msg.kind === 'image') {
    return inlineImages ? (msg.images?.length ?? 0) * INLINE_IMAGE_MAX_ROWS + (leadGap ? 1 : 0) : 0
  }

  return null
}

export const estimatedMsgHeight = (
  msg: Msg,
  cols: number,
  {
    compact,
    details,
    diffsFoldable = true,
    diffsMode = 'expanded',
    inlineImages = true,
    leadGap = false,
    thinkingVisible = details,
    thinkingExpanded = thinkingVisible,
    toolsVisible = details,
    userPrompt = '',
    withSeparator = false
  }: {
    compact: boolean
    details: boolean
    diffsFoldable?: boolean
    diffsMode?: DetailsMode
    inlineImages?: boolean
    leadGap?: boolean
    thinkingExpanded?: boolean
    thinkingVisible?: boolean
    toolsVisible?: boolean
    userPrompt?: string
    withSeparator?: boolean
  }
) => {
  const fixed = fixedKindHeight(msg, leadGap, inlineImages)

  if (fixed !== null) {
    return fixed
  }

  // A folded patch paints one row per file (plus the tool panel/separator when the
  // edit's row shows); a hidden one paints only that tool row. A payload that cannot
  // be folded, or a host where clicks do not dispatch, falls through to the full
  // open render below so the estimate matches what `DiffBlock` actually paints.
  if (msg.kind === 'diff' && diffsMode !== 'expanded') {
    const trailRows = details && toolsVisible ? (msg.tools?.length ?? 0) : 0
    const hasTrail = trailRows > 0

    if (diffsMode === 'hidden') {
      return hasTrail ? trailRows + 3 : 0
    }

    const summary = summarizeDiff(msg.text)

    if (diffsFoldable && summary.parseable) {
      // margins (2) + [panel header + rows + wrapper margin + Response separator]
      return summary.files.length + 2 + (hasTrail ? trailRows + 4 : 0)
    }
  }

  const bodyWidth = transcriptBodyWidth(cols, msg.role, userPrompt, TERMUX_TUI_MODE)
  const text = msg.text
  let h = wrappedLines(text || ' ', bodyWidth)

  if (!compact && msg.role === 'assistant') {
    // Paragraph gaps add up to 6 extra rows of breathing room. Slice
    // first so the regex never walks more than the first ~16k chars of
    // a giant assistant message — post-mount Yoga measurement converges
    // to the real height regardless of how the estimate undercounts.
    const scan = text.length > 16_000 ? text.slice(0, 16_000) : text
    h += Math.min(6, (scan.match(/\n\s*\n/g) ?? []).length)
  }

  if (details) {
    const hasVisibleTools = toolsVisible && Boolean(msg.tools?.length)
    const hasVisibleThinking = thinkingVisible && /\S/.test(msg.thinking ?? '')
    const hasVisibleDetails = hasVisibleTools || hasVisibleThinking

    if (hasVisibleDetails) {
      h +=
        (hasVisibleTools ? (msg.tools?.length ?? 0) : 0) +
        (hasVisibleThinking ? (thinkingExpanded ? wrappedLines(msg.thinking ?? '', bodyWidth) : 1) : 0)

      if (msg.role === 'assistant' && /\S/.test(msg.text)) {
        h += 2
      }
    }
  }

  h += imageRows(msg, inlineImages)

  if (msg.role === 'user' || msg.kind === 'diff') {
    // Top + bottom blank line.
    h += 2
  } else if (msg.kind === 'slash') {
    h++
  }

  // Group-boundary blank line owned by BlockSlot: model prose, reasoning/tool
  // trails, and notes/errors each start a new visual group when the block
  // above them is a different kind. The caller resolves the boundary against
  // the previous row (see domain/blockLayout.ts::hasLeadGap) and passes the
  // result here so the estimate matches the rendered marginTop before Yoga
  // remeasures. user / diff / slash never set this — they own their margins.
  if (leadGap) {
    h++
  }

  // Inter-turn separator above non-first user messages (1 rule row + 1
  // top-margin row). The render-side gate is in appLayout.tsx; we trust
  // the caller to pass `withSeparator` only when it matches that gate.
  if (withSeparator) {
    h += 2
  }

  return Math.max(1, h)
}
