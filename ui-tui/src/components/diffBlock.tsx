import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import { $diffOpen, $uiDiffsFoldable, toggleDiffOpen } from '../app/uiStore.js'
import { summarizeDiff } from '../domain/diffSummary.js'
import type { Theme } from '../theme.js'

import { DiffBlockView } from './diffBlockView.js'
import { Md } from './markdown.js'

export interface DiffBlockProps {
  cols: number
  compact?: boolean
  expanded: boolean
  /** Stable message identity — fold state is keyed by it so a remount keeps rows open. */
  msgKey: string
  t: Theme
  text: string
}

const NO_FILES: ReadonlySet<number> = new Set()

/**
 * A file edit's inline patch as a transcript row. `expanded` keeps the classic
 * rendering (the whole patch open); collapsed (`/verbose details diffs
 * collapsed`, `display.sections.diffs`) rests as one clickable `path +N −M`
 * line per file and opens that file's patch on click. `hidden` is decided by
 * the caller, which skips the patch but keeps the edit's tool row.
 *
 * Folding needs a working click (alternate screen + mouse on) and a payload we
 * can name per file; otherwise the classic open render is the only reachable
 * form, so fall back to it.
 */
export function DiffBlock({ cols, compact = false, expanded, msgKey, t, text }: DiffBlockProps) {
  const foldable = useStore($uiDiffsFoldable)
  const open = useStore($diffOpen).get(msgKey) ?? NO_FILES
  const summary = useMemo(() => (expanded ? null : summarizeDiff(text)), [expanded, text])

  if (!summary || !summary.parseable || !foldable) {
    return <Md cols={cols} compact={compact} t={t} text={text} />
  }

  return (
    <DiffBlockView
      cols={cols}
      compact={compact}
      files={summary.files}
      notices={summary.notices}
      onToggle={index => toggleDiffOpen(msgKey, index)}
      open={open}
      t={t}
    />
  )
}
