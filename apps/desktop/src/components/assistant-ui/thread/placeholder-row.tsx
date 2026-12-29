/**
 * Height-preserving stand-in for a turn outside the viewport window: it keeps the
 * list's scrollHeight (and therefore the scroll-anchor math in list.tsx and
 * planThreadScrollRestore) intact while the turn itself is not mounted.
 */

import { memo } from 'react'

export interface TranscriptPlaceholderRowProps {
  /** Row key from the row-keys ledger (the same key TurnRow uses). */
  rowKey: string
  /** Reserved height in CSS pixels; comes from TranscriptRowHeights.heightOrFallback. */
  heightPx: number
}

export const TranscriptPlaceholderRow = memo(function TranscriptPlaceholderRow({
  rowKey,
  heightPx
}: TranscriptPlaceholderRowProps) {
  return (
    <div
      aria-hidden="true"
      className="w-full shrink-0 [contain:strict]"
      data-transcript-placeholder={rowKey}
      style={{ height: `${heightPx}px` }}
    />
  )
})
