import { useStore } from '@nanostores/react'
import * as React from 'react'

import { FileDiffPanel } from '@/components/chat/diff-lines'
import { useI18n } from '@/i18n'
import { type DiffGap, expandDiffContext, gapSize } from '@/lib/diff-context'
import { $reviewContext, revealReviewContext, REVIEW_CONTEXT_STEP } from '@/store/review'

const GAP_BTN =
  'cursor-pointer rounded px-1 text-[0.62rem] text-(--ui-text-secondary) hover:bg-(--ui-control-hover-background) hover:text-foreground'

// Review's selected-file diff with omitted unchanged context expandable in place:
// each gap before, between and after hunks becomes a row that reveals ten more
// lines next to the hunk it borders. Revealed lines come from the blob the diff
// displays; a binary or oversize file gets no controls, a changed file says so.
export function ReviewFileDiff({ diff, path }: { diff: string; path: string }) {
  const { t } = useI18n()
  const c = t.statusStack.coding
  const context = useStore($reviewContext)
  const usable = context?.path === path ? context : null

  const expanded = React.useMemo(
    () => expandDiffContext(diff, usable?.revealed ?? new Map(), usable?.total ?? null),
    [diff, usable]
  )

  const canExpand = Boolean(usable && !usable.binary && !usable.tooLarge && !usable.stale && usable.hash)

  const reveal = (start: number, count: number) => void revealReviewContext(start, count).catch(() => undefined)

  const renderGap = (index: number) => {
    const gap: DiffGap | undefined = expanded.gaps[index]
    const size = gap ? gapSize(gap) : 0

    if (!gap || size === 0 || (gap.to === null && usable?.total == null && !usable?.tooLarge && !usable?.stale)) {
      return <span aria-hidden className="text-muted-foreground/40">⋯</span>
    }

    if (!canExpand) {
      const note = usable?.stale ? c.contextStale : usable?.tooLarge ? c.contextTooLarge : null

      return <span className="text-[0.62rem] text-muted-foreground/60">{note ?? '⋯'}</span>
    }

    const to = gap.to ?? gap.from
    const first = index === 0
    const last = index === expanded.gaps.length - 1

    return (
      <span className="flex items-center gap-2 text-[0.62rem] text-muted-foreground/70">
        {!first && (
          <button className={GAP_BTN} onClick={() => reveal(gap.from, REVIEW_CONTEXT_STEP)} type="button">
            {c.contextShowBelow}
          </button>
        )}
        <span>
          {size} {c.contextHidden}
        </span>
        {!last && (
          <button
            className={GAP_BTN}
            onClick={() => {
              const start = Math.max(gap.from, to - REVIEW_CONTEXT_STEP + 1)
              reveal(start, to - start + 1)
            }}
            type="button"
          >
            {c.contextShowAbove}
          </button>
        )}
      </span>
    )
  }

  return (
    <FileDiffPanel
      className="mx-0 mb-0 h-full max-h-none"
      diff={expanded.diff}
      path={path}
      renderGap={renderGap}
      virtualized
    />
  )
}
