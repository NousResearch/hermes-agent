import { PortalStatusGlyph } from '@/components/ui/portal-status-glyph'
import { type Translations, useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import type { CollapsedLiveSummary, SessionDotState } from '@/store/session-dot-state'

import { PortalTypeLabel, type TypeLabelSegment } from './portal-type-label'

type RowCopy = Translations['sidebar']['row']

export function buildCollapsedRollupSegments(summary: CollapsedLiveSummary, r: RowCopy): TypeLabelSegment[] {
  const parts: TypeLabelSegment[] = []

  if (summary.needsInput > 0) {
    parts.push({ text: r.rollupNeedsYou(summary.needsInput), tone: 'attention' })
  }

  if (summary.working > 0) {
    parts.push({ text: r.rollupWorking(summary.working), tone: 'brand' })
  }

  if (summary.running > 0) {
    parts.push({ text: r.rollupRunning(summary.running), tone: 'brand' })
  }

  const joined: TypeLabelSegment[] = []

  parts.forEach((part, index) => {
    if (index > 0) {
      joined.push({ text: ' · ', tone: 'muted' })
    }

    joined.push(part)
  })

  return joined
}

export function formatCollapsedRollupSpoken(summary: CollapsedLiveSummary, r: RowCopy): string {
  const parts: string[] = []

  if (summary.needsInput > 0) {
    parts.push(r.rollupNeedsYou(summary.needsInput))
  }

  if (summary.working > 0) {
    parts.push(r.rollupWorking(summary.working))
  }

  if (summary.running > 0) {
    parts.push(r.rollupRunning(summary.running))
  }

  return parts.join(', ')
}

export interface PortalCollapsedRollupProps {
  align?: 'end' | 'start'
  className?: string
  slotKey: string
  summary: CollapsedLiveSummary
}

export function PortalCollapsedRollup({ align = 'end', className, slotKey, summary }: PortalCollapsedRollupProps) {
  const { t } = useI18n()

  return summary.dominant ? (
    <RollupLine
      align={align}
      className={className}
      segments={buildCollapsedRollupSegments(summary, t.sidebar.row)}
      slotKey={slotKey}
      state={summary.dominant}
    />
  ) : null
}

/** A state's mark and its words, on one line. */
export function RollupLine({
  align,
  className,
  segments,
  slotKey,
  state
}: Pick<PortalCollapsedRollupProps, 'align' | 'className' | 'slotKey'> & {
  segments: TypeLabelSegment[]
  state: SessionDotState
}) {
  return (
    <span
      aria-hidden="true"
      className={cn('portal-collapsed-rollup', className)}
      data-slot="collapsed-live-rollup"
      data-state={state}
    >
      <PortalStatusGlyph state={state} />
      <PortalTypeLabel align={align} segments={segments} slotKey={slotKey} />
    </span>
  )
}
