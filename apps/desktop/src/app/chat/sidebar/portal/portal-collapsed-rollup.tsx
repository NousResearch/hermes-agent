import { type PortalGlyphState, PortalStatusGlyph } from '@/components/ui/portal-status-glyph'
import { type Translations, useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import type { CollapsedLiveSummary } from '@/store/session-dot-state'

import { PortalTypeLabel, type TypeLabelSegment } from './portal-type-label'

type RowCopy = Translations['sidebar']['row']

/** The roll-up's glyph: the loudest live turn, else the unread dot; null when there is nothing to say. */
export const collapsedRollupGlyph = (summary: CollapsedLiveSummary): null | PortalGlyphState =>
  summary.dominant ?? (summary.unread > 0 ? 'unread' : null)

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

  if (summary.unread > 0) {
    parts.push({ text: r.rollupUnread(summary.unread), tone: 'primary' })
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

  if (summary.unread > 0) {
    parts.push(r.rollupUnread(summary.unread))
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
  const glyph = collapsedRollupGlyph(summary)

  if (!glyph) {
    return null
  }

  const segments = buildCollapsedRollupSegments(summary, t.sidebar.row)

  return (
    <span
      aria-hidden="true"
      className={cn('portal-collapsed-rollup', className)}
      data-slot="collapsed-live-rollup"
      data-state={glyph}
    >
      <PortalStatusGlyph state={glyph} />
      <PortalTypeLabel align={align} segments={segments} slotKey={slotKey} />
    </span>
  )
}
