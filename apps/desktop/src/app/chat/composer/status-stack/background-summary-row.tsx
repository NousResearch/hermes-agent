import type { ReactNode } from 'react'

import { useElapsedSeconds } from '@/components/chat/activity-timer'
import { ActivityTimerText } from '@/components/chat/activity-timer-text'
import { GlyphSpinner } from '@/components/ui/glyph-spinner'
import { useI18n } from '@/i18n'

/** One quiet line in the stack's shared columns: a long summary outlived the turn that waited for it. */
function BackgroundSummaryRow({ startedAt }: { startedAt: number }) {
  const { t } = useI18n()
  const label = t.statusStack.backgroundSummary
  const elapsed = useElapsedSeconds(true, undefined, startedAt)

  return (
    <div
      aria-label={label}
      className="status-row text-xs text-muted-foreground/92"
      data-slot="status-background-summary"
      role="status"
    >
      <span aria-hidden="true" className="status-row-icon inline-flex items-center justify-center">
        <GlyphSpinner className="text-[0.8rem] leading-none text-muted-foreground/80" spinner="braille" />
      </span>
      <span className="status-row-content min-w-0">
        <span className="flex min-w-0 items-center gap-1.5">
          <span className="min-w-0 truncate">{label}</span>
          <ActivityTimerText aria-hidden seconds={elapsed} />
        </span>
      </span>
    </div>
  )
}

export function pushBackgroundSummary(sections: { key: string; node: ReactNode }[], startedAt: number | undefined) {
  if (startedAt !== undefined) {
    sections.push({ key: 'background-summary', node: <BackgroundSummaryRow startedAt={startedAt} /> })
  }
}
