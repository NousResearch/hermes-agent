import { useMemo } from 'react'

import { sessionDotClassName } from '@/app/chat/session-status-dot'
import { useI18n } from '@/i18n'
import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import {
  $sessionDotStateById,
  type CollapsedLiveSummary,
  summarizeLiveDotStates
} from '@/store/session-dot-state'

// Classic-shell counterpart of the Portal sidebar's collapsed roll-up
// (portal/portal-collapsed-rollup.tsx): a collapsed project row has no session
// rows mounted, so without this a running / waiting chat inside it is invisible
// from the outside. Only drawn while the row is collapsed — an open row shows
// each session's own status dot.

// Classic displays live states only, not the Portal unread count.
type ClassicLiveSummary = Pick<CollapsedLiveSummary, 'dominant' | 'needsInput' | 'running' | 'working'>

const EMPTY: ClassicLiveSummary = { dominant: null, needsInput: 0, running: 0, working: 0 }

// The selector must return a primitive so a row re-renders only when ITS OWN
// summary changes, not on every status edge anywhere in the sidebar.
function encode(summary: ClassicLiveSummary): string {
  return summary.dominant ? `${summary.dominant}|${summary.needsInput}|${summary.working}|${summary.running}` : ''
}

function decode(encoded: string): ClassicLiveSummary {
  if (!encoded) {
    return EMPTY
  }

  const [dominant, needsInput, working, running] = encoded.split('|')

  return {
    dominant: dominant as CollapsedLiveSummary['dominant'],
    needsInput: Number(needsInput),
    running: Number(running),
    working: Number(working)
  }
}

export function useCollapsedLiveSummary(open: boolean, ids: readonly string[]): ClassicLiveSummary {
  const rows = useMemo(() => ids.map(id => ({ id })), [ids])
  const encoded = useStoreSelector($sessionDotStateById, states =>
    open ? '' : encode(summarizeLiveDotStates(rows, states))
  )

  return useMemo(() => decode(encoded), [encoded])
}

export function ProjectLiveRollup({ ids, open }: { ids: readonly string[]; open: boolean }) {
  const { t } = useI18n()
  const r = t.sidebar.row
  const summary = useCollapsedLiveSummary(open, ids)

  if (!summary.dominant) {
    return null
  }

  const parts: { attention: boolean; text: string }[] = []

  if (summary.needsInput > 0) {
    parts.push({ attention: true, text: r.rollupNeedsYou(summary.needsInput) })
  }

  if (summary.working > 0) {
    parts.push({ attention: false, text: r.rollupWorking(summary.working) })
  }

  if (summary.running > 0) {
    parts.push({ attention: false, text: r.rollupRunning(summary.running) })
  }

  const spoken = parts.map(part => part.text).join(', ')
  const tone = summary.dominant === 'needs-input' ? 'text-ds-warning' : 'text-(--ui-accent)'

  return (
    <span
      aria-label={spoken}
      className={cn(
        'flex min-w-0 shrink items-center gap-1 overflow-hidden whitespace-nowrap text-[0.6875rem] tabular-nums',
        tone
      )}
      data-slot="collapsed-live-rollup"
      data-state={summary.dominant}
      title={spoken}
    >
      <span aria-hidden="true" className={cn('shrink-0', sessionDotClassName(summary.dominant))} />
      {parts.map((part, index) => (
        <span key={part.text}>
          {index > 0 ? <span className="text-(--ui-text-tertiary)"> · </span> : null}
          {part.text}
        </span>
      ))}
    </span>
  )
}
