import { useMemo } from 'react'

import { PortalStatusGlyph } from '@/components/ui/portal-status-glyph'
import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import {
  $sessionDotStateById,
  type CollapsedLiveSummary,
  type SessionDotState,
  summarizeLiveDotStates
} from '@/store/session-dot-state'

const EMPTY_SUMMARY: CollapsedLiveSummary = {
  dominant: null,
  needsInput: 0,
  running: 0,
  unread: 0,
  working: 0
}

function encodeSummary(summary: CollapsedLiveSummary): string {
  return summary.dominant || summary.unread
    ? `${summary.dominant ?? ''}|${summary.needsInput}|${summary.working}|${summary.running}|${summary.unread}`
    : ''
}

function decodeSummary(encoded: string): CollapsedLiveSummary {
  if (!encoded) {
    return EMPTY_SUMMARY
  }

  const [dominant, needsInput, working, running, unread] = encoded.split('|')

  return {
    dominant: (dominant || null) as CollapsedLiveSummary['dominant'],
    needsInput: Number(needsInput),
    running: Number(running),
    unread: Number(unread),
    working: Number(working)
  }
}

export function useCollapsedLiveSummary(
  open: boolean,
  sessions: readonly { id: string }[]
): { summary: CollapsedLiveSummary; workingAttr: 'true' | undefined } {
  const encoded = useStoreSelector($sessionDotStateById, states =>
    open ? '' : encodeSummary(summarizeLiveDotStates(sessions, states))
  )

  const summary = useMemo(() => decodeSummary(encoded), [encoded])

  return { summary, workingAttr: summary.dominant ? 'true' : undefined }
}


interface PortalRowMarkProps {
  state: SessionDotState
  slot: 'collapsed-live-status' | 'session-status'
  /** The settled dot's resolved color (override → project); the live states paint their own. */
  color?: null | string
  className?: string
}

/** The portal sidebar's leading mark for a resolved state. All glyphs are decorative
 *  (`aria-hidden="true"`); the semantic state lives in the row's accessible name. */
export function PortalRowMark({ state, slot, color, className }: PortalRowMarkProps) {
  const markClassName = cn('portal-row-mark', className)

  // A settled row draws no dot unless the user picked a session color; the empty mark keeps
  // the title inset (HADESK-443).
  if (state === 'idle') {
    return (
      <span aria-hidden="true" className={markClassName} data-slot={slot} data-state="idle">
        {color ? (
          <span>
            <span style={{ backgroundColor: color }} />
          </span>
        ) : null}
      </span>
    )
  }

  if (state === 'draft') {
    return (
      <span aria-hidden="true" className={markClassName} data-slot={slot} data-state="draft">
        <span>
          <span />
        </span>
      </span>
    )
  }

  return (
    <span aria-hidden="true" className={markClassName} data-slot={slot} data-state={state}>
      <PortalStatusGlyph state={state} />
    </span>
  )
}
