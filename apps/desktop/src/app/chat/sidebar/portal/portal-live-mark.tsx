import { useMemo } from 'react'

import { sessionDotLabel } from '@/app/chat/session-status-dot'
import { PortalStatusGlyph } from '@/components/ui/portal-status-glyph'
import { useI18n } from '@/i18n'
import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import {
  $sessionDotStateById,
  type CollapsedLiveSummary,
  hasLiveTurn,
  type SessionDotState,
  summarizeLiveDotStates
} from '@/store/session-dot-state'

const EMPTY_SUMMARY: CollapsedLiveSummary = {
  dominant: null,
  needsInput: 0,
  running: 0,
  working: 0
}

function encodeSummary(summary: CollapsedLiveSummary): string {
  return summary.dominant ? `${summary.dominant}|${summary.needsInput}|${summary.working}|${summary.running}` : ''
}

function decodeSummary(encoded: string): CollapsedLiveSummary {
  if (!encoded) {
    return EMPTY_SUMMARY
  }

  const [dominant, needsInput, working, running] = encoded.split('|')

  return {
    dominant: dominant as CollapsedLiveSummary['dominant'],
    needsInput: Number(needsInput),
    running: Number(running),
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

/** A Portal chat tab's leading mark: the same glyph a sidebar row draws while
 *  the conversation is live — running (incl. stalled, background, delegated)
 *  or waiting on the user — or finished unread. Idle and draft tabs render
 *  nothing, so the strip stays quiet (Figma 00 · Global). A canonical Bot
 *  Chat's face is its lead instead (see `BotChatTabLead`). */
export function PortalChatTabMark({ storedSessionId }: { storedSessionId: null | string }) {
  const { t } = useI18n()
  const state = useStoreSelector($sessionDotStateById, states =>
    storedSessionId ? (states[storedSessionId] ?? 'idle') : 'idle'
  )

  if (!hasLiveTurn(state) && state !== 'unread') {
    return null
  }

  // Tabs carry no separate spoken status (unlike a sidebar row), so the mark
  // announces itself: the glyph stays decorative inside this labelled image.
  return (
    <span aria-label={sessionDotLabel(state, t.sidebar.row)} role="img">
      <PortalRowMark slot="session-status" state={state} />
    </span>
  )
}
