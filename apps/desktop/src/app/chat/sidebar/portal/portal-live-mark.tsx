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

/** The live work a header speaks for: its folded chats, plus the one no list shows (`unlisted`, an
 *  agent's Bot Chat), which counts while the list is open too. */
export function useCollapsedLiveSummary(
  open: boolean,
  sessions: readonly { id: string }[],
  unlisted?: { id: null | string; state: SessionDotState }
): { summary: CollapsedLiveSummary; workingAttr: 'true' | undefined } {
  const encoded = useStoreSelector($sessionDotStateById, states => {
    const folded = open ? [] : sessions

    if (!unlisted?.id) {
      return encodeSummary(summarizeLiveDotStates(folded, states))
    }

    const own = { id: unlisted.id, state: unlisted.state }
    const counted = folded.some(session => session.id === own.id) ? folded : [...folded, own]

    return encodeSummary(summarizeLiveDotStates(counted, states, own))
  })

  const summary = useMemo(() => decodeSummary(encoded), [encoded])

  return { summary, workingAttr: summary.dominant ? 'true' : undefined }
}


interface PortalRowMarkProps {
  state: SessionDotState
  slot: 'collapsed-live-status' | 'session-status'
  /** The chat's resolved color (override → project): a bar beside the state's own mark, in every state. */
  color?: null | string
  className?: string
}

/** The portal sidebar's leading mark for a resolved state. All glyphs are decorative
 *  (`aria-hidden="true"`); the semantic state lives in the row's accessible name. */
export function PortalRowMark({ state, slot, color, className }: PortalRowMarkProps) {
  const markClassName = cn('portal-row-mark', className)

  // The color is a category, not a state, so it is never a dot (#171058).
  const bar = color ? (
    <span className="portal-row-color" data-slot="session-color" style={{ backgroundColor: color }} />
  ) : null

  // A settled row draws no dot; the empty mark keeps the title inset (HADESK-443).
  if (state === 'idle') {
    return (
      <span aria-hidden="true" className={markClassName} data-slot={slot} data-state="idle">
        {bar}
      </span>
    )
  }

  if (state === 'draft') {
    return (
      <span aria-hidden="true" className={markClassName} data-slot={slot} data-state="draft">
        {bar}
        <span>
          <span />
        </span>
      </span>
    )
  }

  return (
    <span aria-hidden="true" className={markClassName} data-slot={slot} data-state={state}>
      {bar}
      <PortalStatusGlyph state={state} />
    </span>
  )
}

function usePortalTabDotState(storedSessionId: null | string): SessionDotState {
  return useStoreSelector($sessionDotStateById, states =>
    storedSessionId ? (states[storedSessionId] ?? 'idle') : 'idle'
  )
}

/** A Portal chat tab's leading mark: the same glyph a sidebar row draws while
 *  the conversation is live — running (incl. stalled, background, delegated)
 *  or waiting on the user — or finished unread. Idle and draft tabs render
 *  nothing, so the strip stays quiet (Figma 00 · Global). A canonical Bot
 *  Chat's face is its lead instead (see `BotChatTabLead`). */
export function PortalChatTabMark({ storedSessionId }: { storedSessionId: null | string }) {
  const state = usePortalTabDotState(storedSessionId)

  return hasLiveTurn(state) || state === 'unread' ? <PortalRowMark slot="session-status" state={state} /> : null
}

/** The spoken twin of `PortalChatTabMark`: what the tab draws as a decorative
 *  glyph, it announces via `aria-describedby` (the strip supplies the node and
 *  its id — see `PaneChrome.tabDescription`). Empty while the tab is quiet. */
export function PortalChatTabStatus({ storedSessionId }: { storedSessionId: null | string }) {
  const { t } = useI18n()
  const state = usePortalTabDotState(storedSessionId)

  return hasLiveTurn(state) || state === 'unread' ? sessionDotLabel(state, t.sidebar.row) : null
}
