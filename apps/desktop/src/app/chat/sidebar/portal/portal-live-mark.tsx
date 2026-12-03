import { sessionDotLabel, SessionStatusDotView } from '@/app/chat/session-status-dot'
import { GlyphSpinner } from '@/components/ui/glyph-spinner'
import { useI18n } from '@/i18n'
import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import {
  $sessionDotStateById,
  dominantLiveDotState,
  type LiveSessionDotState,
  type SessionDotState,
  showsRunningArc
} from '@/store/session-dot-state'

export function useCollapsedLiveState(
  open: boolean,
  sessions: readonly { id: string }[]
): { state: LiveSessionDotState | null; workingAttr: 'true' | undefined } {
  const state = useStoreSelector($sessionDotStateById, states => (open ? null : dominantLiveDotState(sessions, states)))

  return { state, workingAttr: state ? 'true' : undefined }
}

export function PortalCollapsedRunningArc({ state }: { state: LiveSessionDotState | null }) {
  if (!state || !showsRunningArc(state)) {
    return null
  }

  return <span aria-hidden="true" className="arc-border arc-row" />
}

interface PortalRowMarkProps {
  state: SessionDotState
  slot: 'collapsed-live-status' | 'session-status'
  /** The settled dot's resolved color (override → project); the live states paint their own. */
  color?: null | string
  className?: string
}

/** The portal sidebar's leading mark for a resolved state, shared by chat rows and folded headers so
 *  the two can't drift apart: the quiet settled dot, the braille spinner while a turn runs, and
 *  `SessionStatusDot`'s dot (its labels included) for every other state. */
export function PortalRowMark({ state, slot, color, className }: PortalRowMarkProps) {
  const { t } = useI18n()
  const markClassName = cn('portal-row-mark', className)

  if (state === 'idle') {
    return (
      <span aria-hidden className={markClassName} data-slot={slot} data-state="idle">
        <span>
          <span style={color ? { backgroundColor: color } : undefined} />
        </span>
      </span>
    )
  }

  if (state === 'working') {
    return (
      <span className={markClassName} data-slot={slot} data-state="working">
        <GlyphSpinner
          ariaLabel={sessionDotLabel('working', t.sidebar.row)}
          className="portal-row-spinner"
          spinner="braille"
        />
      </span>
    )
  }

  return (
    <span className={markClassName} data-slot={slot} data-state={state}>
      <SessionStatusDotView state={state} />
    </span>
  )
}

export function PortalCollapsedLiveMark({ state }: { state: LiveSessionDotState | null }) {
  return state ? (
    <PortalRowMark className="portal-collapsed-live-mark" slot="collapsed-live-status" state={state} />
  ) : null
}
