import { GlyphSpinner } from '@/components/ui/glyph-spinner'
import { type Translations, useI18n } from '@/i18n'
import { useStoreSelector } from '@/lib/use-session-slice'
import {
  $sessionDotStateById,
  dominantLiveDotState,
  type LiveSessionDotState,
  showsRunningArc
} from '@/store/session-dot-state'

type RowCopy = Translations['sidebar']['row']

const DOT_COPY: Record<
  Exclude<LiveSessionDotState, 'working'>,
  { label: (r: RowCopy) => string; title: (r: RowCopy) => string }
> = {
  background: { label: r => r.backgroundRunning, title: r => r.backgroundRunning },
  'needs-input': { label: r => r.needsInput, title: r => r.waitingForAnswer },
  stalled: { label: r => r.sessionRunning, title: r => r.sessionRunning }
}

export function useCollapsedLiveState(
  open: boolean,
  sessions: readonly { id: string }[]
): { state: LiveSessionDotState | null; workingAttr: 'true' | undefined } {
  const state = useStoreSelector($sessionDotStateById, states =>
    open ? null : dominantLiveDotState(sessions, states)
  )

  return { state, workingAttr: state ? 'true' : undefined }
}

export function PortalCollapsedRunningArc({ state }: { state: LiveSessionDotState | null }) {
  if (!state || !showsRunningArc(state)) {
    return null
  }

  return <span aria-hidden="true" className="arc-border arc-row" />
}

export function PortalCollapsedLiveMark({ state }: { state: LiveSessionDotState | null }) {
  const { t } = useI18n()

  if (!state) {
    return null
  }

  const r = t.sidebar.row

  if (state === 'working') {
    return (
      <span
        className="portal-row-mark portal-collapsed-live-mark"
        data-slot="collapsed-live-status"
        data-state="working"
      >
        <GlyphSpinner ariaLabel={r.sessionRunning} className="portal-row-spinner" spinner="braille" />
      </span>
    )
  }

  const copy = DOT_COPY[state]

  return (
    <span className="portal-row-mark portal-collapsed-live-mark" data-slot="collapsed-live-status" data-state={state}>
      <span>
        <span aria-label={copy.label(r)} role="status" title={copy.title(r)} />
      </span>
    </span>
  )
}
