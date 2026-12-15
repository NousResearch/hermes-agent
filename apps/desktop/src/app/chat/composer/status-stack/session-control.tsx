import { memo, useCallback, useEffect, useState } from 'react'

import type { SubmitTextOptions } from '@/app/session/hooks/use-prompt-actions/utils'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { useStoresSelector } from '@/lib/use-session-slice'
import { isControlReadTimeout, refreshSessionControl, type SessionControlEntry } from '@/store/session-control'
import { onSessionRebound } from '@/store/session-gone-latch'
import { $sessionStates, $stalledSessionIds } from '@/store/session-states'

import { SessionControlGoalSection } from './session-control-goal'
import { SessionControlHeartbeatSection } from './session-control-heartbeat'
import { SessionControlLoopSection } from './session-control-loop'

function ControlRefreshWarning({ sessionId }: { sessionId: string }) {
  const { t } = useI18n()
  const [dismissed, setDismissed] = useState(false)
  const working = useStoresSelector([$sessionStates, $stalledSessionIds], () => {
    const state = $sessionStates.get()[sessionId]

    return (
      state?.turnLive &&
      state.busy &&
      !state.interrupted &&
      !state.needsInput &&
      !$stalledSessionIds.get().includes(state.storedSessionId ?? '')
    )
  })

  useEffect(
    () =>
      onSessionRebound(ids => {
        if (ids.includes(sessionId)) {
          void refreshSessionControl(sessionId)
        }
      }),
    [sessionId]
  )

  if (dismissed) {
    return null
  }

  const ctrl = t.statusStack.control
  const retry = () => void refreshSessionControl(sessionId, { retry: false })
  const dismiss = () => setDismissed(true)

  return (
    <div
      className="flex items-center gap-2 border-b border-ds-warning/20 bg-ds-warning/10 px-3 py-1.5 text-xs text-ds-warning"
      role="status"
    >
      <Codicon className="shrink-0" name="warning" size="0.85rem" />
      <span className="min-w-0 flex-1">{working ? ctrl.refreshTimeoutWorking : ctrl.refreshTimeout}</span>
      <Button onClick={retry} size="xs" type="button" variant="text">
        {t.common.retry}
      </Button>
      <Button aria-label={t.statusStack.dismiss} onClick={dismiss} size="icon-xs" type="button" variant="ghost">
        <Codicon name="close" size="0.75rem" />
      </Button>
    </div>
  )
}

export interface SessionControlSectionsProps {
  entry: SessionControlEntry
  onSubmit?: (value: string, options?: SubmitTextOptions) => Promise<boolean> | boolean
  /** A turn is running: a goal is never stale while it is being worked. */
  sessionBusy?: boolean
  sessionId: string
}

export const SessionControlSections = memo(function SessionControlSections({
  entry,
  onSubmit,
  sessionBusy = false,
  sessionId
}: SessionControlSectionsProps) {
  const { t } = useI18n()
  const ctrl = t.statusStack.control

  const [feedbackError, setFeedbackError] = useState<string | null>(null)
  const [feedbackSuccess, setFeedbackSuccess] = useState<string | null>(null)
  const [dismissedStoreError, setDismissedStoreError] = useState<string | null>(null)

  const handleFeedback = useCallback((error: string | null, success: string | null) => {
    setFeedbackError(error)
    setFeedbackSuccess(success)
  }, [])

  // Action failures arrive through onFeedback (which wins below); a store
  // error with no feedback is a read/hydration failure, not a failed action.
  const timedOut = isControlReadTimeout(entry.error)
  const storeError = entry.error && !timedOut ? ctrl.controlUnavailable(entry.error) : null
  const displayError = feedbackError ?? (entry.error === dismissedStoreError ? null : storeError)

  const handleDismissError = useCallback(() => {
    if (feedbackError) {
      setFeedbackError(null)
    } else {
      setDismissedStoreError(entry.error)
    }
  }, [entry.error, feedbackError])

  const snapshot = entry.snapshot

  if (!snapshot && !displayError && !timedOut) {
    return null
  }

  return (
    <>
      {timedOut && !feedbackError && <ControlRefreshWarning key={sessionId} sessionId={sessionId} />}
      {displayError && (
        <div
          className="flex items-center justify-between gap-2 border-b border-destructive/20 bg-destructive/10 px-3 py-1.5 text-xs text-destructive"
          role="alert"
        >
          <div className="flex items-center gap-1.5 truncate">
            <Codicon className="shrink-0" name="error" size="0.85rem" />
            <span className="truncate">{displayError}</span>
          </div>
          <Button
            aria-label={ctrl.dismissError}
            className="size-6 shrink-0 p-0 text-destructive hover:bg-destructive/20"
            onClick={handleDismissError}
            size="icon-xs"
            type="button"
            variant="ghost"
          >
            <Codicon name="close" size="0.75rem" />
          </Button>
        </div>
      )}
      {feedbackSuccess && (
        <div aria-live="polite" className="sr-only">
          {feedbackSuccess}
        </div>
      )}
      {snapshot?.goal && (
        <SessionControlGoalSection
          goal={snapshot.goal}
          onFeedback={handleFeedback}
          onSubmit={onSubmit}
          pendingAction={entry.pendingAction}
          // A snapshot that is still hydrating or failed to refresh may not be the goal the backend
          // holds now, so it never counts as idle: no one-click clear on what could be stale data.
          sessionBusy={sessionBusy || entry.loading || Boolean(entry.error)}
          sessionId={sessionId}
        />
      )}
      {snapshot?.loop && (
        <SessionControlLoopSection
          loop={snapshot.loop}
          onFeedback={handleFeedback}
          pendingAction={entry.pendingAction}
          sessionId={sessionId}
        />
      )}
      {snapshot?.heartbeat && (
        <SessionControlHeartbeatSection
          heartbeat={snapshot.heartbeat}
          onFeedback={handleFeedback}
          pendingAction={entry.pendingAction}
          sessionId={sessionId}
        />
      )}
    </>
  )
})
