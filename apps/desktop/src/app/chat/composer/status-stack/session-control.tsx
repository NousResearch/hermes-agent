import { memo, useCallback, useState } from 'react'

import type { SubmitTextOptions } from '@/app/session/hooks/use-prompt-actions/utils'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { type Translations, useI18n } from '@/i18n'
import { gatewayFailureText } from '@/store/notifications'
import { type SessionControlEntry, visibleControlError } from '@/store/session-control'

import { SessionControlGoalSection } from './session-control-goal'
import { SessionControlHeartbeatSection } from './session-control-heartbeat'
import { SessionControlLoopSection } from './session-control-loop'

export interface SessionControlSectionsProps {
  /** Shown session id; preserves local card state across preview-to-bound
   *  for the same session while resetting it when switching sessions. */
  displaySessionId: string | null
  /** The chat's owner key (`sessionOwnerKey`): goal dialogs open under it, above this transient card. */
  ownerKey?: null | string
  entry: SessionControlEntry
  onSubmit?: (value: string, options?: SubmitTextOptions) => Promise<boolean> | boolean
  /** A turn is running: a goal is never stale while it is being worked. */
  sessionBusy?: boolean
  /** Null for a read-only goal preview while switching chats. */
  sessionId: string | null
}

function readFailureText(entry: SessionControlEntry, busy: boolean, ctrl: Translations['statusStack']['control']) {
  const error = visibleControlError(entry, busy)

  return error && (gatewayFailureText(error) ?? ctrl.controlUnavailable(error))
}

export const SessionControlSections = memo(function SessionControlSections({
  displaySessionId,
  ownerKey,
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
  const storeError = readFailureText(entry, sessionBusy, ctrl)
  const displayError = feedbackError ?? (entry.error === dismissedStoreError ? null : storeError)

  const handleDismissError = useCallback(() => {
    if (feedbackError) {
      setFeedbackError(null)
    } else {
      setDismissedStoreError(entry.error)
    }
  }, [entry.error, feedbackError])

  const snapshot = entry.snapshot

  if (!snapshot && !displayError) {
    return null
  }

  return (
    <>
      {sessionId && displayError && (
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
          disabled={!sessionId || Boolean(entry.pendingAction)}
          goal={snapshot.goal}
          key={displaySessionId}
          onFeedback={handleFeedback}
          onSubmit={onSubmit}
          ownerKey={ownerKey ?? displaySessionId ?? ''}
          // A snapshot that is still hydrating or failed to refresh may not be the goal the backend
          // holds now, so it never counts as idle: no one-click clear on what could be stale data.
          sessionBusy={!sessionId || sessionBusy || entry.loading || Boolean(entry.error)}
          sessionId={sessionId}
        />
      )}
      {sessionId && snapshot?.loop && (
        <SessionControlLoopSection
          loop={snapshot.loop}
          onFeedback={handleFeedback}
          pendingAction={entry.pendingAction}
          sessionId={sessionId}
        />
      )}
      {sessionId && snapshot?.heartbeat && (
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
