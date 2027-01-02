import { useStore } from '@nanostores/react'
import { type MutableRefObject, useCallback, useEffect, useRef, useState } from 'react'

import { useI18n } from '@/i18n'
import { $backendTransitions, transitionProfileKey } from '@/store/backend-transition'
import { isFreshDraftScope } from '@/store/composer'
import { resetBrowseState } from '@/store/composer-input-history'
import {
  $parkedQueueSessions,
  $queuedPromptsBySession,
  compileQueuedDrainBatch,
  getQueuedPrompts,
  holdUnconfirmedQueuedPrompts,
  MAX_AUTO_DRAIN_ATTEMPTS,
  noteQueuedPromptDrainFailure,
  pinQueuedDrainBatch,
  type QueuedPromptEntry,
  removeQueuedPrompt,
  removeSentQueuedPrompt,
  shouldAutoDrain,
  withQueueDrainClaim
} from '@/store/composer-queue'
import { notify } from '@/store/notifications'
import { pausedKey, usePausedChats } from '@/store/paused-replies'
import { queuedChatOffline, useQueuedChatRoutes } from '@/store/queued-chat-route'
import {
  $sessionProfilesTruncated,
  $sessions,
  $sessionsLoadError,
  $sessionsLoading,
  getSessionOwnerHints,
  idsShareLineage,
  sessionMatchesStoredId
} from '@/store/session'
import { $workingSessionIds } from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

import type { SubmitTextOptions } from './use-prompt-actions/utils'

type SubmitQueuedPrompt = (text: string, options?: SubmitTextOptions) => Promise<boolean> | boolean

interface BackgroundQueueDrainOptions {
  enabled: boolean
  runtimeIdByStoredSessionIdRef: MutableRefObject<Map<string, string>>
  selectedStoredSessionId: string | null
  submitText: SubmitQueuedPrompt
}

const BACKGROUND_DRAIN_RETRY_MS = 750

// The profile a queued chat belongs to: its sidebar row's (a row without one is the default profile's), else its
// owner route's. Unknown means no profile's switch holds it.
function queuedChatProfile(sessionKey: string, sessions: SessionInfo[]): null | string {
  const row = sessions.find(session => sessionMatchesStoredId(session, sessionKey))

  return row ? (row.profile ?? 'default') : (getSessionOwnerHints(sessionKey)[0]?.profile ?? null)
}

/**
 * Drain queued prompts for sessions that are not currently rendered by ChatBar.
 *
 * The visible ChatBar owns the interactive queue panel for the selected session.
 * Without this background drain, a prompt queued in Session A can sit forever
 * after the user switches to Session B: the only auto-drain effect lives inside
 * the mounted ChatBar, so Session A's queue is not observed when A is offscreen.
 */
export function useBackgroundQueueDrain({
  enabled,
  runtimeIdByStoredSessionIdRef,
  selectedStoredSessionId,
  submitText
}: BackgroundQueueDrainOptions) {
  const { t } = useI18n()
  const backendTransitions = useStore($backendTransitions)
  const queuedPromptsBySession = useStore($queuedPromptsBySession)
  const parkedQueueSessions = useStore($parkedQueueSessions)
  const sessionsLoading = useStore($sessionsLoading)
  const workingSessionIds = useStore($workingSessionIds)
  const pausedChats = usePausedChats()
  const queuedChatRoutes = useQueuedChatRoutes(Object.keys(queuedPromptsBySession))
  const submitTextRef = useRef(submitText)
  const drainingSessionIdsRef = useRef(new Set<string>())
  const drainFailuresRef = useRef(new Map<string, number>())
  const retryTimerRef = useRef<null | number>(null)
  const [retryTick, setRetryTick] = useState(0)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    submitTextRef.current = submitText
  }, [submitText])

  // One timer for every queue: a tick looks at all of them.
  const scheduleRetry = useCallback(() => {
    if (typeof window === 'undefined' || retryTimerRef.current !== null) {
      return
    }

    retryTimerRef.current = window.setTimeout(() => {
      retryTimerRef.current = null
      setRetryTick(tick => tick + 1)
    }, BACKGROUND_DRAIN_RETRY_MS)
  }, [])

  useEffect(
    () => () => {
      if (retryTimerRef.current !== null) {
        window.clearTimeout(retryTimerRef.current)
        retryTimerRef.current = null
      }
    },
    []
  )

  const drainSessionQueue = useCallback(
    (sessionKey: string, entry: QueuedPromptEntry) => {
      if (drainingSessionIdsRef.current.has(sessionKey)) {
        return
      }

      drainingSessionIdsRef.current.add(sessionKey)

      let notTaken = false

      const onFail = () => {
        // Nothing wrong with the message or the chat: it goes when the running turn ends or the machine is back.
        // The effect holds it until then; the tick covers either having happened while this try was finishing.
        if (notTaken) {
          scheduleRetry()

          return
        }

        const failures = (drainFailuresRef.current.get(entry.id) ?? entry.drainFailures ?? 0) + 1
        drainFailuresRef.current.set(entry.id, failures)
        // Persist the budget with the queue: a restart must not replay four
        // more rejections (and the exhaustion notice) against a session that
        // is exactly as dead as it was when the process exited (#98015).
        noteQueuedPromptDrainFailure(sessionKey, entry.id)

        if (failures >= MAX_AUTO_DRAIN_ATTEMPTS) {
          // The session rejected every drain attempt. Discovery has settled
          // (the effect gates on it), so the loaded list plus owner hints are
          // authoritative — but only when they can actually PROVE absence.
          // "Maybe" must never mean delete:
          // - getSessionOwnerHint is undefined both for "no route" AND for
          //   "two or more routes" (a cloud gateway plus a local backend);
          //   the plural accessor keeps those apart, and ≥1 route is alive.
          // - $sessions is one PAGE of the sidebar list. A session that fell
          //   off the loaded window ($sessionProfilesTruncated) is unknown
          //   by row and hint, not gone.
          // Only a session no row, no hint AND a complete, untruncated list
          // answer to — by id or lineage — is gone from this backend (deleted
          // from another surface, or its stored resume refuses permanently).
          // Owner hints count: a hidden bot chat never occupies the recents
          // list, yet its queue is exactly the one worth preserving. A truly
          // gone session's queued prompt can never send; drop it and say so
          // quietly. An unprovable one keeps its entry for a manual send.
          const sessionKnown =
            $sessions.get().some(session => sessionMatchesStoredId(session, sessionKey)) ||
            getSessionOwnerHints(sessionKey).length > 0

          const listIncomplete =
            $sessionsLoadError.get() || Object.values($sessionProfilesTruncated.get()).some(Boolean)

          if (!sessionKnown && !listIncomplete) {
            removeQueuedPrompt(sessionKey, entry.id)
            notify({
              id: `composer-background-queue-stuck-${sessionKey}`,
              kind: 'info',
              title: t.composer.queueDroppedTitle,
              message: t.composer.queueDroppedBody
            })

            return
          }

          // The conversation still exists — the runtime just would not come
          // back (backend restarting, resume refusing). Keep the entry: it
          // is real data the user can still send from the queue panel, and a
          // manual send clears the retry budget. Downgrade the notice from
          // the old error banner: "not sent, still queued, try again" is
          // accurate, "message not sent" as an ERROR read as data loss.
          notify({
            id: `composer-background-queue-stuck-${sessionKey}`,
            kind: 'info',
            title: t.composer.queueStuckTitle,
            message: t.composer.queueStuckBody
          })

          return
        }

        scheduleRetry()
      }

      void withQueueDrainClaim(sessionKey, async queue => {
        const liveEntry = queue.find(candidate => candidate.id === entry.id)

        // Server-owned rows are already admitted to the gateway FIFO.
        // The wait for the claim may have outlasted the connection.
        if (!liveEntry || liveEntry.serverStatus || liveEntry.deliveryUnknown || queuedChatOffline(sessionKey)) {
          return true
        }

        // One pop: the head and every local entry waiting behind it go as one message.
        const sent = compileQueuedDrainBatch(queue, liveEntry.id)

        if (!sent) {
          notify({
            kind: 'warning',
            durationMs: 0,
            title: t.composer.terminalSelectionMissingTitle,
            message: t.composer.queuedTerminalSelectionExpiredBody
          })
          drainFailuresRef.current.set(liveEntry.id, MAX_AUTO_DRAIN_ATTEMPTS)

          return true
        }

        const runtimeSessionId = runtimeIdByStoredSessionIdRef.current.get(sessionKey) ?? null

        pinQueuedDrainBatch(sessionKey, sent)

        const accepted = await Promise.resolve(
          submitTextRef.current(sent.transportText, {
            attachments: sent.attachments,
            ...(sent.displayText ? { displayText: sent.displayText } : {}),
            ...(sent.displayKind ? { displayKind: sent.displayKind } : {}),
            ...(sent.goalResume ? { goalResume: sent.goalResume } : {}),
            ...(liveEntry.replyTo ? { replyTo: liveEntry.replyTo } : {}),
            automatic: true,
            fromQueue: true,
            onNotTaken: () => void (notTaken = true),
            onResendUnsafe: () => holdUnconfirmedQueuedPrompts(sessionKey, sent.entries),
            submission_id: sent.submissionId,
            sessionId: runtimeSessionId,
            storedSessionId: sessionKey
          })
        )

        if (accepted !== true) {
          const held = getQueuedPrompts(sessionKey).some(row => row.id === liveEntry.id && row.deliveryUnknown)

          // Held rows wait for the user; whatever is queued behind them still goes.
          if (held) {
            scheduleRetry()
          }

          return held
        }

        drainFailuresRef.current.delete(liveEntry.id)

        // Submit owns blob: previews after a successful drain handoff.
        removeSentQueuedPrompt(sessionKey, sent.entries)

        resetBrowseState(runtimeSessionId)

        return true
      })
        .then(accepted => {
          if (!accepted) {
            onFail()
          }
        })
        .catch(onFail)
        .finally(() => {
          drainingSessionIdsRef.current.delete(sessionKey)
        })
    },
    [runtimeIdByStoredSessionIdRef, scheduleRetry, t]
  )

  useEffect(() => {
    // Preserve the retry budget while session discovery runs at boot, on a
    // gateway/profile switch, or during a refresh over an empty list.
    // Once discovery settles, submitText can resume by stored id.
    if (!enabled || sessionsLoading) {
      return
    }

    // Queue keys prefer the lineage root (resolveComposerSessionKey) while
    // $workingSessionIds / selection may hold the compression tip. Strict
    // equality then mis-classifies a busy or selected chat as idle/offscreen.
    const sessions = $sessions.get()
    const working = [...workingSessionIds]

    for (const [sessionKey, entries] of Object.entries(queuedPromptsBySession)) {
      // A fresh draft key has no session yet: its follow-ups wait for the
      // creation handoff to re-key them onto the stored id. Draining here
      // would exhaust the budget and drop them as a gone session.
      if (isFreshDraftScope(sessionKey)) {
        continue
      }

      // Its profile's backend is switching (store/backend-transition.ts): the queue waits for the new backend.
      const profile = queuedChatProfile(sessionKey, sessions)

      if (profile !== null && backendTransitions[transitionProfileKey(profile)]) {
        continue
      }

      // Its machine is away or asleep: no send, dial or wake. The connection opening runs this effect again.
      if (queuedChatOffline(sessionKey)) {
        continue
      }

      const isSelected =
        Boolean(selectedStoredSessionId) && idsShareLineage(sessionKey, selectedStoredSessionId!, sessions)

      // A reply paused for its continuation holds the queue like a running turn (store/paused-replies.ts).
      const isBusy =
        Boolean(pausedKey(pausedChats, sessionKey, sessions)) ||
        working.some(workingId => idsShareLineage(sessionKey, workingId, sessions))

      if (
        isSelected ||
        drainingSessionIdsRef.current.has(sessionKey) ||
        !shouldAutoDrain({
          isBusy,
          parked: Boolean(parkedQueueSessions[sessionKey]),
          queueLength: entries.length
        })
      ) {
        continue
      }

      const entry = entries.find(candidate => !candidate.serverStatus && !candidate.deliveryUnknown)

      if (!entry || (drainFailuresRef.current.get(entry.id) ?? entry.drainFailures ?? 0) >= MAX_AUTO_DRAIN_ATTEMPTS) {
        continue
      }

      drainSessionQueue(sessionKey, entry)
    }
  }, [
    backendTransitions,
    drainSessionQueue,
    enabled,
    parkedQueueSessions,
    pausedChats,
    queuedChatRoutes,
    queuedPromptsBySession,
    retryTick,
    selectedStoredSessionId,
    sessionsLoading,
    workingSessionIds
  ])
}
