import { useStore } from '@nanostores/react'
import { type MutableRefObject, useEffect, useRef, useState } from 'react'

import { useMachineState } from '@/store/machine-status'
import { dismissNotification } from '@/store/notifications'
import {
  $resumeExhaustedSessionId,
  $resumeReattachSessionId,
  setResumeExhaustedSessionId,
  setResumeReattachSessionId
} from '@/store/session'
import type { SessionProfileRoute } from '@/store/session-request-router'
import { resumeRetryOwner } from '@/store/session-resume-visit'
import { relayedWindowOwnerRoute, secondaryWindowOwnerRoute } from '@/store/windows'

import {
  $manualResumeRetry,
  MAX_RESUME_RETRIES,
  type ResumeAttemptOptions,
  resumeFailedToastId,
  resumeRetryDelayMs
} from './use-session-actions/resume-latches'
import { $historySignIn } from './use-session-actions/transcript-reauth'

interface ResumeReattachOptions {
  activeSessionId: string | null
  activeSessionIdRef: MutableRefObject<string | null>
  creatingSessionRef: MutableRefObject<boolean>
  currentView: string
  resumeSession: (
    sessionId: string,
    focus: boolean,
    ownerRoute?: SessionProfileRoute,
    options?: ResumeAttemptOptions
  ) => Promise<unknown>
  routeOwner?: SessionProfileRoute | null
  routedSessionId: string | null
  selectedStoredSessionIdRef: MutableRefObject<string | null>
}

/** State of the machine that OWNS a routed chat (the same owner order the
 *  re-attach timers dispatch with), never the window's own socket: a chat on a
 *  secondary machine stalls or recovers with that machine, and a dead
 *  secondary is the reconnect path's job, not a stalled resume. */
function useOwnerMachineState(routeOwner: null | SessionProfileRoute | undefined): string {
  const owner = secondaryWindowOwnerRoute() ?? routeOwner ?? relayedWindowOwnerRoute()
  const ownerConnectionId = owner?.connectionId && owner.connectionId !== 'local' ? owner.connectionId : null

  return useMachineState(ownerConnectionId)
}

/**
 * Re-attach a routed chat whose resume RPC failed while the REST fallback
 * still painted its history ($resumeReattachSessionId). The window reads fine
 * but is bound to no runtime, and nothing else resumes it: the route, the
 * selection and the gateway are all unchanged. A turn still running there then
 * never streams its reply in, and the view keeps "Result unavailable" for good.
 * Retries back off and stop after MAX_RESUME_RETRIES; the history stays on
 * screen either way, and a reconnect or reselect resumes it as before. They
 * are quiet: no app-wide toast wipe, no repeat "Resume failed" (resume-latches).
 */
export function useResumeReattach({
  activeSessionId,
  activeSessionIdRef,
  creatingSessionRef,
  currentView,
  resumeSession,
  routeOwner,
  routedSessionId,
  selectedStoredSessionIdRef
}: ResumeReattachOptions): void {
  const reattachSessionId = useStore($resumeReattachSessionId)
  const ownerState = useOwnerMachineState(routeOwner)
  const manualRetry = useStore($manualResumeRetry)
  const handledManualRetryRef = useRef(manualRetry.sequence)
  const attemptsRef = useRef<{ count: number; sessionId: null | string }>({ count: 0, sessionId: null })
  const routeOwnerRef = useRef<SessionProfileRoute | null>(routeOwner ?? null)
  routeOwnerRef.current = routeOwner ?? null

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- edge-detects a manual Retry, not a mirror
  useEffect(() => {
    const attempts = attemptsRef.current

    // A retry re-attached: the incident's "Resume failed" toast is stale now
    // (retries no longer clear the app's toasts on entry).
    if (activeSessionId && routedSessionId && attempts.count > 0 && attempts.sessionId === routedSessionId) {
      dismissNotification(resumeFailedToastId(routedSessionId))
    }

    // A bound runtime, another chat, or a manual Retry starts a fresh cycle.
    const clicked = manualRetry.sequence !== handledManualRetryRef.current && manualRetry.sessionId === routedSessionId
    handledManualRetryRef.current = manualRetry.sequence

    if (activeSessionId || attempts.sessionId !== routedSessionId || clicked) {
      attempts.sessionId = routedSessionId
      attempts.count = 0
    }

    if (currentView !== 'chat' || ownerState !== 'open' || !routedSessionId || reattachSessionId !== routedSessionId) {
      return
    }

    // Every quiet re-attach failed (each one a full request timeout): say so,
    // with Retry, instead of leaving the chat "reconnecting" with no end. The
    // detached latch hands over to the exhausted one; a manual Retry clears it.
    if (attempts.count >= MAX_RESUME_RETRIES) {
      setResumeReattachSessionId(current => (current === routedSessionId ? null : current))
      setResumeExhaustedSessionId(routedSessionId)

      return
    }

    const sessionId = routedSessionId

    const timer = setTimeout(() => {
      // The resume may have landed, or the user moved on, while we waited.
      if (
        creatingSessionRef.current ||
        selectedStoredSessionIdRef.current !== sessionId ||
        activeSessionIdRef.current !== null
      ) {
        return
      }

      attempts.count += 1
      const owner = resumeRetryOwner(sessionId, routeOwnerRef.current)
      void resumeSession(sessionId, true, owner, { reattach: true })
    }, resumeRetryDelayMs(attempts.count))

    return () => clearTimeout(timer)
  }, [
    activeSessionId,
    activeSessionIdRef,
    creatingSessionRef,
    currentView,
    manualRetry,
    ownerState,
    reattachSessionId,
    resumeSession,
    routedSessionId,
    selectedStoredSessionIdRef
  ])
}

// A resume that neither binds nor fails is the one state no latch above
// covers: the socket is healthy (other chats work), the history is painted,
// and `session.resume` simply has not answered. Without this the chat waited
// out the 30 s request timeout (then the quiet re-attach loop above, one
// timeout per attempt) with no progress, and a Retry joined the same request.
export const RESUME_STALL_BASE_MS = 15_000
const RESUME_STALL_MAX_MS = 60_000
export const MAX_RESUME_STALL_ATTEMPTS = 3

export function resumeStallDelayMs(attempt: number): number {
  return Math.min(RESUME_STALL_MAX_MS, RESUME_STALL_BASE_MS * 2 ** attempt)
}

/**
 * Re-attach ONLY this chat when its resume stalls on an open socket. Each
 * attempt starts a fresh resume flight (never joins the hung one) and is the
 * newest resume, so a slow earlier answer landing late is dropped by
 * resumeSession's own current-attempt check instead of racing the new one.
 * It never reconnects the window and never sends anything: the draft stays in
 * the composer. After MAX_RESUME_STALL_ATTEMPTS the chat reports that it could
 * not reconnect (inline Retry) instead of staying "paused" with no end.
 */
export function useResumeStallReattach({
  activeSessionId,
  activeSessionIdRef,
  creatingSessionRef,
  currentView,
  resumeSession,
  routeOwner,
  resumeExhaustedSessionId: exhaustedSessionId,
  resumeFailedSessionId: failedSessionId,
  routedSessionId,
  selectedStoredSessionIdRef
}: ResumeReattachOptions & { resumeExhaustedSessionId: null | string; resumeFailedSessionId: null | string }): void {
  const reattachSessionId = useStore($resumeReattachSessionId)
  const signInSessionId = useStore($historySignIn)?.storedSessionId ?? null
  const manualRetry = useStore($manualResumeRetry)
  const handledManualRetryRef = useRef(manualRetry.sequence)
  const [tick, setTick] = useState(0)
  const attemptsRef = useRef<{ count: number; sessionId: null | string }>({ count: 0, sessionId: null })
  const routeOwnerRef = useRef<SessionProfileRoute | null>(routeOwner ?? null)
  routeOwnerRef.current = routeOwner ?? null
  const ownerState = useOwnerMachineState(routeOwner)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- edge-detects a manual Retry, not a mirror
  useEffect(() => {
    const attempts = attemptsRef.current

    const clicked = manualRetry.sequence !== handledManualRetryRef.current && manualRetry.sessionId === routedSessionId
    handledManualRetryRef.current = manualRetry.sequence

    if (activeSessionId || attempts.sessionId !== routedSessionId || clicked) {
      attempts.sessionId = routedSessionId
      attempts.count = 0
    }

    // A late answer that bound this chat after it was reported as unable to
    // reconnect: the chat works again, so the report (and the send hold it
    // implies) goes with it. Only the current resume can bind the view.
    if (activeSessionId && routedSessionId && $resumeExhaustedSessionId.get() === routedSessionId) {
      setResumeExhaustedSessionId(null)
    }

    // Another self-heal (failed / detached / exhausted) already owns this chat, or only a sign-in can
    // help it: a resume now would withdraw that offer, even with its sign-in window open.
    const latched = [failedSessionId, reattachSessionId, exhaustedSessionId, signInSessionId].includes(routedSessionId)

    if (currentView !== 'chat' || ownerState !== 'open' || !routedSessionId || activeSessionId || latched) {
      return
    }

    const sessionId = routedSessionId

    const timer = setTimeout(() => {
      if (
        creatingSessionRef.current ||
        selectedStoredSessionIdRef.current !== sessionId ||
        activeSessionIdRef.current
      ) {
        return
      }

      if (attempts.count >= MAX_RESUME_STALL_ATTEMPTS) {
        // A manual Retry clears the exhausted latch; if that one stalls too it
        // gets the full 15/30/60 s cycle again, not one 60 s wait.
        attempts.count = 0
        setResumeExhaustedSessionId(sessionId)

        return
      }

      attempts.count += 1
      const owner = resumeRetryOwner(sessionId, routeOwnerRef.current)
      void resumeSession(sessionId, true, owner, { fresh: true, reattach: true })
      setTick(value => value + 1)
    }, resumeStallDelayMs(attempts.count))

    return () => clearTimeout(timer)
  }, [
    activeSessionId,
    activeSessionIdRef,
    creatingSessionRef,
    currentView,
    exhaustedSessionId,
    failedSessionId,
    manualRetry,
    ownerState,
    reattachSessionId,
    resumeSession,
    routedSessionId,
    selectedStoredSessionIdRef,
    signInSessionId,
    tick
  ])
}
