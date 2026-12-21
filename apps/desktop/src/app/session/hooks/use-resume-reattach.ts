import { useStore } from '@nanostores/react'
import { type MutableRefObject, useEffect, useRef, useState } from 'react'

import { dismissNotification } from '@/store/notifications'
import { $resumeReattachSessionId, setResumeExhaustedSessionId } from '@/store/session'
import type { SessionProfileRoute } from '@/store/session-request-router'
import { relayedWindowOwnerRoute, secondaryWindowOwnerRoute } from '@/store/windows'

import {
  MAX_RESUME_RETRIES,
  type ResumeAttemptOptions,
  resumeFailedToastId,
  resumeRetryDelayMs
} from './use-session-actions/resume-latches'

interface ResumeReattachOptions {
  activeSessionId: string | null
  activeSessionIdRef: MutableRefObject<string | null>
  creatingSessionRef: MutableRefObject<boolean>
  currentView: string
  gatewayState: string | undefined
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
  gatewayState,
  resumeSession,
  routeOwner,
  routedSessionId,
  selectedStoredSessionIdRef
}: ResumeReattachOptions): void {
  const reattachSessionId = useStore($resumeReattachSessionId)
  const attemptsRef = useRef<{ count: number; sessionId: null | string }>({ count: 0, sessionId: null })
  const routeOwnerRef = useRef<SessionProfileRoute | null>(routeOwner ?? null)
  routeOwnerRef.current = routeOwner ?? null

  useEffect(() => {
    const attempts = attemptsRef.current

    // A retry re-attached: the incident's "Resume failed" toast is stale now
    // (retries no longer clear the app's toasts on entry).
    if (activeSessionId && routedSessionId && attempts.count > 0 && attempts.sessionId === routedSessionId) {
      dismissNotification(resumeFailedToastId(routedSessionId))
    }

    // A bound runtime (or another chat) starts the next detach on a fresh cycle.
    if (activeSessionId || attempts.sessionId !== routedSessionId) {
      attempts.sessionId = routedSessionId
      attempts.count = 0
    }

    if (
      currentView !== 'chat' ||
      gatewayState !== 'open' ||
      !routedSessionId ||
      reattachSessionId !== routedSessionId ||
      attempts.count >= MAX_RESUME_RETRIES
    ) {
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
      const owner = secondaryWindowOwnerRoute() ?? routeOwnerRef.current ?? relayedWindowOwnerRoute() ?? undefined
      void resumeSession(sessionId, true, owner, { reattach: true })
    }, resumeRetryDelayMs(attempts.count))

    return () => clearTimeout(timer)
  }, [
    activeSessionId,
    activeSessionIdRef,
    creatingSessionRef,
    currentView,
    gatewayState,
    reattachSessionId,
    resumeSession,
    routedSessionId,
    selectedStoredSessionIdRef
  ])
}

// A resume that neither binds nor fails is the one state no latch above
// covers: the socket is healthy (other chats work), the history is painted,
// and `session.resume` / its history read simply has not answered. Without
// this the chat sat on "Updates and sending paused" until the 120 s request
// timeout, and a Retry joined that same hung request.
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
  gatewayState,
  resumeSession,
  routeOwner,
  resumeExhaustedSessionId: exhaustedSessionId,
  resumeFailedSessionId: failedSessionId,
  routedSessionId,
  selectedStoredSessionIdRef
}: ResumeReattachOptions & { resumeExhaustedSessionId: null | string; resumeFailedSessionId: null | string }): void {
  const reattachSessionId = useStore($resumeReattachSessionId)
  const [tick, setTick] = useState(0)
  const attemptsRef = useRef<{ count: number; sessionId: null | string }>({ count: 0, sessionId: null })
  const routeOwnerRef = useRef<SessionProfileRoute | null>(routeOwner ?? null)
  routeOwnerRef.current = routeOwner ?? null

  useEffect(() => {
    const attempts = attemptsRef.current

    if (activeSessionId || attempts.sessionId !== routedSessionId) {
      attempts.sessionId = routedSessionId
      attempts.count = 0
    }

    // Another self-heal (failed / detached / exhausted) already owns this chat.
    const latched = [failedSessionId, reattachSessionId, exhaustedSessionId].includes(routedSessionId)

    if (currentView !== 'chat' || gatewayState !== 'open' || !routedSessionId || activeSessionId || latched) {
      return
    }

    const sessionId = routedSessionId

    const timer = setTimeout(() => {
      if (creatingSessionRef.current || selectedStoredSessionIdRef.current !== sessionId || activeSessionIdRef.current) {
        return
      }

      if (attempts.count >= MAX_RESUME_STALL_ATTEMPTS) {
        setResumeExhaustedSessionId(sessionId)

        return
      }

      attempts.count += 1
      const owner = secondaryWindowOwnerRoute() ?? routeOwnerRef.current ?? relayedWindowOwnerRoute() ?? undefined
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
    gatewayState,
    reattachSessionId,
    resumeSession,
    routedSessionId,
    selectedStoredSessionIdRef,
    tick
  ])
}
