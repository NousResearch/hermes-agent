import { gatewayFailureKind } from '@hermes/shared'
import { atom } from 'nanostores'
import { useEffect, useRef } from 'react'

import { isRedialingError } from '@/store/gateway-dial-failures'
import { clearNotifications, notifyError } from '@/store/notifications'
import { setResumeExhaustedSessionId, setResumeFailedSessionId, setResumeReattachSessionId } from '@/store/session'

export interface ResumeAttemptOptions {
  authoritativeSnapshot?: boolean
  // use-resume-reattach's quiet retry of a chat that already shows its history.
  reattach?: boolean
  // Replace a resume flight that stopped answering instead of joining it.
  fresh?: boolean
}

/**
 * A fresh resume attempt (route change, retry, reconnect, reselect) retires
 * every latch an earlier attempt armed for the session: the self-heals in
 * use-route-resume / use-resume-reattach must stop treating it as stranded or
 * detached, and the chat view drops the exhausted error for the loader. This
 * attempt re-arms the one that matches how it ends.
 */
export function clearResumeLatches(storedSessionId: string): void {
  const retire = (current: null | string) => (current === storedSessionId ? null : current)

  setResumeFailedSessionId(retire)
  setResumeExhaustedSessionId(retire)
  setResumeReattachSessionId(retire)
}

// One backoff for both resume self-heals (use-route-resume's stranded retry and
// use-resume-reattach's quiet re-attach): capped so a dead backend never hot-loops.
export const MAX_RESUME_RETRIES = 4
const RESUME_RETRY_BASE_MS = 1_000
const RESUME_RETRY_MAX_MS = 8_000

export function resumeRetryDelayMs(attempt: number): number {
  return Math.min(RESUME_RETRY_MAX_MS, RESUME_RETRY_BASE_MS * 2 ** attempt)
}

/** False once the hook has unmounted. Setup sets it again because StrictMode
 *  replays every effect: setup, cleanup, setup. */
export function useMountedRef(): { readonly current: boolean } {
  const mountedRef = useRef(true)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- lifecycle guard drops stale async completions; it does not mirror an atom
  useEffect(() => {
    mountedRef.current = true

    return () => {
      mountedRef.current = false
    }
  }, [])

  return mountedRef
}

// A timeout can leave the socket open, so another reconnect may never
// trigger the history refresh that follows a successful attachment.
export async function activateForResume<T>(activate: () => Promise<T>, canRetry: () => boolean): Promise<T> {
  try {
    return await activate()
  } catch (error) {
    if (gatewayFailureKind(error) !== 'no_reply' || !canRetry()) { throw error }

    await new Promise(resolve => setTimeout(resolve, resumeRetryDelayMs(0)))
    if (!canRetry()) { throw error }

    return activate()
  }
}

export const resumeFailedToastId = (storedSessionId: string) => `resume-failed:${storedSessionId}`

/**
 * Opening a chat drops the toasts of the one before it. A re-attach retry
 * stays on the same chat and reruns up to four times; wiping every toast in
 * the app on each run would dismiss whatever else the user is reading.
 */
export function clearResumeToasts(options: ResumeAttemptOptions | undefined): void {
  if (!options?.reattach) {
    clearNotifications()
  }
}

/**
 * One "Resume failed" toast per incident, counted once. The first failure
 * shows it under a stable id; a re-attach retry is the same incident, so its
 * failure leaves that toast as it is instead of showing (and counting) it
 * again. use-resume-reattach dismisses it once a runtime binds.
 */
export function notifyResumeFailed(
  error: unknown,
  fallback: string,
  storedSessionId: string,
  options: ResumeAttemptOptions | undefined
): void {
  // A machine still being redialed is not a failure of this chat: the resume runs again once it is open.
  if (!options?.reattach && !isRedialingError(error)) {
    notifyError(error, fallback, { id: resumeFailedToastId(storedSessionId) })
  }
}

/** The last manual Retry, so the automatic stall re-attach restarts its whole
 *  15/30/60 s schedule from that click instead of firing an old timer right
 *  after it (a second request on top of the user's). */
export const $manualResumeRetry = atom<{ sequence: number; sessionId: null | string }>({ sequence: 0, sessionId: null })

export function noteManualResumeRetry(sessionId: string): void {
  $manualResumeRetry.set({ sequence: $manualResumeRetry.get().sequence + 1, sessionId })
}
