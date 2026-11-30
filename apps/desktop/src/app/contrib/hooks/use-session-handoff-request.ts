import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { translateNow } from '@/i18n'
import { notifyError } from '@/store/notifications'
import { $sessionHandoffRequest } from '@/store/session-handoff'

interface HandoffResult {
  ok: boolean
  error?: string | null
}

export interface SessionHandoffRequestDeps {
  getRuntimeIdForStoredSession: (sessionId: string) => string | null | undefined
  handoffSession: (platform: string, options: { sessionId: string }) => Promise<HandoffResult>
  resumeSession: (sessionId: string) => Promise<unknown>
}

// "Hand off to…" from a session menu: the same `handoffSession` the
// `/handoff <platform>` slash command runs, aimed at the row's session.
// handoff.request addresses a LIVE session, so a row with no runtime yet is
// resumed first (the way opening it would). Consume-once, like
// $newProjectSessionRequest.
export function useSessionHandoffRequest({
  getRuntimeIdForStoredSession,
  handoffSession,
  resumeSession
}: SessionHandoffRequestDeps) {
  const sessionHandoffRequest = useStore($sessionHandoffRequest)

  useEffect(() => {
    if (!sessionHandoffRequest) {
      return
    }

    const { platform, sessionId } = sessionHandoffRequest

    $sessionHandoffRequest.set(null)

    void (async () => {
      try {
        let runtimeId = getRuntimeIdForStoredSession(sessionId)

        if (!runtimeId) {
          await resumeSession(sessionId)
          runtimeId = getRuntimeIdForStoredSession(sessionId)
        }

        if (!runtimeId) {
          throw new Error(translateNow('desktop.sessionUnavailable'))
        }

        const result = await handoffSession(platform, { sessionId: runtimeId })

        if (!result.ok && result.error) {
          notifyError(new Error(result.error), result.error)
        }
      } catch (err) {
        notifyError(err, translateNow('desktop.sessionUnavailable'))
      }
    })()
  }, [getRuntimeIdForStoredSession, handoffSession, resumeSession, sessionHandoffRequest])
}
