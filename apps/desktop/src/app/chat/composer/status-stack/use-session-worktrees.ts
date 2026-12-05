import type { SessionWorktreesResult } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { $gatewayState } from '@/store/session'
import { requestForOwnedSession } from '@/store/session-states'
import { setSessionWorktrees } from '@/store/session-worktrees'

const POLL_MS = 10_000

const rejectUnowned = async <T>(): Promise<T> => {
  throw new Error('Session owner unavailable')
}

/** Keep `$sessionWorktreesBySession[sessionId]` fresh while this pane shows it: on mount, every
 *  10 s while the window is visible, and on focus. A backend without `session.worktrees` fails
 *  three times and stops asking; the row then stays the folder's single branch. */
export function useSessionWorktrees(sessionId: null | string | undefined) {
  const gatewayState = useStore($gatewayState)
  const paneVisible = usePaneVisible()

  useEffect(() => {
    if (!sessionId || !paneVisible) {
      return
    }

    let cancelled = false
    let pending = false
    let failures = 0

    const refresh = async () => {
      if (cancelled || pending || failures >= 3) {
        return
      }

      pending = true

      try {
        const result = await requestForOwnedSession<SessionWorktreesResult>(
          sessionId,
          rejectUnowned,
          'session.worktrees',
          {
            session_id: sessionId
          }
        )

        if (!cancelled && Array.isArray(result.worktrees)) {
          setSessionWorktrees(sessionId, result.worktrees)
        }

        failures = 0
      } catch {
        failures++
      } finally {
        pending = false
      }
    }

    void refresh()

    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') {
        void refresh()
      }
    }, POLL_MS)

    const retry = () => {
      failures = 0
      void refresh()
    }

    window.addEventListener('focus', retry)

    return () => {
      cancelled = true
      window.clearInterval(timer)
      window.removeEventListener('focus', retry)
    }
  }, [sessionId, gatewayState, paneVisible])
}
