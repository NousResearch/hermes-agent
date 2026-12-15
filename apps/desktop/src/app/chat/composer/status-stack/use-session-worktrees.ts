import type { SessionWorktreesResult } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { refreshPullRequests } from '@/store/pull-requests'
import { $gatewayState } from '@/store/session'
import { requestForOwnedSession } from '@/store/session-states'
import { sessionBranchLookups, sessionGitOwner, setSessionWorktrees } from '@/store/session-worktrees'

const POLL_MS = 10_000

// Shared by every caller of one session (the branches chip, the subagent rows): one request at a time,
// and a poll within half an interval of the last answer is skipped, so two mounted callers cost one.
const inFlight = new Set<string>()
const fetchedAt = new Map<string, number>()

const rejectUnowned = async <T>(): Promise<T> => {
  throw new Error('Session owner unavailable')
}

/** Keep `$sessionWorktreesBySession[sessionId]` and the PRs of its branches fresh while this pane
 *  shows it: on mount, every 10 s while the window is visible, and on focus. The PR store keeps its
 *  own per-branch TTL, so a lane's PR that opens or merges shows within it. A backend without
 *  `session.worktrees` fails three times and stops asking; the row then stays the folder's single
 *  branch. */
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

    const refresh = async (force = false) => {
      const recent = Date.now() - (fetchedAt.get(sessionId) ?? 0) < POLL_MS / 2

      if (cancelled || pending || failures >= 3 || inFlight.has(sessionId) || (recent && !force)) {
        return
      }

      pending = true
      inFlight.add(sessionId)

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
          // Their PRs are asked on the machine that answered, not the window's.
          void refreshPullRequests(sessionBranchLookups(result.worktrees), false, sessionGitOwner(sessionId))
        }

        fetchedAt.set(sessionId, Date.now())
        failures = 0
      } catch {
        failures++
      } finally {
        pending = false
        inFlight.delete(sessionId)
      }
    }

    void refresh(true)

    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') {
        void refresh()
      }
    }, POLL_MS)

    const retry = () => {
      failures = 0
      void refresh(true)
    }

    window.addEventListener('focus', retry)

    return () => {
      cancelled = true
      window.clearInterval(timer)
      window.removeEventListener('focus', retry)
    }
  }, [sessionId, gatewayState, paneVisible])
}
