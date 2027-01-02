import type { SessionWorktree, SessionWorktreesResult } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useRef } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { useSessionSlice, useStoreSelector, useStoresSelector } from '@/lib/use-session-slice'
import { refreshPullRequests } from '@/store/pull-requests'
import { $gatewayState } from '@/store/session'
import { $sessionStates, requestForOwnedSession } from '@/store/session-states'
import {
  $sessionWorktreesBySession,
  clearSessionWorktrees,
  readSessionWorktrees,
  SESSION_WORKTREE_OWNER_STORES,
  sessionBranchLookups,
  sessionGitOwner,
  sessionWorktreeOwnerKey,
  sessionWorktreesOwnerOf,
  setSessionWorktrees
} from '@/store/session-worktrees'
import { $subagentsBySession } from '@/store/subagents'

const POLL_MS = 10_000

// Shared by every caller of one session on the SAME owner (the branches chip, the subagent rows):
// one request at a time, and a poll within half an interval of the last answer is skipped, so two
// mounted callers cost one. Keyed by owner + session so two machines never share a read.
const inFlight = new Map<string, Promise<SessionWorktreesResult>>()
const fetchedAt = new Map<string, number>()

const rejectUnowned = async <T>(): Promise<T> => {
  throw new Error('Session owner unavailable')
}

/** Keep `$sessionWorktreesBySession[sessionId]` and the PRs of its branches fresh while this pane
 *  shows it: on mount, on focus, and every 10 s while the session has active work (turn busy or
 *  live subagents). Idle panes stop periodic polling. The PR store keeps its own per-branch TTL,
 *  so a lane's PR that opens or merges shows within it. A backend without `session.worktrees`
 *  fails three times and stops asking; the row then stays the folder's single branch.
 *  Returns the current session's rows fenced to the active owner identity. */
export function useSessionWorktrees(sessionId: null | string | undefined): SessionWorktree[] {
  const gatewayState = useStore($gatewayState)
  const paneVisible = usePaneVisible()
  const ownerKey = useStoresSelector(SESSION_WORKTREE_OWNER_STORES, () => sessionWorktreeOwnerKey(sessionId))
  const rawRows = useSessionSlice($sessionWorktreesBySession, sessionId ?? null)
  const busy = useStoreSelector($sessionStates, map => Boolean(sessionId && map[sessionId]?.busy))
  const hasLiveSubagents = useStoreSelector($subagentsBySession, map =>
    Boolean(sessionId && map[sessionId]?.some(item => item.status === 'running' || item.status === 'queued'))
  )
  const active = busy || hasLiveSubagents
  const stateRef = useRef({ failures: 0, gen: 0, pending: false, queued: false })

  const refresh = useCallback(
    async (force = false) => {
      if (!sessionId) {
        return
      }

      const state = stateRef.current
      const dispatchOwnerKey = sessionWorktreeOwnerKey(sessionId)
      const cacheKey = `${dispatchOwnerKey}\0${sessionId}`
      const recent = Date.now() - (fetchedAt.get(cacheKey) ?? 0) < POLL_MS / 2

      if (state.failures >= 3 || (recent && !force)) {
        return
      }

      if (state.pending) {
        if (force) {
          state.queued = true
        }

        return
      }

      const gen = state.gen
      const gitOwner = sessionGitOwner(sessionId)
      state.pending = true
      const existing = inFlight.get(cacheKey)
      const promise =
        existing ??
        requestForOwnedSession<SessionWorktreesResult>(sessionId, rejectUnowned, 'session.worktrees', {
          session_id: sessionId
        })

      if (!existing) {
        inFlight.set(cacheKey, promise)
      }

      try {
        const result = await promise

        if (state.gen === gen && sessionWorktreeOwnerKey(sessionId) === dispatchOwnerKey) {
          if (Array.isArray(result.worktrees)) {
            setSessionWorktrees(sessionId, result.worktrees, dispatchOwnerKey)
            // Their PRs are asked on the machine that answered, not the window's.
            void refreshPullRequests(sessionBranchLookups(result.worktrees), false, gitOwner)
            fetchedAt.set(cacheKey, Date.now())
          }

          state.failures = 0
        }
      } catch {
        if (state.gen === gen) {
          state.failures++
        }
      } finally {
        if (!existing && inFlight.get(cacheKey) === promise) {
          inFlight.delete(cacheKey)
        }

        if (state.gen === gen) {
          state.pending = false

          if (state.queued) {
            state.queued = false
            void refresh(true)
          }
        }
      }
    },
    [sessionId]
  )

  useEffect(() => {
    const state = stateRef.current
    state.gen += 1
    state.failures = 0
    state.pending = false
    state.queued = false

    if (sessionId) {
      const prevOwner = sessionWorktreesOwnerOf($sessionWorktreesBySession.get()[sessionId])

      if (prevOwner !== undefined && prevOwner !== ownerKey) {
        clearSessionWorktrees(sessionId)
      }
    }

    if (!sessionId || !paneVisible) {
      return
    }

    void refresh(true)

    const retry = () => {
      state.failures = 0
      void refresh(true)
    }

    window.addEventListener('focus', retry)

    return () => {
      state.gen += 1
      state.queued = false
      window.removeEventListener('focus', retry)
    }
  }, [sessionId, ownerKey, gatewayState, paneVisible, refresh])

  useEffect(() => {
    if (!sessionId || !paneVisible || !active) {
      return
    }

    const state = stateRef.current
    const gen = state.gen
    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') {
        void refresh()
      }
    }, POLL_MS)

    return () => {
      window.clearInterval(timer)

      // When active work finishes while this pane stays visible for the same session,
      // Effect 1 did not run so `gen` still matches; force a final read.
      if (state.gen === gen) {
        void refresh(true)
      }
    }
  }, [active, gatewayState, ownerKey, paneVisible, refresh, sessionId])

  return readSessionWorktrees(sessionId, sessionId ? { [sessionId]: rawRows } : {}, ownerKey)
}
