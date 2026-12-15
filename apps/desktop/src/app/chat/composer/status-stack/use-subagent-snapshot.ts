import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useRef, useState } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { isMissingRpcMethod } from '@/lib/gateway-rpc'
import { $liveWorkRoster, latestRosterKindAt } from '@/store/live-work-roster'
import { $gatewayState, $sessions, lineageAliases } from '@/store/session'
import { knownOwnerForSession, requestForOwnedSession } from '@/store/session-states'
import { $subagentsBySession, reconcileSubagentSnapshot, type SubagentPayload } from '@/store/subagents'

export const rejectUnownedSubagentRequest = async <T>(): Promise<T> => {
  throw new Error('Subagent owner unavailable')
}

/** Hydrate even an empty composer; live events remain authoritative over reads.
 *  `poll` keeps the 5s safety-net refresh — armed only while live subagents
 *  exist; one-shot hydrate, focus refresh, and `$liveWorkRoster` backstop
 *  cover idle panes without periodic RPCs. */
export function useSubagentSnapshot(sessionId: string | null, poll = true, storedSessionId: string | null = null) {
  const gatewayState = useStore($gatewayState)
  const paneVisible = usePaneVisible()
  const [stale, setStale] = useState<{ id: string; since: number } | null>(null)
  const stateRef = useRef({ failures: 0, gen: 0, pending: false, retryAt: 0, unsupported: null as string | null })

  const refresh = useCallback(
    async (force = false) => {
      if (!sessionId) {
        return
      }

      const state = stateRef.current

      const owner = JSON.stringify(knownOwnerForSession(sessionId))

      if (state.pending || state.unsupported === owner || (!force && Date.now() < state.retryAt)) {
        return
      }

      const gen = state.gen
      state.pending = true
      const before = $subagentsBySession.get()[sessionId]

      try {
        const snapshot = await requestForOwnedSession<{
          delegations?: SubagentPayload[]
          subagents: SubagentPayload[]
        }>(sessionId, rejectUnownedSubagentRequest, 'subagent.list', { session_id: sessionId })

        if (state.gen === gen) {
          if (
            owner === JSON.stringify(knownOwnerForSession(sessionId)) &&
            before === $subagentsBySession.get()[sessionId] &&
            Array.isArray(snapshot.subagents)
          ) {
            reconcileSubagentSnapshot(sessionId, snapshot.subagents, snapshot.delegations ?? [])
          }

          state.failures = 0
          state.retryAt = 0
          setStale(null)
        }
      } catch (error) {
        // Older backends retain their event-fed frame; don't hot-loop a missing RPC.
        if (state.gen === gen && owner === JSON.stringify(knownOwnerForSession(sessionId))) {
          if (isMissingRpcMethod(error)) {
            state.unsupported = owner
            setStale(null)
            return
          }

          state.retryAt = Date.now() + Math.min(60_000, 5000 * 2 ** state.failures)
          state.failures++
          const since = Date.now()
          setStale(previous => (previous?.id === sessionId ? previous : { id: sessionId, since }))
        }
      } finally {
        if (state.gen === gen) {
          state.pending = false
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
    state.retryAt = 0
    state.unsupported = null

    if (!sessionId || !paneVisible) {
      // Keep-alive tiles stay mounted; only poll while this pane is the visible tab (reveal re-runs the effect).
      return
    }

    void refresh()

    const retry = () => {
      void refresh(true)
    }

    window.addEventListener('focus', retry)

    return () => {
      state.gen += 1
      window.removeEventListener('focus', retry)
    }
  }, [sessionId, gatewayState, paneVisible, refresh])

  useEffect(() => {
    if (!sessionId || !paneVisible) {
      return
    }

    if (poll) {
      const timer = window.setInterval(() => {
        if (document.visibilityState === 'visible') {
          void refresh()
        }
      }, 5000)

      return () => {
        window.clearInterval(timer)
      }
    }

    const durableId = storedSessionId ?? sessionId
    let lastProbedAt = -Infinity

    const syncFromRoster = () => {
      const aliases = lineageAliases(durableId, $sessions.get())
      const rosterAt = latestRosterKindAt($liveWorkRoster.get(), 'subagents', aliases)

      if (rosterAt !== null && rosterAt > lastProbedAt) {
        lastProbedAt = rosterAt
        void refresh(true)
      }
    }

    syncFromRoster()

    return $liveWorkRoster.listen(syncFromRoster)
  }, [paneVisible, poll, refresh, sessionId, storedSessionId])

  return poll && paneVisible && stale && stale.id === sessionId
    ? { retry: () => void refresh(true), since: stale.since }
    : null
}
