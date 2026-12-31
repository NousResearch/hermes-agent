import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useRef, useState } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { isMissingRpcMethod } from '@/lib/gateway-rpc'
import { $liveWorkRoster, latestRosterKindAt } from '@/store/live-work-roster'
import { $onBattery, batteryPollInterval } from '@/store/power'
import { $gatewayState, $sessions, lineageAliases } from '@/store/session'
import { knownOwnerForSession, requestForOwnedSession } from '@/store/session-states'
import {
  $subagentsBySession,
  reconcileSubagentSnapshot,
  recordDelegationOutcomes,
  type SubagentPayload
} from '@/store/subagents'

/** Safety-net poll while a subagent is running with no recent stream updates. */
export const SUBAGENT_POLL_MS = 5_000
/** Slower backstop while live `subagent.*` events are actively updating this session. */
export const SUBAGENT_EVENT_BACKSTOP_MS = 30_000
/** How long after the last live event the session is still considered actively streaming. */
export const SUBAGENT_EVENT_FRESH_MS = 10_000

const isWindowViewed = () => document.visibilityState === 'visible' && document.hasFocus()

export const rejectUnownedSubagentRequest = async <T>(): Promise<T> => {
  throw new Error('Subagent owner unavailable')
}

/** Hydrate even an empty composer; live events remain authoritative over reads.
 *  `poll` keeps the 5s safety-net refresh when a running subagent goes quiet,
 *  and relaxes to a 30s backstop while live `subagent.*` events are flowing for
 *  the session (paused while unfocused/hidden); one-shot hydrate, focus refresh,
 *  and `$liveWorkRoster` backstop cover idle panes without periodic RPCs. */
export function useSubagentSnapshot(sessionId: string | null, poll = true, storedSessionId: string | null = null) {
  const gatewayState = useStore($gatewayState)
  const paneVisible = usePaneVisible()
  const [stale, setStale] = useState<{ id: string; since: number } | null>(null)

  const stateRef = useRef({
    failures: 0,
    gen: 0,
    lastRefreshAt: -Infinity,
    pending: false,
    reconciling: false,
    retryAt: 0,
    unsupported: null as string | null
  })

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
      state.lastRefreshAt = Date.now()
      const before = $subagentsBySession.get()[sessionId]

      try {
        const snapshot = await requestForOwnedSession<{
          delegations?: SubagentPayload[]
          /** Optional on newer backends: terminal `{delegation_id, task_index, status}` per finished task. */
          outcomes?: SubagentPayload[]
          subagents: SubagentPayload[]
        }>(sessionId, rejectUnownedSubagentRequest, 'subagent.list', { session_id: sessionId })

        if (state.gen === gen) {
          if (
            owner === JSON.stringify(knownOwnerForSession(sessionId)) &&
            before === $subagentsBySession.get()[sessionId] &&
            Array.isArray(snapshot.subagents)
          ) {
            state.reconciling = true

            try {
              reconcileSubagentSnapshot(sessionId, snapshot.subagents, snapshot.delegations ?? [])
              recordDelegationOutcomes(sessionId, Array.isArray(snapshot.outcomes) ? snapshot.outcomes : [])
            } finally {
              state.reconciling = false
            }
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

    const retryOnVisible = () => {
      if (document.visibilityState === 'visible') {
        retry()
      }
    }

    window.addEventListener('focus', retry)
    document.addEventListener('visibilitychange', retryOnVisible)
    const stopPower = window.hermesDesktop?.onPowerResume?.(retry)

    return () => {
      state.gen += 1
      window.removeEventListener('focus', retry)
      document.removeEventListener('visibilitychange', retryOnVisible)
      stopPower?.()
    }
  }, [sessionId, gatewayState, paneVisible, refresh])

  useEffect(() => {
    if (!sessionId || !paneVisible) {
      return
    }

    if (poll) {
      let lastObserved = $subagentsBySession.get()[sessionId]
      let lastEventAt = -Infinity
      const stopEvents = $subagentsBySession.listen(map => {
        const next = map[sessionId]

        if (next !== lastObserved) {
          lastObserved = next

          if (!stateRef.current.reconciling) {
            lastEventAt = Date.now()
          }
        }
      })

      let timer: null | number = null

      const stopTimer = () => {
        if (timer !== null) {
          window.clearInterval(timer)
          timer = null
        }
      }

      const startTimer = () => {
        if (timer === null) {
          timer = window.setInterval(() => {
            if (!isWindowViewed()) {
              return
            }

            const now = Date.now()
            const eventsFresh = now - lastEventAt < SUBAGENT_EVENT_FRESH_MS
            const cadenceMs = eventsFresh
              ? batteryPollInterval(SUBAGENT_EVENT_BACKSTOP_MS, $onBattery.get())
              : SUBAGENT_POLL_MS

            if (now - stateRef.current.lastRefreshAt >= cadenceMs) {
              void refresh()
            }
          }, SUBAGENT_POLL_MS)
        }
      }

      const syncViewed = () => {
        if (isWindowViewed()) {
          startTimer()
        } else {
          stopTimer()
        }
      }

      if (isWindowViewed()) {
        startTimer()
      }

      window.addEventListener('focus', syncViewed)
      window.addEventListener('blur', syncViewed)
      document.addEventListener('visibilitychange', syncViewed)

      return () => {
        stopEvents()
        stopTimer()
        window.removeEventListener('focus', syncViewed)
        window.removeEventListener('blur', syncViewed)
        document.removeEventListener('visibilitychange', syncViewed)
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
