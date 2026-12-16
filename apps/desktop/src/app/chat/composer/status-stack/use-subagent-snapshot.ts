import { useStore } from '@nanostores/react'
import { useCallback, useContext, useEffect, useRef } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { TurnActivityContext } from '@/app/chat/turn-activity'
import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { pendingSessionReplay } from '@/store/gateway'
import { $liveWorkRoster, latestRosterKindAt } from '@/store/live-work-roster'
import { $gatewayState, $sessions, lineageAliases } from '@/store/session'
import { knownOwnerForSession, requestForOwnedSession } from '@/store/session-states'
import { $subagentsBySession, liveToolName, reconcileSubagentSnapshot, type SubagentPayload } from '@/store/subagents'

export const rejectUnownedSubagentRequest = async <T>(): Promise<T> => {
  throw new Error('Subagent owner unavailable')
}

// A replayed start can refer to the same child as a newer resumed run. Drain
// replay before reading the roster. If reconnect interrupts the read, take
// one fresh snapshot; further reconnects use the normal gateway-state effect.
async function readAfterReplay(sessionId: string, stillOwned: () => boolean) {
  let replay = pendingSessionReplay(sessionId)
  for (let attempt = 0; attempt < 2; attempt++) {
    if (replay && (!(await replay) || !stillOwned())) {
      return
    }

    const before = $subagentsBySession.get()[sessionId]
    const snapshot = await requestForOwnedSession<{
      delegations?: SubagentPayload[]
      subagents: SubagentPayload[]
      turn_activity?: { started_at?: number; last_activity_at?: number; current_tool?: string | null }
    }>(sessionId, rejectUnownedSubagentRequest, 'subagent.list', { session_id: sessionId })
    replay = pendingSessionReplay(sessionId)
    if (!replay) {
      return { before, snapshot }
    }
  }
}

/** Hydrate even an empty composer; live events remain authoritative over reads.
 *  `poll` keeps the 5s safety-net refresh — armed only while the turn or its workers
 *  exist; one-shot hydrate, focus refresh, and `$liveWorkRoster` backstop
 *  cover idle panes without periodic RPCs. */
export function useSubagentSnapshot(sessionId: string | null, poll = true, storedSessionId: string | null = null) {
  const view = useSessionView()
  const busy = useStore(view.$busy)
  const turn = useStore(view.$turnStartedAt)
  const activity = useContext(TurnActivityContext)
  const gatewayState = useStore($gatewayState)
  const paneVisible = usePaneVisible()
  const stateRef = useRef({ failures: 0, gen: 0, pending: false })

  const refresh = useCallback(async () => {
    if (!sessionId) {
      return
    }

    const state = stateRef.current

    if (state.pending || state.failures >= 3) {
      return
    }

    const gen = state.gen
    state.pending = true
    const owner = JSON.stringify(knownOwnerForSession(sessionId))
    const stillOwned = () => state.gen === gen && owner === JSON.stringify(knownOwnerForSession(sessionId))

    try {
      const result = await readAfterReplay(sessionId, stillOwned)
      if (result && state.gen === gen) {
        if (!stillOwned()) {
          activity?.set(null)
          return
        }

        const { before, snapshot } = result
        const live = snapshot.turn_activity
        activity?.set(
          busy && live
            ? {
                sessionId,
                turn,
                startedAt: live.started_at ? live.started_at * 1000 : undefined,
                updatedAt: live.last_activity_at ? live.last_activity_at * 1000 : undefined,
                currentTool: liveToolName(live.current_tool)
              }
            : null
        )

        if (before === $subagentsBySession.get()[sessionId] && Array.isArray(snapshot.subagents)) {
          reconcileSubagentSnapshot(sessionId, snapshot.subagents, snapshot.delegations ?? [])
        }

        state.failures = 0
      }
    } catch {
      // Older backends retain their event-fed frame; don't hot-loop a missing RPC.
      if (state.gen === gen) {
        activity?.set(null)
        state.failures++
      }
    } finally {
      if (state.gen === gen) {
        state.pending = false
      }
    }
  }, [activity, busy, sessionId, turn])

  useEffect(() => {
    const state = stateRef.current
    state.gen += 1
    state.failures = 0
    state.pending = false

    if (!sessionId || !paneVisible) {
      // Keep-alive tiles stay mounted; only poll while this pane is the visible tab (reveal re-runs the effect).
      return
    }

    void refresh()

    const retry = () => {
      state.failures = 0
      void refresh()
    }

    window.addEventListener('focus', retry)

    return () => {
      state.gen += 1
      activity?.set(null)
      window.removeEventListener('focus', retry)
    }
  }, [activity, sessionId, gatewayState, paneVisible, refresh])

  useEffect(() => {
    if (!sessionId || !paneVisible) {
      return
    }

    if (poll || busy) {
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
        void refresh()
      }
    }

    syncFromRoster()

    return $liveWorkRoster.listen(syncFromRoster)
  }, [busy, paneVisible, poll, refresh, sessionId, storedSessionId])
}
