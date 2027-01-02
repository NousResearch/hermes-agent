import { useEffect, useRef } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { backgroundRefreshSince, refreshBackgroundProcesses } from '@/store/composer-status'
import { $liveWorkRoster, latestRosterKindAt } from '@/store/live-work-roster'
import { $gatewayState, $sessions, lineageAliases } from '@/store/session'
import { onSessionRebound } from '@/store/session-gone-latch'

// Slow safety-net poll for silent exits (processes without notify_on_complete
// emit no event when they die). Only armed while a running row is on screen.
const BACKGROUND_POLL_MS = 5_000

/** Keep the composer status stack's background process list synced with the
 *  gateway without idle polling:
 *  - seeds on session open/change and on keep-alive reveal without resetting
 *    the dead-runtime latch (#98434)
 *  - re-syncs on gateway open/reconnect, canonical same-id session rebinds,
 *    window focus / visibilitychange, and when `$liveWorkRoster` reports
 *    background work the stack hasn't fetched yet
 *  - arms the 5s exit-detection poll only while a running row is visible (#73287) */
export function useBackgroundProcessSync(
  sessionId: null | string,
  hasRunningBackground: boolean,
  storedSessionId: null | string
): void {
  const paneVisible = usePaneVisible()

  // Seed on mount / session change (without resetting the dead-runtime latch,
  // #98434) and re-sync when a keep-alive tile reveals, never when it hides.
  // One effect handles both so initial visible mount issues a single
  // `process.list` (#73287).
  const seededSessionRef = useRef<null | string>(null)
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- previous-value tracker for the session seed and the hidden → visible edge; lagging a render IS the contract
  useEffect(() => {
    if (!sessionId || (seededSessionRef.current === sessionId && !paneVisible)) {
      return
    }

    seededSessionRef.current = sessionId
    void refreshBackgroundProcesses(sessionId)
  }, [paneVisible, sessionId])

  // Socket open / reconnect, canonical same-id rebinds, and tab/window return:
  // active while this pane is visible, with zero extra React re-renders.
  useEffect(() => {
    if (!sessionId || !paneVisible) {
      return
    }

    const unlistenGateway = $gatewayState.listen((state, oldState) => {
      if (state === 'open' && oldState !== 'open') {
        void refreshBackgroundProcesses(sessionId)
      }
    })

    let active = true
    const unlistenRebind = onSessionRebound((ids, info) => {
      if (!ids.includes(sessionId)) {
        return
      }

      // On a warm switch, `session.activate` is dispatched right before the
      // mount/switch effect above issues its seed `process.list`. Skip the
      // duplicate read when `session.activate` resolves without recovering a
      // gone latch and that newer seed already succeeded (or wait on an
      // in-flight seed and refresh only if it fails).
      if (!info.recovered.includes(sessionId) && info.startedAt > 0) {
        const covered = backgroundRefreshSince(sessionId, info.startedAt)

        if (covered === true) {
          return
        }

        if (covered !== false) {
          void covered.then(ok => {
            if (!ok && active) {
              void refreshBackgroundProcesses(sessionId)
            }
          })

          return
        }
      }

      void refreshBackgroundProcesses(sessionId)
    })

    const onReturn = () => {
      if (document.visibilityState === 'visible') {
        void refreshBackgroundProcesses(sessionId)
      }
    }

    window.addEventListener('focus', onReturn)
    document.addEventListener('visibilitychange', onReturn)

    return () => {
      active = false
      unlistenGateway()
      unlistenRebind()
      window.removeEventListener('focus', onReturn)
      document.removeEventListener('visibilitychange', onReturn)
    }
  }, [paneVisible, sessionId])

  // Live-work roster backstop: if `subagent.roster` reports background work for
  // this conversation while the composer stack has none, fetch `process.list`
  // once per new roster snapshot.
  useEffect(() => {
    if (!sessionId || !paneVisible || hasRunningBackground) {
      return
    }

    const durableId = storedSessionId ?? sessionId
    let lastProbedAt = -Infinity

    const syncFromRoster = () => {
      const aliases = lineageAliases(durableId, $sessions.get())
      const rosterAt = latestRosterKindAt($liveWorkRoster.get(), 'background', aliases)

      if (rosterAt !== null && rosterAt > lastProbedAt) {
        lastProbedAt = rosterAt
        void refreshBackgroundProcesses(sessionId)
      }
    }

    syncFromRoster()

    return $liveWorkRoster.listen(syncFromRoster)
  }, [hasRunningBackground, paneVisible, sessionId, storedSessionId])

  // Safety-net 5s poll only while a running background process is tracked and
  // this pane is visible (#73287).
  useEffect(() => {
    if (!sessionId || !hasRunningBackground || !paneVisible) {
      return
    }

    const timer = setInterval(() => {
      if (document.visibilityState === 'visible') {
        void refreshBackgroundProcesses(sessionId)
      }
    }, BACKGROUND_POLL_MS)

    return () => clearInterval(timer)
  }, [hasRunningBackground, paneVisible, sessionId])
}
