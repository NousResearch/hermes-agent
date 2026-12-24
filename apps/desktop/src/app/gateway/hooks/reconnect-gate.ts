// What a primary reconnect may skip, judged from how the socket dropped and
// which server process answers the redial.
//  - Config: re-read before the redial settles when the backend process is new
//    (its `gateway.ready` `replay_epoch` moved, or was never advertised) or the
//    socket was down long. A short blip to the same process re-reads it later,
//    coalesced: `replay_epoch` names the event stream, not the config revision,
//    and the gateway exposes no revision, so an edit made in the gap still lands.
//  - Descriptor re-probe: skipped once when the server itself closed the open
//    socket with 1011 (fanout overflow, send deadline, stalled lane) — the
//    endpoint just answered, so probing it only delays the redial.
export const SAME_PROCESS_BLIP_MS = 30_000
export const DEFERRED_CONFIG_REFRESH_MS = 5_000
const SERVER_ALIVE_CLOSE = 1011

export function createReconnectGate(now: () => number = Date.now) {
  let epoch: null | string = null
  let lostAt: null | number = null
  let serverClosedAlive = false
  let onReady: ((epoch: null | string) => void) | null = null
  let deferred: ReturnType<typeof setTimeout> | undefined
  let deferredRefresh: (() => Promise<void>) | null = null

  const cancelDeferred = () => {
    clearTimeout(deferred)
    deferred = undefined
    deferredRefresh = null
  }

  return {
    dispose: cancelDeferred,
    /** The `replay_epoch` of the latest `gateway.ready` (null: none, or not advertised). */
    currentEpoch: () => epoch,
    /** Every `gateway.ready` on the primary socket. */
    noteReady(replayEpoch: unknown) {
      epoch = typeof replayEpoch === 'string' && replayEpoch ? replayEpoch : null
      onReady?.(epoch)
      onReady = null
    },
    /** Every close; `serverCode` only for an open socket we did not close ourselves. */
    noteLost(serverCode?: number) {
      lostAt ??= now()
      serverClosedAlive = serverCode === SERVER_ALIVE_CLOSE
    },
    /** Run `probe` unless the drop just proved the endpoint alive (one redial only). */
    async reprobe(force: boolean | undefined, probe: () => Promise<unknown>) {
      const skip = serverClosedAlive && !force
      serverClosedAlive = false

      if (!skip) {
        await probe()
      }
    },
    /** Call before the dial (its ready can land before connect() returns). The result runs
     *  `refresh` now, or — when that ready names the same process after a short outage —
     *  once later, sharing one pending run with any other blip. */
    beginDial(): (timeoutMs: number, refresh: () => Promise<void>) => Promise<void> {
      const before = epoch
      const ready = new Promise<null | string>(resolve => (onReady = resolve))

      return async (timeoutMs, refresh) => {
        let timer: ReturnType<typeof setTimeout> | undefined
        const timeout = new Promise<null>(resolve => (timer = setTimeout(() => resolve(null), timeoutMs)))
        const after = await Promise.race([ready, timeout])
        clearTimeout(timer)
        const blip = lostAt !== null && now() - lostAt < SAME_PROCESS_BLIP_MS
        lostAt = null

        if (before !== null && after === before && blip) {
          deferredRefresh = refresh
          deferred ??= setTimeout(() => {
            const run = deferredRefresh
            cancelDeferred()
            void run?.().catch(() => undefined)
          }, DEFERRED_CONFIG_REFRESH_MS)

          return
        }

        cancelDeferred()
        await refresh()
      }
    }
  }
}
