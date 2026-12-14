// A reconnect re-reads the gateway config only when it may have changed: the
// backend process is new (its `gateway.ready` `replay_epoch` moved, or was never
// advertised) or the socket was down long enough for an edit to land. A brief
// blip to the same process keeps the config already in memory.
export const SAME_PROCESS_BLIP_MS = 30_000

export function createReconnectConfigGate(now: () => number = Date.now) {
  let epoch: null | string = null
  let lostAt: null | number = null
  let onReady: ((epoch: null | string) => void) | null = null

  return {
    /** Every `gateway.ready` on the primary socket. */
    noteReady(replayEpoch: unknown) {
      epoch = typeof replayEpoch === 'string' && replayEpoch ? replayEpoch : null
      onReady?.(epoch)
      onReady = null
    },
    /** The open → closed edge. */
    noteLost() {
      lostAt ??= now()
    },
    /** Call right before the dial (its ready can land before connect() returns); the
     *  result resolves once that ready arrives, or after `timeoutMs`. */
    beginDial(): (timeoutMs: number) => Promise<boolean> {
      const before = epoch
      const ready = new Promise<null | string>(resolve => (onReady = resolve))

      return async timeoutMs => {
        let timer: ReturnType<typeof setTimeout> | undefined
        const timeout = new Promise<null>(resolve => (timer = setTimeout(() => resolve(null), timeoutMs)))
        const after = await Promise.race([ready, timeout])
        clearTimeout(timer)
        const blip = lostAt !== null && now() - lostAt < SAME_PROCESS_BLIP_MS
        lostAt = null

        return !(before !== null && after === before && blip)
      }
    }
  }
}
