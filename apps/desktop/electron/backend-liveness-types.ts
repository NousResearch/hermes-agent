/**
 * Out-of-band liveness of a local Hermes backend process, read directly from
 * Electron main without touching the renderer WebSocket.
 */
export interface BackendLiveness {
  /** Raw `gateway_state` field from `gateway_state.json` (e.g. `'running'`, `'stopped'`), when present. */
  gatewayState?: string | null
  /** Whole seconds since `gateway_state.json` was last stamped, when parseable. */
  heartbeatAgeSeconds?: number | null
  /** Live or last-recorded process id, when known. */
  pid?: number
  /**
   * - `'alive'`: an owned child is still running, or the canonical gateway PID is alive and
   *   verified against PID reuse (cmdline match on POSIX; fresh heartbeat on Windows).
   * - `'stopped'`: `gateway_state.json` reports a terminal state (`stopped` / `startup_failed`),
   *   or its recorded PID is confirmed dead / recycled to a non-Hermes process.
   * - `'unknown'`: no state file, malformed record, remote backend, or unverified Windows PID
   *   whose heartbeat is stale.
   */
  state: 'alive' | 'stopped' | 'unknown'
}
