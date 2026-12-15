// Fast recovery for a remote backend that is in a failure state.
//
// A remote gateway restarted on the other machine is only noticed again when the renderer redials,
// and that cadence is minutes long once the primary connection is healthy (remote-liveness.ts). Each
// redial also pays a full liveness probe against /api/status, whose cold payload routinely runs
// seconds, so the app sat on a dead socket for 179 s in the field after a Windows gateway restart.
//
// While a connection is failing, this watches GET /api/health instead: one short request per tick,
// 2 s apart at first, backing off to 15 s so an outage that lasts hours does not become a reconnect
// storm. The first answer hands off to the reconnect path the app already runs (the renderer redial),
// so nothing here opens a socket of its own.
//
// /api/health is mandatory, never a TCP connect: during a gateway restart the Tailscale serve in
// front of it answers 502 on a port that accepts connections, so a TCP check reads "up" while the
// gateway is still coming back. The route is public (hermes_cli/dashboard_auth/public_paths.py), so a
// recovery probe needs no credential.

export const REMOTE_RECOVERY_HEALTH_PATH = '/api/health'

/** One recovery request is a liveness check, not a readiness wait: keep it short and try again. */
export const REMOTE_RECOVERY_PROBE_TIMEOUT_MS = 1_500

/** First cadence: the peer answered a redial a moment ago, so it may already be back. */
export const REMOTE_RECOVERY_FIRST_DELAY_MS = 2_000

/** Ceiling after the backoff grows: at most four requests a minute for one dead peer. */
export const REMOTE_RECOVERY_MAX_DELAY_MS = 15_000

/** Attempts at the first cadence before the delay doubles, so a fast restart recovers in ~2 s. */
export const REMOTE_RECOVERY_BACKOFF_AFTER_ATTEMPTS = 3

/** Delay before the next probe of a connection that has failed `failures` times. */
export function remoteRecoveryDelayMs(failures: number): number {
  if (failures <= REMOTE_RECOVERY_BACKOFF_AFTER_ATTEMPTS) {
    return REMOTE_RECOVERY_FIRST_DELAY_MS
  }

  return Math.min(REMOTE_RECOVERY_FIRST_DELAY_MS * 2 ** (failures - REMOTE_RECOVERY_BACKOFF_AFTER_ATTEMPTS), REMOTE_RECOVERY_MAX_DELAY_MS)
}

export interface RemoteRecoveryProbeDeps<TConnection> {
  /** One bounded GET; it rejects for anything but 2xx, including the 502 a restarting peer serves. */
  probe: (connection: TConnection, path: string, options: { timeoutMs: number }) => Promise<unknown>
  /** The peer answers again: run the app's existing redial path. Called once per recovery. */
  recovered: (connection: TConnection) => void
  log?: (message: string) => void
}

interface RecoveryLoop<TConnection> {
  connection: TConnection
  failures: number
  timer: null | ReturnType<typeof setTimeout>
}

/**
 * One recovery watch per failing connection, keyed by whatever names it for its owner (the registry
 * connection id, or the route it belongs to). Watching starts on a failed liveness probe, stops on a
 * successful one, on `stop`/`stopAll` (park, removal, quit) and after a recovery, and never runs for
 * a connection that has not failed.
 */
export class RemoteRecoveryProbe<TConnection> {
  readonly #deps: RemoteRecoveryProbeDeps<TConnection>
  readonly #loops = new Map<string, RecoveryLoop<TConnection>>()

  constructor(deps: RemoteRecoveryProbeDeps<TConnection>) {
    this.#deps = deps
  }

  /** Bind a new descriptor without resetting the backoff: a repeated failure means still down. */
  noteFailure(key: string, connection: TConnection): void {
    const existing = this.#loops.get(key)

    if (existing) {
      existing.connection = connection

      return
    }

    const loop: RecoveryLoop<TConnection> = { connection, failures: 0, timer: null }
    this.#loops.set(key, loop)
    this.#deps.log?.(`[recovery] ${key}: watching ${REMOTE_RECOVERY_HEALTH_PATH} while the backend recovers`)
    this.#schedule(key, loop)
  }

  /** The peer answered a redial: nothing to recover, and nothing to probe for it. */
  noteSuccess(key: string): void {
    this.stop(key)
  }

  stop(key: string): void {
    const loop = this.#loops.get(key)

    if (!loop) {
      return
    }

    this.#clear(loop)
    this.#loops.delete(key)
  }

  stopAll(): void {
    for (const loop of this.#loops.values()) {
      this.#clear(loop)
    }

    this.#loops.clear()
  }

  /** Keys currently watched; an empty list proves a park or a healthy peer left no timer behind. */
  activeKeys(): string[] {
    return [...this.#loops.keys()]
  }

  #clear(loop: RecoveryLoop<TConnection>): void {
    if (loop.timer !== null) {
      clearTimeout(loop.timer)
      loop.timer = null
    }
  }

  #schedule(key: string, loop: RecoveryLoop<TConnection>): void {
    loop.timer = setTimeout(() => {
      loop.timer = null
      void this.#probeOnce(key, loop)
    }, remoteRecoveryDelayMs(loop.failures))

    // A watch outliving the app is the one thing a recovery timer must never be: the handle alone
    // would keep a Node process alive after every window is gone.
    ;(loop.timer as { unref?: () => void }).unref?.()
  }

  async #probeOnce(key: string, loop: RecoveryLoop<TConnection>): Promise<void> {
    if (this.#loops.get(key) !== loop) {
      return
    }

    let healthy = false

    try {
      await this.#deps.probe(loop.connection, REMOTE_RECOVERY_HEALTH_PATH, { timeoutMs: REMOTE_RECOVERY_PROBE_TIMEOUT_MS })
      healthy = true
    } catch {
      healthy = false
    }

    // A park, removal or quit while the request was in flight owns the outcome, not this answer.
    if (this.#loops.get(key) !== loop) {
      return
    }

    if (healthy) {
      this.#loops.delete(key)
      this.#deps.log?.(`[recovery] ${key}: ${REMOTE_RECOVERY_HEALTH_PATH} answered; asking the renderer to redial`)
      this.#deps.recovered(loop.connection)

      return
    }

    loop.failures += 1
    this.#schedule(key, loop)
  }
}
