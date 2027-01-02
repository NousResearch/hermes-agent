import { errorMessageOf, GatewayReauthRequiredError, isGatewayReauthRequired } from '@hermes/shared'

/** Shared budget for any renderer await that rides out a primary backend
 * cold boot (initial getConnection(), the registry restore's descriptor
 * wait). Matches the main-process spawn budget
 * (DEFAULT_BACKEND_READY_TIMEOUT_MS in electron/backend-health.ts): a
 * healthy cold boot publishes well within this; anything longer means the
 * backend is not coming and the caller should fail instead of hanging.
 * Reconnect-class awaits against an already-spawned backend use the shorter
 * RECONNECT_ATTEMPT_TIMEOUT_MS below instead. */
// The same constant as DEFAULT_BACKEND_READY_TIMEOUT_MS in
// electron/backend-health.ts: the renderer must out-wait the main process
// cold-boot budget, or it flips to "not connected" and re-drives boot while
// main is still mid-wait (#63454).
export { BACKEND_BOOT_WAIT_TIMEOUT_MS } from '../../../shared/src/desktop-wait-budgets'

// desktop.getConnection() / getConnectionFor() / revalidateConnection() /
// resolveGatewayWsUrl() are IPC round-trips into the main process with no
// timeout of their own (#93454). A wedged main-process round-trip (e.g. a
// stuck revalidation after a liveness-probe trip) otherwise hangs an awaiting
// caller forever. Every caller of these bounds them with this shared budget.
export const RECONNECT_ATTEMPT_TIMEOUT_MS = 20_000

/** Added to the limit around a WebSocket URL of this computer's gateway: main waits 10 s, not 5 s, for a
 * busy one's ticket (electron/local-gateway.ts), and starting a hung one again after that still has to
 * fit (#170866). A remote gateway mints its own way and keeps its limit. */
export const localTicketWaitMs = (connection: { mode?: string }) => (connection.mode === 'local' ? 5_000 : 0)

/** Budget for each bounded step of a source switch (store/connections
 * selectConnection): the phase-1 open of the target, the OAuth REST probe and
 * the activation (ensureGatewayAgent) each get this whole budget, as does a
 * registry secondary's getConnectionFor in store/gateway. It is sized for the
 * worst of them, the cold dial of an SSH source. Local owner-route lookups also
 * take it: main may be bringing up a pooled conn:local backend. Plain profile
 * lookups retain the reconnect-class budget above.
 * Unlike the two above, the cold dial is not one IPC: it is the main process's
 * whole remote bring-up chain — one ssh connect (DEFAULT_CONNECT_TIMEOUT_MS
 * 15 s in electron/ssh-connection.ts), the sequential ssh execs that probe
 * platform, locate the runtime and read its version (DEFAULT_EXEC_TIMEOUT_MS
 * 20 s each), the spawned backend's ready sentinel and the port forward
 * (DEFAULT_FORWARD_TIMEOUT_MS 15 s). The budget was sized when the ready wait
 * was 45 s (sum ~135 s); electron/remote-lifecycle.ts DEFAULT_READY_TIMEOUT_MS
 * is now 120 s for busy hosts (#94642), so a worst-case busy-host boot can
 * outlast this step. A *healthy* SSH cold dial lands far inside it — measured
 * 37-64 s against a 2 GB VPS over Windows ssh (no mux: every stage is a fresh
 * ssh process plus a cold `serve` boot).
 *
 * Bounding that chain with RECONNECT_ATTEMPT_TIMEOUT_MS reported
 * "Could not connect to <source>" for switches that were still dialing, and
 * then connected anyway (withTimeout does not cancel the dial), which read as a
 * failure the user had to retry. The per-IPC budget still catches the #93454
 * class from inside the dial; this one only has to outlast a legitimate dial. */
export { CLOUD_WAKE_TIMEOUT_MS, SOURCE_SWITCH_DIAL_TIMEOUT_MS } from '../../../shared/src/desktop-wait-budgets'

/** Rejection raised by withTimeout. The bounded work is NOT cancelled — the
 * caller decides what a straggler that settles later means. */
export class TimeoutError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'TimeoutError'
  }
}

export function isTimeoutError(error: unknown): error is TimeoutError {
  return error instanceof TimeoutError
}

/** A gateway re-auth crosses preload as a plain object. Every connection lookup is bounded here, so
 * this is where it becomes an Error again (the history read does the same): callers print `error.message`. */
export function gatewayReauthAsError(error: unknown): unknown {
  return isGatewayReauthRequired(error) && !(error instanceof Error)
    ? new GatewayReauthRequiredError(errorMessageOf(error))
    : error
}

/** Settle with `promise`, or reject with a TimeoutError after `ms`.
 * `onTimeout` runs synchronously before the rejection is published so callers
 * can revoke ownership of work that would otherwise keep running unowned. If
 * that callback throws, its error becomes this promise's rejection. */
export function withTimeout<T>(
  promise: Promise<T>,
  ms: number,
  message: string,
  onTimeout?: (error: TimeoutError) => void
): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => {
      const error = new TimeoutError(message)

      try {
        onTimeout?.(error)
      } catch (onTimeoutError) {
        reject(onTimeoutError)

        return
      }

      reject(error)
    }, ms)

    Promise.resolve(promise).then(
      value => {
        clearTimeout(timer)
        resolve(value)
      },
      err => {
        clearTimeout(timer)
        reject(gatewayReauthAsError(err))
      }
    )
  })
}

/** Like `withTimeout`, but suspends the countdown while `isPaused()` is true.
 * Used for the initial backend boot wait so bounded main-process preflight
 * stages (such as `backend.default-plugins`) do not consume the renderer's
 * connect budget while they run; once the stage completes, the remaining budget
 * resumes so a subsequent hang still times out cleanly. */
export function withPausableTimeout<T>(
  promise: Promise<T>,
  ms: number,
  message: string,
  watchPause: (onChange: () => void) => () => void,
  isPaused: () => boolean,
  onTimeout?: (error: TimeoutError) => void,
  signal?: AbortSignal
): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason ?? new Error('Aborted'))

      return
    }

    let settled = false
    let remainingMs = ms
    let armedAt: number | null = null
    let timer: ReturnType<typeof setTimeout> | null = null
    let unsubscribe: () => void = () => undefined

    const onAbort = () => {
      if (settled) {
        return
      }

      settled = true
      cleanup()
      reject(signal?.reason ?? new Error('Aborted'))
    }

    const cleanup = () => {
      if (timer !== null) {
        clearTimeout(timer)
        timer = null
      }

      armedAt = null
      unsubscribe()
      signal?.removeEventListener('abort', onAbort)
    }

    const arm = () => {
      if (settled || timer !== null) {
        return
      }

      armedAt = Date.now()
      timer = setTimeout(
        () => {
          if (settled) {
            return
          }

          settled = true
          cleanup()
          const error = new TimeoutError(message)

          try {
            onTimeout?.(error)
          } catch (onTimeoutError) {
            reject(onTimeoutError)

            return
          }

          reject(error)
        },
        Math.max(1, remainingMs)
      )
    }

    const pause = () => {
      if (timer === null) {
        return
      }

      clearTimeout(timer)
      timer = null

      if (armedAt !== null) {
        remainingMs = Math.max(1, remainingMs - (Date.now() - armedAt))
        armedAt = null
      }
    }

    const sync = () => {
      if (settled) {
        return
      }

      if (isPaused()) {
        pause()
      } else {
        arm()
      }
    }

    signal?.addEventListener('abort', onAbort, { once: true })
    unsubscribe = watchPause(sync)
    sync()

    Promise.resolve(promise).then(
      value => {
        if (settled) {
          return
        }

        settled = true
        cleanup()
        resolve(value)
      },
      err => {
        if (settled) {
          return
        }

        settled = true
        cleanup()
        reject(gatewayReauthAsError(err))
      }
    )
  })
}
