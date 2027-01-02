import { GatewayTransportError, requestTimedOutText } from './gateway-failure.js'

/**
 * Liveness-probe force-close policy for the primary gateway socket (#95327).
 *
 * Why this exists
 * ───────────────
 * Every window-lifecycle recovery signal (power resume, network online,
 * focus, visibility) nudges `reconnectNow()`. When the socket still reports
 * open, that path probes liveness with a short-bounded ping and FORCE-CLOSES
 * the socket when the ping times out — "a half-open TCP connection must not
 * swallow the user's next submit".
 *
 * A ping timeout proves a dead TRANSPORT, but it also fires for a live,
 * BUSY backend: a long silent tool call (a quiet build, an OCR worker, a
 * large download) starves the gateway's event loop past the 5s probe budget
 * (#74874's GIL-stall family, amplified on Windows by AV/filter-driver
 * latency). Tearing down the renderer↔backend WebSocket at that moment is a
 * false kill: the gateway sees its client vanish mid-turn, the
 * `ws_orphan_reap` grace expires, and the running turn is interrupted into a
 * bare "Operation interrupted." placeholder — the exact #95327 report.
 *
 * Policy
 * ──────
 * While ANY session still reports working (`$workingSessionIds`), backend
 * silence is EXPECTED, so a probe timeout is inconclusive rather than proof
 * of death. The first such timeout is deferred: keep the socket and schedule
 * one bounded re-probe instead. Only when the failure STREAK reaches
 * `LIVENESS_PROBE_FAILURE_STREAK` (the re-probe also went unanswered — or no
 * turn is in flight at all) do we treat the socket as genuinely dead and let
 * the normal close→backoff→redial machinery take over. Worst case this adds
 * one re-probe interval to genuine-dead detection; it removes the mid-turn
 * teardown entirely for busy-but-healthy backends.
 *
 * That budget only ever judges a SOCKET: `probeGatewayLiveness` reports a failure only when the gateway
 * answers elsewhere and this socket does not. A gateway that answers nobody (a long stall, a busy host)
 * keeps its socket and its pending requests for as long as it takes.
 *
 * Pure and Electron-free so the streak boundaries are assertable directly
 * (mirroring gateway-liveness usage in use-gateway-boot).
 *
 * Two families consume it: the desktop window-lifecycle probes above, and the
 * shared channel's stall probe (json-rpc-channel.ts) — a request the user is
 * waiting on with one heartbeat interval of total silence gets this same
 * probe/defer/close judgement instead of waiting out the 45 s heartbeat
 * deadline (#165247). Same policy, same streak, one rule for every client
 * (desktop and web); the caller supplies the in-flight-work signal it can see.
 */

/** Ping budget for a liveness probe (primary and secondary sockets share it). */
export const LIVENESS_PROBE_TIMEOUT_MS = 5_000

/**
 * The probe's RPC. The backend's socket reader answers `gateway.ping` itself, while any other method
 * waits behind the connection's serial control lane: probing with `ping` timed out behind a slow RPC
 * (compression, a large resume) and closed a healthy socket (#145737). A backend older than the
 * heartbeat answers -32601, which every probe site already treats as alive.
 */
const LIVENESS_PROBE_METHOD = 'gateway.ping'

/** One fresh request to the gateway behind a socket; a gateway that says nothing for this long is silent. */
export const FRESH_ANSWER_TIMEOUT_MS = 10_000

/** The ping's head start: a healthy socket answers in it, and nothing else is asked. */
const PING_HEAD_START_MS = 500

/** How long the old socket may stay silent after the gateway answered a fresh request, and again after
 *  it answered a second one. With the head start this stays under LIVENESS_PROBE_TIMEOUT_MS, so proving
 *  a dead socket is not slower than the bare ping was. */
export const SILENCE_AFTER_ANSWER_MS = 3_000
export const SILENCE_AFTER_SECOND_ANSWER_MS = 1_000

/**
 * Ask the gateway behind a socket something on a NEW connection. Resolves true for any answer (a refusal,
 * a proxy's error page and "nothing listens there" included: a redial then does no harm), false when
 * nothing came back. `reachable` is a bare request; `session` opens what a redial would open, which also
 * goes through a relay to the gateway behind it.
 */
export type FreshAnswer = (step: 'reachable' | 'session', signal: AbortSignal) => Promise<boolean>

export interface LivenessTarget {
  request: (method: string, params: Record<string, unknown>, timeoutMs: number) => Promise<unknown>
  /** Absent: a bare ping timeout is the verdict (a client that cannot ask twice). */
  freshAnswer?: FreshAnswer
  /** The gateway itself stopped answering (true), or the check that said so ended (false). */
  onSilence?: (silent: boolean) => void
  /** Ms since the last inbound frame of any kind. */
  readonly silenceMs?: number
}

const runningProbes = new WeakMap<object, Promise<unknown>>()

/**
 * Probe `gateway`'s socket. Resolves when the backend answers on it, rejects when the SOCKET is dead.
 *
 * Silence alone does not say which of the two is stuck, and hanging up on a stuck gateway only loses the
 * requests it was about to answer. So a socket is dead only when the gateway answers a fresh request and
 * the old socket still says nothing. While the gateway answers nobody the probe stays pending, asking
 * again; it ends with an answer, a verdict, or the socket's own close. Callers share one probe per socket.
 */
export function probeGatewayLiveness(gateway: LivenessTarget): Promise<unknown> {
  if (!gateway.freshAnswer) {
    return gateway.request(LIVENESS_PROBE_METHOD, {}, LIVENESS_PROBE_TIMEOUT_MS)
  }

  const running = runningProbes.get(gateway)

  if (running) {
    return running
  }

  const probe = proveSocketDead(gateway, gateway.freshAnswer.bind(gateway)).finally(() => runningProbes.delete(gateway))
  runningProbes.set(gateway, probe)

  return probe
}

async function proveSocketDead(gateway: LivenessTarget, freshAnswer: FreshAnswer): Promise<unknown> {
  // No timeout of its own: a stuck gateway answers this very ping when it resumes, and the socket's
  // close rejects it.
  const ping = gateway.request(LIVENESS_PROBE_METHOD, {}, 0)
  const ended = new AbortController()

  const pause = (ms: number) =>
    new Promise<void>(resolve => {
      const timer = setTimeout(resolve, ms)
      ended.signal.addEventListener('abort', () => (clearTimeout(timer), resolve()), { once: true })
    })

  const answers = async (step: 'reachable' | 'session') => {
    const attempt = new AbortController()
    const stop = () => attempt.abort()
    ended.signal.addEventListener('abort', stop, { once: true })

    try {
      return await Promise.race([freshAnswer(step, attempt.signal), pause(FRESH_ANSWER_TIMEOUT_MS).then(() => false)])
    } finally {
      ended.signal.removeEventListener('abort', stop)
      stop()
    }
  }

  const socketIsDead = async (): Promise<unknown> => {
    let silent = false
    await pause(PING_HEAD_START_MS)

    while (!ended.signal.aborted) {
      const startedAt = Date.now()

      if (await answers('reachable')) {
        const answeredAt = Date.now()
        await pause(SILENCE_AFTER_ANSWER_MS)

        // The gateway may have got stuck again right after that answer: only a second one says it was
        // free to read this socket all along.
        if (!ended.signal.aborted && (await answers('session'))) {
          await pause(SILENCE_AFTER_SECOND_ANSWER_MS)

          // Any frame counts: a reader parked behind this client's own requests cannot answer a ping,
          // while the replies it is working through still arrive.
          if ((gateway.silenceMs ?? Infinity) < Date.now() - answeredAt) {
            return undefined
          }

          throw new GatewayTransportError('no_reply', requestTimedOutText(5, LIVENESS_PROBE_METHOD))
        }
      }

      if (!ended.signal.aborted) {
        if (!silent) {
          silent = true
          gateway.onSilence?.(true)
        }

        // Bounds the rate when an attempt ends early without an answer (a relay's "gateway unavailable").
        await pause(FRESH_ANSWER_TIMEOUT_MS - (Date.now() - startedAt))
      }
    }

    return undefined
  }

  try {
    return await Promise.race([ping, socketIsDead()])
  } finally {
    ended.abort()
    ping.catch(() => undefined)
    gateway.onSilence?.(false)
  }
}

/** Consecutive unanswered probes tolerated while work is in flight. */
export const LIVENESS_PROBE_FAILURE_STREAK = 2

/** How long after a deferred probe we try again (bounded, coalesced). */
export const LIVENESS_REPROBE_DELAY_MS = 3_000

export interface LivenessForceCloseInput {
  /**
   * How many sessions currently report working (mid-turn). Zero means no
   * turn is riding this socket, so silence has no innocent explanation.
   */
  workingSessionCount: number
  /**
   * Length of the CURRENT unanswered-probe streak, INCLUDING the failure
   * being decided (first failure = 1).
   */
  consecutiveFailures: number
}

export type LivenessForceCloseReason = 'in-flight-work-deferred' | 'failure-streak-exhausted' | 'no-in-flight-work'

export interface LivenessForceCloseDecision {
  close: boolean
  reason: LivenessForceCloseReason
}

/**
 * Decide whether one liveness-probe failure should force the socket down.
 *
 * - No work in flight            → close immediately (unchanged legacy shape:
 *                                  a dead idle socket buys nothing by waiting).
 * - Work in flight, streak < max → keep the socket; the caller schedules a
 *                                  bounded re-probe ('in-flight-work-deferred').
 * - Work in flight, streak ≥ max → close anyway ('failure-streak-exhausted'):
 *                                  a persistently unresponsive socket must
 *                                  still be rebuilt, never trusted forever.
 */
export function decideLivenessForceClose(input: LivenessForceCloseInput): LivenessForceCloseDecision {
  const workingSessionCount = Math.max(0, Math.floor(input.workingSessionCount))
  const consecutiveFailures = Math.max(1, Math.floor(input.consecutiveFailures))

  if (workingSessionCount > 0 && consecutiveFailures < LIVENESS_PROBE_FAILURE_STREAK) {
    return { close: false, reason: 'in-flight-work-deferred' }
  }

  return workingSessionCount > 0
    ? { close: true, reason: 'failure-streak-exhausted' }
    : { close: true, reason: 'no-in-flight-work' }
}
