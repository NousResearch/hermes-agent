/**
 * Dial policy for pooled remote dispatch probes (`ensureHealthyPooledRemoteBackendForDispatch`).
 *
 * Opening many profiles on one cloud connection probes each pooled descriptor
 * (10s /api/health, then a 10s confirmation). On an overloaded agent that is a
 * stampede: 50 parallel 20s probes plus reconnects. Timeouts cool down so later
 * dispatches skip the probe; operators can skip a connection id or turn probes off.
 *
 *   HERMES_DESKTOP_POOLED_DISPATCH_PROBE=0
 *   HERMES_DESKTOP_SKIP_POOLED_DISPATCH_CONNECTIONS=hermes
 *   HERMES_DESKTOP_POOLED_DISPATCH_FAIL_COOLDOWN_MS (default 30000)
 *   HERMES_DESKTOP_POOLED_DISPATCH_FAIL_COOLDOWN_CAP_MS (default 300000)
 */

export const DEFAULT_POOLED_DISPATCH_FAIL_COOLDOWN_MS = 30_000
export const DEFAULT_POOLED_DISPATCH_FAIL_COOLDOWN_CAP_MS = 300_000

const OFF = new Set(['0', 'false', 'off', 'no'])

export function envFlagOff(value: string | undefined): boolean {
  return OFF.has((value ?? '').trim().toLowerCase())
}

export function pooledDispatchProbeEnabled(env: NodeJS.Dict<string> = process.env): boolean {
  return !envFlagOff(env.HERMES_DESKTOP_POOLED_DISPATCH_PROBE)
}

export function skippedPooledDispatchConnectionIds(env: NodeJS.Dict<string> = process.env): Set<string> {
  const raw = env.HERMES_DESKTOP_SKIP_POOLED_DISPATCH_CONNECTIONS ?? ''

  return new Set(
    raw
      .split(',')
      .map(part => part.trim())
      .filter(Boolean)
  )
}

/** `conn:hermes::atlas` → `hermes`; other keys are used as-is. */
export function pooledDispatchConnectionId(scopeKey: string): string {
  const match = /^conn:([^:]+)::/.exec(scopeKey)

  return match ? match[1] : scopeKey
}

function envMs(env: NodeJS.Dict<string>, key: string, fallback: number, min = 0): number {
  const parsed = Number(env[key])

  if (Number.isFinite(parsed) && parsed >= min) {
    return Math.round(parsed)
  }

  return fallback
}

export function pooledDispatchFailCooldownMs(
  failCount: number,
  env: NodeJS.Dict<string> = process.env
): number {
  if (failCount <= 0) {
    return 0
  }

  const start = envMs(env, 'HERMES_DESKTOP_POOLED_DISPATCH_FAIL_COOLDOWN_MS', DEFAULT_POOLED_DISPATCH_FAIL_COOLDOWN_MS)

  const cap = envMs(
    env,
    'HERMES_DESKTOP_POOLED_DISPATCH_FAIL_COOLDOWN_CAP_MS',
    DEFAULT_POOLED_DISPATCH_FAIL_COOLDOWN_CAP_MS,
    1
  )

  return Math.min(cap, start * 2 ** (failCount - 1))
}

export function isDispatchProbeTimeout(error: unknown): boolean {
  const code = (error as { code?: unknown } | null)?.code

  if (code === 'ETIMEDOUT' || code === 'ABORT_ERR') {
    return true
  }

  const message = error instanceof Error ? error.message : String(error ?? '')

  return /timed out connecting/i.test(message)
}

export type PooledDispatchSkipReason = 'disabled' | 'skipped-id' | 'cooldown'

export class PooledDispatchProbeGuard {
  readonly #fails = new Map<string, number>()
  readonly #coolUntil = new Map<string, number>()

  constructor(
    private readonly env: NodeJS.Dict<string> = process.env,
    private readonly now: () => number = Date.now
  ) {}

  skipReason(scopeKey: string): PooledDispatchSkipReason | null {
    if (!pooledDispatchProbeEnabled(this.env)) {
      return 'disabled'
    }

    const connectionId = pooledDispatchConnectionId(scopeKey)

    if (skippedPooledDispatchConnectionIds(this.env).has(connectionId)) {
      return 'skipped-id'
    }

    if (this.now() < (this.#coolUntil.get(scopeKey) ?? 0)) {
      return 'cooldown'
    }

    return null
  }

  recordFailure(scopeKey: string): number {
    const next = (this.#fails.get(scopeKey) ?? 0) + 1
    this.#fails.set(scopeKey, next)
    const cool = pooledDispatchFailCooldownMs(next, this.env)
    this.#coolUntil.set(scopeKey, this.now() + cool)

    return cool
  }

  recordSuccess(scopeKey: string): void {
    this.#fails.delete(scopeKey)
    this.#coolUntil.delete(scopeKey)
  }

  /** @internal */
  resetForTests(): void {
    this.#fails.clear()
    this.#coolUntil.clear()
  }
}

export const pooledDispatchProbeGuard = new PooledDispatchProbeGuard()
