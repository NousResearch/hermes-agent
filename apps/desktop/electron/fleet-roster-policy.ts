/**
 * Dial policy for Desktop's fleet roster (`hermes:agents:roster`).
 *
 * Enumerating every registered gateway on a short retry loop can knock over a
 * small/overloaded cloud agent (50-profile /api/profiles, then per-profile
 * pooled probes). Env knobs let an operator stop the hammer without removing
 * the connection:
 *
 *   HERMES_DESKTOP_FLEET_ROSTER=0              skip all roster dials
 *   HERMES_DESKTOP_SKIP_ROSTER_CONNECTIONS=id  comma-separated connection ids
 *   HERMES_DESKTOP_ROSTER_FAIL_COOLDOWN_MS     first cooldown after a timeout (default 30000)
 *   HERMES_DESKTOP_ROSTER_FAIL_COOLDOWN_CAP_MS cap (default 300000)
 */
export const DEFAULT_ROSTER_FAIL_COOLDOWN_MS = 30_000
export const DEFAULT_ROSTER_FAIL_COOLDOWN_CAP_MS = 300_000

const OFF = new Set(['0', 'false', 'off', 'no'])

export function envFlagOff(value: string | undefined): boolean {
  return OFF.has((value ?? '').trim().toLowerCase())
}

export function fleetRosterEnumerationEnabled(env: NodeJS.Dict<string> = process.env): boolean {
  return !envFlagOff(env.HERMES_DESKTOP_FLEET_ROSTER)
}

export function skippedRosterConnectionIds(env: NodeJS.Dict<string> = process.env): Set<string> {
  const raw = env.HERMES_DESKTOP_SKIP_ROSTER_CONNECTIONS ?? ''

  return new Set(
    raw
      .split(',')
      .map(part => part.trim())
      .filter(Boolean)
  )
}

function envMs(env: NodeJS.Dict<string>, key: string, fallback: number, min = 0): number {
  const parsed = Number(env[key])

  if (Number.isFinite(parsed) && parsed >= min) {
    return Math.round(parsed)
  }

  return fallback
}

export function rosterFailCooldownMs(
  failCount: number,
  env: NodeJS.Dict<string> = process.env
): number {
  if (failCount <= 0) {
    return 0
  }

  const start = envMs(env, 'HERMES_DESKTOP_ROSTER_FAIL_COOLDOWN_MS', DEFAULT_ROSTER_FAIL_COOLDOWN_MS)
  const cap = envMs(env, 'HERMES_DESKTOP_ROSTER_FAIL_COOLDOWN_CAP_MS', DEFAULT_ROSTER_FAIL_COOLDOWN_CAP_MS, 1)

  return Math.min(cap, start * 2 ** (failCount - 1))
}

export type RosterSkipReason = 'disabled' | 'skipped-id' | 'cooldown'

export class FleetRosterDialGuard {
  readonly #fails = new Map<string, number>()
  readonly #coolUntil = new Map<string, number>()

  constructor(
    private readonly env: NodeJS.Dict<string> = process.env,
    private readonly now: () => number = Date.now
  ) {}

  skipReason(connectionId: string): RosterSkipReason | null {
    if (!fleetRosterEnumerationEnabled(this.env)) {
      return 'disabled'
    }

    if (skippedRosterConnectionIds(this.env).has(connectionId)) {
      return 'skipped-id'
    }

    if (this.now() < (this.#coolUntil.get(connectionId) ?? 0)) {
      return 'cooldown'
    }

    return null
  }

  recordFailure(connectionId: string): number {
    const next = (this.#fails.get(connectionId) ?? 0) + 1
    this.#fails.set(connectionId, next)
    const cool = rosterFailCooldownMs(next, this.env)
    this.#coolUntil.set(connectionId, this.now() + cool)

    return cool
  }

  recordSuccess(connectionId: string): void {
    this.#fails.delete(connectionId)
    this.#coolUntil.delete(connectionId)
  }
}

export const rosterDialGuard = new FleetRosterDialGuard()
