/**
 * Per-source overload backoff and `/api/profiles` parsing for Desktop's fleet
 * roster (`hermes:agents:roster`).
 *
 * When an overloaded remote/cloud agent times out or returns 503/504, polling
 * it every 5s queues up dials against an already-wedged host (#162519). Rest
 * ONLY that remote source (never `local`, never sign-in-required errors, never
 * other healthy sources), deduplicate overlapping failures from the same
 * outage, cap the cooldown at 60s, and let explicit `{ force: true }` refreshes
 * or `evictConnectionCaches` bypass/clear it immediately.
 */

import { type RosterSourceCooldown, rosterSourceCooldowns } from './connection-caches'
import { profileMetadataFromApiProfiles, type RosterProfileMetadata } from './connection-registry-profile-metadata'

export const ROSTER_FAIL_COOLDOWN_MS = 15_000
export const ROSTER_FAIL_COOLDOWN_CAP_MS = 60_000

const TIMEOUT_ERROR_CODES = new Set([
  'ETIMEDOUT',
  'UND_ERR_BODY_TIMEOUT',
  'UND_ERR_CONNECT_TIMEOUT',
  'UND_ERR_HEADERS_TIMEOUT'
])

const OVERLOAD_MESSAGE_RE = /timed?\s*out|timeout|deadline|service unavailable|gateway timeout|\b(?:503|504)\b/i

export function rosterFailCooldownMs(failCount: number): number {
  if (failCount <= 0) {
    return 0
  }

  return Math.min(ROSTER_FAIL_COOLDOWN_CAP_MS, ROSTER_FAIL_COOLDOWN_MS * 2 ** (failCount - 1))
}

function readErrorStatus(error: unknown): number | undefined {
  if (!error || typeof error !== 'object') {
    return undefined
  }

  const record = error as { cause?: unknown; status?: unknown; statusCode?: unknown }
  const direct = Number(record.statusCode ?? record.status)

  if (Number.isFinite(direct) && direct > 0) {
    return direct
  }

  return record.cause ? readErrorStatus(record.cause) : undefined
}

function readErrorCode(error: unknown): string {
  if (!error || typeof error !== 'object') {
    return ''
  }

  const record = error as { cause?: unknown; code?: unknown }

  if (typeof record.code === 'string' && record.code) {
    return record.code
  }

  return record.cause ? readErrorCode(record.cause) : ''
}

function readErrorText(error: unknown): string {
  if (!error || typeof error !== 'object') {
    return String(error ?? '')
  }

  const record = error as { cause?: { message?: unknown }; message?: unknown; name?: unknown }

  return [record.name, record.message, record.cause?.message].filter(Boolean).join(' ')
}

/** True only for overload-class failures (timeouts, HTTP 503, HTTP 504),
 *  never for auth/sign-in prompts or local boot refusals. */
export function isRosterOverloadFailure(error: unknown, needsSignIn = false): boolean {
  if (needsSignIn) {
    return false
  }

  const status = readErrorStatus(error)

  if (status === 503 || status === 504) {
    return true
  }

  if (TIMEOUT_ERROR_CODES.has(readErrorCode(error))) {
    return true
  }

  const name = error && typeof error === 'object' ? String((error as { name?: unknown }).name || '') : ''

  if (name === 'TimeoutError' || name === 'AbortError') {
    return true
  }

  return OVERLOAD_MESSAGE_RE.test(readErrorText(error))
}

export class FleetRosterDialGuard {
  constructor(
    private readonly cooldowns: Map<string, RosterSourceCooldown> = rosterSourceCooldowns,
    private readonly now: () => number = Date.now
  ) {}

  /** Returns the cached original error while a remote source is resting, or
   *  `null` when the source should be dialed. Local sources and explicit
   *  `{ force: true }` refreshes always dial. */
  skipError(connectionId: string, sourceKind: string, options?: { force?: boolean }): null | string {
    if (options?.force || sourceKind === 'local') {
      return null
    }

    const entry = this.cooldowns.get(connectionId)

    if (entry && this.now() < entry.coolUntil) {
      return entry.error
    }

    return null
  }

  /** Record a failed dial. Only overload failures on remote sources start or
   *  extend a cooldown, and overlapping reads from the same outage count once. */
  recordFailure(
    connectionId: string,
    sourceKind: string,
    error: unknown,
    errorText: string,
    startedAt: number,
    needsSignIn = false
  ): number {
    if (sourceKind === 'local' || !isRosterOverloadFailure(error, needsSignIn)) {
      return 0
    }

    const at = this.now()
    const existing = this.cooldowns.get(connectionId)

    // Overlapping reads that started before the failure that opened the
    // current cooldown (or land while already resting) belong to the same
    // outage — count them once instead of multiplying the backoff.
    if (existing && (startedAt < existing.lastFailedAt || at < existing.coolUntil)) {
      existing.error = errorText

      return Math.max(0, existing.coolUntil - at)
    }

    const failCount = (existing?.failCount ?? 0) + 1
    const cool = rosterFailCooldownMs(failCount)

    this.cooldowns.set(connectionId, {
      coolUntil: at + cool,
      error: errorText,
      failCount,
      lastFailedAt: at
    })

    return cool
  }

  recordSuccess(connectionId: string): void {
    this.cooldowns.delete(connectionId)
  }
}

export const rosterDialGuard = new FleetRosterDialGuard()

export function parseApiProfilesResponse(body: unknown): {
  profileMetadata?: Record<string, RosterProfileMetadata>
  profiles: string[]
} {
  const rawProfiles =
    body && typeof body === 'object' && Array.isArray((body as { profiles?: unknown }).profiles)
      ? ((body as { profiles: unknown[] }).profiles as Array<{ name?: unknown }>)
      : null

  const profiles = rawProfiles ? rawProfiles.map(p => String(p?.name || '').trim()).filter(Boolean) : []
  const profileMetadata = rawProfiles ? profileMetadataFromApiProfiles(rawProfiles) : undefined

  // The root HERMES_HOME is an agent too; enumerations that omit it
  // (older backends list only named profiles) still get a default row.
  if (!profiles.includes('default')) {
    profiles.unshift('default')
  }

  return {
    profiles,
    ...(profileMetadata ? { profileMetadata } : {})
  }
}

export interface EnumeratedHttpRosterSource<TConnection> {
  connection: TConnection
  error?: string
  installId?: string
  needsSignIn?: boolean
  profileMetadata?: Record<string, RosterProfileMetadata>
  profiles: null | string[]
  sourceFailureDetail: string
}

/** Run one HTTP/cloud/local roster source enumeration with per-source overload
 *  cooldown protection, isolated from `main.ts` so the wiring is unit-tested. */
export async function enumerateHttpRosterSource<TConnection extends { id: string }>(params: {
  connection: TConnection
  dialAndFetch: () => Promise<{ body: unknown; installId?: string }>
  force?: boolean
  guard?: FleetRosterDialGuard
  needsSignIn: (error: unknown) => boolean
  now?: () => number
  redact: (text: string) => string
  sourceKind: string
}): Promise<EnumeratedHttpRosterSource<TConnection>> {
  const {
    connection,
    dialAndFetch,
    force,
    guard = rosterDialGuard,
    needsSignIn,
    now = Date.now,
    redact,
    sourceKind
  } = params
  const restingError = guard.skipError(connection.id, sourceKind, { force })

  if (restingError !== null) {
    return {
      connection,
      error: restingError,
      profiles: null,
      sourceFailureDetail: ''
    }
  }

  const startedAt = now()

  try {
    const { body, installId } = await dialAndFetch()
    const parsed = parseApiProfilesResponse(body)

    guard.recordSuccess(connection.id)

    return {
      connection,
      ...parsed,
      ...(installId ? { installId } : {}),
      sourceFailureDetail: ''
    }
  } catch (error: unknown) {
    const record =
      error && typeof error === 'object'
        ? (error as { cause?: { message?: unknown }; message?: unknown; statusCode?: unknown })
        : null
    const sourceFailureDetail = [record?.statusCode, record?.cause?.message].filter(Boolean).join(' | ')
    const errorText = redact(String(record?.message || error))
    const signIn = needsSignIn(error)

    guard.recordFailure(connection.id, sourceKind, error, errorText, startedAt, signIn)

    return {
      connection,
      error: errorText,
      needsSignIn: signIn,
      profiles: null,
      sourceFailureDetail
    }
  }
}
