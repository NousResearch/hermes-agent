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

import { rosterSourceCooldowns } from './connection-caches'
import { profileMetadataFromApiProfiles, type RosterProfileMetadata } from './connection-registry-profile-metadata'
import { profileNamesFromApi } from './ssh-profile-inventory'

export const ROSTER_FAIL_COOLDOWN_MS = 15_000
export const ROSTER_FAIL_COOLDOWN_CAP_MS = 60_000

const TIMEOUT_ERROR_CODES = new Set([
  'ETIMEDOUT',
  'ETIMEOUT',
  'UND_ERR_BODY_TIMEOUT',
  'UND_ERR_CONNECT_TIMEOUT',
  'UND_ERR_HEADERS_TIMEOUT'
])

const OVERLOAD_MESSAGE_RE = /\b(?:timed?\s*out|deadline exceeded|service unavailable)\b/i
const HTTP_STATUS_PREFIX = /^(?:HTTP )?(\d{3})\b/i

export function rosterFailCooldownMs(failCount: number): number {
  if (failCount <= 0) {
    return 0
  }

  return Math.min(ROSTER_FAIL_COOLDOWN_CAP_MS, ROSTER_FAIL_COOLDOWN_MS * 2 ** (failCount - 1))
}

interface RosterFailure {
  cause?: unknown
  code?: string
  message?: string
  name?: string
  status?: number
  statusCode?: number
}

/** Prefer HTTP and transport facts over copy: the OAuth ticket wrapper uses
 * the same "timed out or ..." message for both DNS errors and timeouts. */
export function isRosterOverloadFailure(error: unknown, needsSignIn = false): boolean {
  if (needsSignIn) {
    return false
  }

  let overload = false
  const seen = new Set<unknown>()

  let cause = error

  while (cause && !seen.has(cause)) {
    seen.add(cause)
    const failure: RosterFailure = typeof cause === 'object' ? cause : { message: String(cause) }
    const message = failure.message ?? ''
    const status = Number(failure.statusCode ?? failure.status ?? HTTP_STATUS_PREFIX.exec(message)?.[1])

    if (status > 0) {
      return status === 503 || status === 504
    }

    if (typeof failure.code === 'string') {
      return TIMEOUT_ERROR_CODES.has(failure.code)
    }

    overload ||= failure.name === 'TimeoutError' || OVERLOAD_MESSAGE_RE.test(message)
    cause = failure.cause
  }

  return overload
}

/** A remote read either replays a resting error or gets a completion callback.
 * Concurrent dials share one entry. Eviction or recovery detaches it, so a late
 * timeout cannot put a replacement machine or a recovered source back to sleep. */
function beginRosterDial(id: string, force: boolean, now: () => number): string | ((overload?: string) => void) {
  const entry = rosterSourceCooldowns.get(id) ?? { coolUntil: 0, failCount: 0, error: '' }
  const resting = now() < entry.coolUntil

  if (resting && !force) {
    return entry.error
  }

  rosterSourceCooldowns.set(id, entry)
  const failures = entry.failCount

  return overload => {
    if (rosterSourceCooldowns.get(id) !== entry) {
      return
    }

    if (overload === undefined) {
      // A sign-in prompt or other non-overload failure also ends the outage.
      rosterSourceCooldowns.delete(id)
    } else if (!resting && entry.failCount === failures) {
      // Only the first overlapping failure advances the backoff.
      entry.failCount += 1
      entry.coolUntil = now() + rosterFailCooldownMs(entry.failCount)
      entry.error = overload
    }
  }
}

export function parseApiProfilesResponse(body: unknown): {
  profileMetadata?: Record<string, RosterProfileMetadata>
  profiles: string[]
} {
  const rows = (body as { profiles?: unknown } | null)?.profiles

  return {
    profiles: profileNamesFromApi(body),
    ...(Array.isArray(rows) ? { profileMetadata: profileMetadataFromApiProfiles(rows) } : {})
  }
}

export interface EnumeratedHttpRosterSource<TConnection> {
  connection: TConnection
  error?: string
  installId?: string
  needsSignIn?: boolean
  profileMetadata?: Record<string, RosterProfileMetadata>
  profiles: null | string[]
  /** The source was not asked: `error` repeats the failure that started its cooldown. */
  resting?: true
  sourceFailureDetail: string
}

/** Run one HTTP/cloud/local roster source enumeration with per-source overload
 *  cooldown protection, isolated from `main.ts` so the wiring is unit-tested. */
export async function enumerateHttpRosterSource<TConnection extends { id: string }>(params: {
  connection: TConnection
  dialAndFetch: () => Promise<{ body: unknown; installId?: string }>
  force?: boolean
  needsSignIn: (error: unknown) => boolean
  now?: () => number
  redact: (text: string) => string
  sourceKind: string
}): Promise<EnumeratedHttpRosterSource<TConnection>> {
  const { connection, dialAndFetch, force = false, needsSignIn, now = Date.now, redact, sourceKind } = params
  const finish = sourceKind === 'local' ? undefined : beginRosterDial(connection.id, force, now)

  if (typeof finish === 'string') {
    return { connection, error: finish, profiles: null, resting: true, sourceFailureDetail: '' }
  }

  try {
    const { body, installId } = await dialAndFetch()
    const parsed = parseApiProfilesResponse(body)

    finish?.()

    return {
      connection,
      ...parsed,
      ...(installId ? { installId } : {}),
      sourceFailureDetail: ''
    }
  } catch (error: unknown) {
    const record = error as RosterFailure & { cause?: { message?: unknown } }
    const sourceFailureDetail = [record?.statusCode, record?.cause?.message].filter(Boolean).join(' | ')
    const errorText = redact(String(record?.message || error))
    const signIn = needsSignIn(error)

    finish?.(isRosterOverloadFailure(error, signIn) ? errorText : undefined)

    return {
      connection,
      error: errorText,
      needsSignIn: signIn,
      profiles: null,
      sourceFailureDetail
    }
  }
}
