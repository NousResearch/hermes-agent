import { isGatewayReauthRequired } from '@hermes/shared'

import { getSession } from '@/hermes'
import { isMessagingSource, normalizeSessionSource } from '@/lib/session-source'
import { $activeGatewayProfile, $profiles, normalizeProfileKey } from '@/store/profile'
import { allProjectTreeSessions } from '@/store/project-tree'
import {
  $cronSessions,
  $messagingSessions,
  $sessions,
  sessionMatchesStoredId,
  setCronSessions,
  setMessagingSessions,
  setSessions,
  setUnlistedSessionOwnerRows
} from '@/store/session'
import {
  $removedSessionIds,
  captureSessionTombstoneGenerations,
  type SessionTombstoneGenerationSnapshot,
  tombstoneLifecycleChanged
} from '@/store/session-removal'
import type { SessionProfileRoute } from '@/store/session-request-router'
import type { SessionInfo } from '@/types/hermes'

export type ListedSessionSlice = 'cron' | 'messaging' | 'sessions'

export type StoredSessionProbe =
  | { status: 'found'; session: SessionInfo }
  | { status: 'reauth'; error: unknown }
  | { status: 'gone' | 'inconclusive' }

/** The gateway refused this chat's sign-in: the dial's own verdict, or a history read's 401, whose HTTP
 *  status and JSON Electron's IPC transport keeps in the error message. */
export function isHistorySessionRejection(error: unknown): boolean {
  if (isGatewayReauthRequired(error)) {
    return true
  }

  if (!(error instanceof Error)) {
    return false
  }

  const body = /^(?:Error invoking remote method 'hermes:api': Error: )?401:\s*(\{[\s\S]*\})$/.exec(error.message)?.[1]

  if (!body) {
    return false
  }

  try {
    const refusal = JSON.parse(body)

    return (
      (refusal.error === 'unauthenticated' || refusal.error === 'session_expired') &&
      typeof refusal.reason === 'string' &&
      refusal.reason.length > 0
    )
  } catch {
    return false
  }
}

export function listedSliceTarget(session: SessionInfo): ListedSessionSlice {
  return isMessagingSource(session.source)
    ? 'messaging'
    : normalizeSessionSource(session.source) === 'cron'
      ? 'cron'
      : 'sessions'
}

function upsertResolvedSession(
  session: SessionInfo,
  storedSessionId: string,
  tombstoneGenerationsAtRequestStart: SessionTombstoneGenerationSnapshot
) {
  if (session.is_internal_child) {
    return
  }

  const removed = $removedSessionIds.get()
  const identities = [storedSessionId, session.id, session._lineage_root_id]

  // A stale response must not undo the optimistic eviction while the mutation's
  // tombstone is active, after the tombstone was already present at request
  // start, or after an add -> remove ABA cycle made membership look unchanged
  // (#85163). Check every identity lineage-aware lookups use.
  if (
    session.archived ||
    identities.some(id => (id ? removed.has(id) : false)) ||
    tombstoneLifecycleChanged(tombstoneGenerationsAtRequestStart, identities)
  ) {
    return
  }

  const lineage = session._lineage_root_id ?? session.id

  // A hidden row (canonical Bot Chat, room plumbing) is unlisted by design:
  // inserting it into $sessions paints a sidebar row until the next refresh,
  // and the keep-list then holds it there (#113273). Park it on the off-list
  // owner atom the draft stubs ride.
  if (session.hidden) {
    setUnlistedSessionOwnerRows(prev => [
      session,
      ...prev.filter(existing => (existing._lineage_root_id ?? existing.id) !== lineage)
    ])

    return
  }

  const prepend = (prev: SessionInfo[]) => [
    session,
    ...prev.filter(existing => {
      if (sessionMatchesStoredId(existing, storedSessionId)) {
        return false
      }

      return (existing._lineage_root_id ?? existing.id) !== lineage
    })
  ]

  // A resolve can observe a source move (cross-room /resume rewrites the row to
  // source='matrix', #113827): the row belongs to its current slice, and the
  // stale copy in every other slice must go or the session shows twice.
  const evict = (prev: SessionInfo[]) =>
    prev.some(existing => sessionMatchesStoredId(existing, storedSessionId))
      ? prev.filter(existing => !sessionMatchesStoredId(existing, storedSessionId))
      : prev

  const target = listedSliceTarget(session)

  setSessions(target === 'sessions' ? prepend : evict)
  setMessagingSessions(target === 'messaging' ? prepend : evict)
  setCronSessions(target === 'cron' ? prepend : evict)
}

// The best cached row for a stored id, across every list that can hold one.
// "Best" means self-describing: the same conversation can appear both as an
// ownerless legacy Recents copy (#67603) and as a profile-stamped project-tree
// row, and picking the ownerless one throws away routing information.
export function cachedSessionRow(storedSessionId: string): SessionInfo | undefined {
  const candidates = [
    ...$sessions.get(),
    ...$cronSessions.get(),
    ...$messagingSessions.get(),
    ...allProjectTreeSessions()
  ].filter(session => sessionMatchesStoredId(session, storedSessionId))

  return (
    candidates.find(session => session.connection_id?.trim()) ??
    candidates.find(session => session.profile?.trim()) ??
    candidates[0]
  )
}

function isExplicitSession404(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')

  return /\b404\b/.test(message) && /session not found/i.test(message)
}

async function probeExplicitOwner(
  storedSessionId: string,
  ownerRoute: SessionProfileRoute,
  cached: SessionInfo | undefined,
  tombstoneGenerationsAtRequestStart: SessionTombstoneGenerationSnapshot
): Promise<StoredSessionProbe> {
  const scope = {
    connectionId: ownerRoute.connectionId,
    profile: ownerRoute.targetProfile || ownerRoute.profile
  }

  const cachedOwnerMatches =
    cached &&
    cached.connection_id === ownerRoute.connectionId &&
    (!cached.profile || normalizeProfileKey(cached.profile) === normalizeProfileKey(ownerRoute.profile))

  if (cached && cachedOwnerMatches) {
    return { status: 'found', session: cached }
  }

  try {
    const session = await getSession(storedSessionId, scope)
    session.profile = normalizeProfileKey(ownerRoute.profile)
    session.connection_id = ownerRoute.connectionId
    upsertResolvedSession(session, storedSessionId, tombstoneGenerationsAtRequestStart)

    return { status: 'found', session }
  } catch (error) {
    if (isHistorySessionRejection(error)) {
      return { error, status: 'reauth' }
    }

    // An explicit owner is fail-closed. Probing the ambient or another
    // profile would turn a stale route into a cross-connection open.
    return { status: isExplicitSession404(error) ? 'gone' : 'inconclusive' }
  }
}

async function probeRemainingProfiles(
  storedSessionId: string,
  activeKey: string,
  tombstoneGenerationsAtRequestStart: SessionTombstoneGenerationSnapshot,
  initial: { allGone: boolean; reauthError: unknown }
): Promise<StoredSessionProbe> {
  let { allGone, reauthError } = initial
  const otherProfiles = $profiles
    .get()
    .map(profile => normalizeProfileKey(profile.name))
    .filter(key => key !== activeKey)

  for (const profile of otherProfiles) {
    try {
      const session = await getSession(storedSessionId, profile)
      session.profile = profile
      upsertResolvedSession(session, storedSessionId, tombstoneGenerationsAtRequestStart)

      return { status: 'found', session }
    } catch (error) {
      if (isHistorySessionRejection(error)) {
        reauthError ??= error
      }

      allGone &&= isExplicitSession404(error)
    }
  }

  if (reauthError) {
    return { error: reauthError, status: 'reauth' }
  }

  return { status: allGone && $profiles.get().length > 0 ? 'gone' : 'inconclusive' }
}

export async function resolveStoredSession(
  storedSessionId: string,
  ownerRoute?: SessionProfileRoute
): Promise<SessionInfo | undefined> {
  const result = await probeStoredSession(storedSessionId, ownerRoute)

  return result.status === 'found' ? result.session : undefined
}

/** `resolveStoredSession` with the ladder's evidence kept: `gone` only when
 *  every rung answered an explicit session 404 (a 5xx, a network failure or a
 *  bare 404 from a proxy is `inconclusive`), `reauth` when no profile owned
 *  the row and a probed gateway refused authentication, and — without an owner
 *  — `gone` only once the profile inventory is known (#125678). */
export async function probeStoredSession(
  storedSessionId: string,
  ownerRoute?: SessionProfileRoute
): Promise<StoredSessionProbe> {
  const tombstoneGenerationsAtRequestStart = captureSessionTombstoneGenerations()
  const cached = cachedSessionRow(storedSessionId)

  if (ownerRoute) {
    return probeExplicitOwner(storedSessionId, ownerRoute, cached, tombstoneGenerationsAtRequestStart)
  }

  const multiProfile = $profiles.get().length > 1

  if (cached && (cached.profile?.trim() || !multiProfile)) {
    return { status: 'found', session: cached }
  }

  const activeKey = normalizeProfileKey($activeGatewayProfile.get())
  let reauthError: unknown = null
  let allGone = true

  try {
    const session = await getSession(storedSessionId, activeKey)
    // Backfill the active profile so cachedSessionRow does not re-probe next time.
    session.profile ||= activeKey
    upsertResolvedSession(session, storedSessionId, tombstoneGenerationsAtRequestStart)

    return { status: 'found', session }
  } catch (error) {
    if (isHistorySessionRejection(error)) {
      reauthError = error
    }

    allGone &&= isExplicitSession404(error)
  }

  return probeRemainingProfiles(storedSessionId, activeKey, tombstoneGenerationsAtRequestStart, {
    allGone,
    reauthError
  })
}
