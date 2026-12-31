/** Computes per-slice delta-refresh coverage metadata (`excludedProfiles`,
 *  owner-qualified `excludedSessionKeys` for carried-forward rows, and
 *  `coveredSessionKeys` for primary `profile: 'all'` error remote overrides)
 *  plus owner-scoped error filtering and uncovered-connection carry-forward
 *  so `use-session-list-actions.ts` stays focused on list fetching and paging. */
import type { SessionInfo } from '@/hermes'
import { latestCoveredRows } from '@/store/covered-session-rows'
import {
  deltaSessionExclusionKey,
  type DeltaWriteTarget,
  recordDeltaRefreshCommit
} from '@/store/delta-refresh-watermarks'
import { ALL_PROFILES } from '@/store/profile'
import { carryForwardFailedProfileSessions } from '@/store/session-failed-profiles'
import {
  $removedSessionIds,
  sessionRemovalIntersected,
  type SessionTombstoneGenerationSnapshot,
  tombstoneRowIds
} from '@/store/session-removal'
import { confirmUnreadWrites } from '@/store/session-unread-remote'
import type { PaginatedSessions } from '@/types/hermes'

interface ScopedProfileScanError {
  connection_id?: string
  error?: string
  profile?: string
}

interface ReconcileCoveredSlicePageParams {
  defaultOwner: null | string
  errors?: null | ScopedProfileScanError[]
  incoming: SessionInfo[]
  partialConnections?: PaginatedSessions['partial_connections']
  previous: SessionInfo[]
  previousOnScreen?: SessionInfo[]
  slice?: 'cron' | 'messaging' | 'recents'
  uncoveredConnections?: readonly string[]
}

const sessionRecency = (session: SessionInfo): number => Math.max(session.last_active || 0, session.started_at || 0)

const sessionOwner = (session: SessionInfo): string => (session.connection_id ?? '').trim() || 'local'

/** Keep only errors belonging to `primaryConnectionId` (or untagged errors,
 *  which come from the primary gateway) for profile-name-only stores like
 *  `$sessionProfilesFailed` and `profiles_truncated` / `profiles_usage`. */
export function ownerScopedProfileErrors<T extends ScopedProfileScanError>(
  errors: T[] | null | undefined,
  primaryConnectionId: null | string
): T[] | undefined {
  if (!errors?.length) {
    return undefined
  }

  const owner = (primaryConnectionId ?? '').trim() || 'local'
  const scoped = errors.filter(error => ((error.connection_id ?? '').trim() || owner) === owner)

  return scoped.length > 0 ? scoped : undefined
}

function carryForwardOwnedProfileErrors(
  previous: SessionInfo[],
  incoming: SessionInfo[],
  errors: ScopedProfileScanError[] | null | undefined,
  defaultOwner: null | string
): SessionInfo[] {
  if (!errors?.length || previous.length === 0) {
    return incoming
  }

  const fallbackOwner = (defaultOwner ?? '').trim() || 'local'
  const byOwner = new Map<string, ScopedProfileScanError[]>()

  for (const error of errors) {
    const owner = (error.connection_id ?? '').trim() || fallbackOwner
    const group = byOwner.get(owner)

    if (group) {
      group.push(error)
    } else {
      byOwner.set(owner, [error])
    }
  }

  let next = incoming

  for (const [owner, ownerErrors] of byOwner) {
    const ownedPrevious = previous.filter(session => sessionOwner(session) === owner)
    const ownedIncoming = next.filter(session => sessionOwner(session) === owner)
    const otherIncoming = next.filter(session => sessionOwner(session) !== owner)
    const carriedOwner = carryForwardFailedProfileSessions(ownedPrevious, ownedIncoming, ownerErrors)

    if (carriedOwner !== ownedIncoming) {
      next = [...otherIncoming, ...carriedOwner].sort((a, b) => sessionRecency(b) - sessionRecency(a))
    }
  }

  return next
}

/** Whether the answer covers this row's gateway but did not read its profile. */
function inUnreadProfile(session: SessionInfo, partial: PaginatedSessions['partial_connections']): boolean {
  const reads = partial?.[(session.connection_id ?? '').trim()]
  const profile = (session.profile ?? '').trim() || 'default'

  return reads ? (reads.unread?.includes(profile) ?? !reads.read?.includes(profile)) : false
}

/** Carry forward the rows no read replaced (`unread`) using connection-scoped identity
 *  (`connection_id + profile + id`) so a healthy copy on another gateway with
 *  the same profile and session id never suppresses an offline gateway's copy. */
function carryForwardUnreadRows(
  previous: SessionInfo[],
  incoming: SessionInfo[],
  unread: (session: SessionInfo) => boolean
): SessionInfo[] {
  const keyOf = (session: SessionInfo): string =>
    `${sessionOwner(session)}\0${(session.profile ?? '').trim() || 'default'}\0${session.id}`
  const incomingKeys = new Set(incoming.map(keyOf))
  const carried: SessionInfo[] = []

  for (const session of previous) {
    if (session.hidden || !unread(session) || incomingKeys.has(keyOf(session))) {
      continue
    }

    incomingKeys.add(keyOf(session))
    carried.push(session)
  }

  if (carried.length === 0) {
    return incoming
  }

  return [...incoming, ...carried].sort((a, b) => sessionRecency(b) - sessionRecency(a))
}

/** Reconcile one fetched slice against partial per-profile scan errors and
 *  uncovered gateways or profiles. Applies partial per-profile carry-forward first so
 *  `latestCoveredRows` remembers the complete covered page per gateway. */
export function reconcileCoveredSlicePage(params: ReconcileCoveredSlicePageParams): SessionInfo[] {
  const onScreen = params.previousOnScreen ?? params.previous
  const carriedPage = carryForwardUnreadRows(
    onScreen,
    carryForwardOwnedProfileErrors(params.previous, params.incoming, params.errors, params.defaultOwner),
    session => inUnreadProfile(session, params.partialConnections)
  )
  const coveredPrevious = params.slice
    ? latestCoveredRows(params.slice, onScreen, carriedPage, params.uncoveredConnections)
    : onScreen

  // By the row's own tag: an unread This device is not the untagged remote primary this answer read.
  const uncovered = new Set(params.uncoveredConnections)

  return carryForwardUnreadRows(coveredPrevious, carriedPage, session =>
    uncovered.has((session.connection_id ?? '').trim())
  )
}

/** Exact survivor rows kept from `previous` (never rows present in `fetched`,
 *  even when mergeSessionPage preserves a previous connection_id on an untagged fetch). */
export function carriedRowsFromPrevious(
  previous: readonly SessionInfo[],
  fetched: readonly SessionInfo[] | undefined,
  reconciled: readonly SessionInfo[]
): SessionInfo[] {
  const previousRows = new Set(previous)
  const fetchedRows = new Set(fetched ?? [])

  return reconciled.filter(row => previousRows.has(row) && !fetchedRows.has(row))
}

// Drop rows the user just deleted/archived: ANY list fetch (full refresh,
// "Load more" paging, a per-platform messaging page, the cron slice) can race
// an in-flight delete RPC, and the backend page still carries the doomed row
// until the DELETE commits — so it flashed back into the sidebar (#50928).
// Honoring the optimistic tombstone at every ingestion point keeps the removal
// stable; the tombstone self-clears once projects.tree confirms the delete,
// and a failed delete untombstones immediately, so nothing is filtered on the
// non-destructive paths. A tombstone matches the row on ANY id the
// conversation has answered to (tip, root, and every intermediate lineage
// segment) — armed on one name, it must still catch the same conversation
// returning under another (#123685).
export function dropTombstoned(sessions: SessionInfo[]): SessionInfo[] {
  const tombstones = $removedSessionIds.get()

  if (!tombstones.size) {
    return sessions
  }

  const tombstoned = (session: SessionInfo): boolean => tombstoneRowIds(session).some(id => tombstones.has(id))

  const kept = sessions.filter(session => !tombstoned(session))

  return kept.length === sessions.length ? sessions : kept
}

// A fetch whose page was READ before an archive/delete committed can land
// after the projects.tree prune has already dropped the tombstone (the tree is
// right to prune — the id is gone from its snapshot), so `dropTombstoned` has
// nothing left to honor and the stale row resurrected through the keep set
// (#123685). The tombstone's generation counter survives the prune: capture it
// at fetch start, and reject any row whose removal lifecycle moved toward
// removal underneath the request. A release edge (failed RPC, unarchive)
// re-admits the row as before.
export function dropRemovalRaced(
  sessions: SessionInfo[],
  snapshot: SessionTombstoneGenerationSnapshot
): SessionInfo[] {
  const raced = (session: SessionInfo): boolean =>
    tombstoneRowIds(session).some(id => sessionRemovalIntersected(snapshot, id))

  const kept = sessions.filter(session => !raced(session))

  return kept.length === sessions.length ? sessions : kept
}

export interface ListSliceRefreshCommitParams {
  carriedRows?: readonly SessionInfo[]
  connectionId: null | string
  errors?: unknown
  fetchedRows?: readonly SessionInfo[]
  sessionProfile: string
  startedAt: number
  uncoveredConnections?: readonly string[]
}

export function failedProfileNames(errors: unknown): string[] | undefined {
  if (!errors) {
    return undefined
  }

  if (Array.isArray(errors)) {
    const names: string[] = []

    for (const item of errors) {
      if (typeof item === 'string' && item) {
        names.push(item)
      } else if (item && typeof item === 'object' && typeof (item as { profile?: unknown }).profile === 'string') {
        const profile = (item as { profile: string }).profile

        if (profile) {
          names.push(profile)
        }
      }
    }

    return names.length > 0 ? names : undefined
  }

  return typeof errors === 'object' ? Object.keys(errors as Record<string, unknown>) : undefined
}

export function collectOwnerSessionKeys(
  row: SessionInfo,
  fallbackConnectionId: null | string,
  target: Set<string>
): void {
  const owner = { connectionId: row.connection_id ?? fallbackConnectionId, profile: row.profile }

  if (row.id) {
    target.add(deltaSessionExclusionKey(owner, row.id))
  }

  if (row._lineage_root_id) {
    target.add(deltaSessionExclusionKey(owner, row._lineage_root_id))
  }

  for (const id of row._lineage_ids ?? []) {
    if (id) {
      target.add(deltaSessionExclusionKey(owner, id))
    }
  }
}

/** Build owner-qualified exclusion keys for exact survivor rows preserved from
 *  `previous` during reconciliation (e.g. open-tile rows kept by `mergeSessionPage`
 *  or Load-more messaging rows kept by `reconcileMessagingRefresh`). */
export function sessionKeysForRows(
  rows: readonly SessionInfo[] | undefined,
  fallbackConnectionId: null | string
): string[] | undefined {
  if (!rows?.length) {
    return undefined
  }

  const keys = new Set<string>()

  for (const row of rows) {
    collectOwnerSessionKeys(row, fallbackConnectionId, keys)
  }

  return keys.size > 0 ? [...keys] : undefined
}

export function recordListSliceRefreshCommit(
  target: DeltaWriteTarget,
  params: ListSliceRefreshCommitParams
): void {
  confirmUnreadWrites(params.fetchedRows, params.startedAt)
  const isAll = params.sessionProfile === 'all' || params.sessionProfile === ALL_PROFILES
  const excludedProfiles = failedProfileNames(params.errors)
  // On a primary `profile: 'all'` scan error, per-profile remote overrides can still
  // return fresh untagged rows in the same unified response; pass their exact keys
  // so those returned rows stay fenced while carried primary rows stay eligible.
  // An unread This device shares its delta key with an untagged remote primary, whose returned rows were read.
  const coveredSessionKeys = excludedProfiles?.includes('all') || params.uncoveredConnections?.includes('local')
    ? sessionKeysForRows(params.fetchedRows, params.connectionId)
    : undefined
  recordDeltaRefreshCommit({
    connectionId: params.connectionId,
    coveredSessionKeys,
    excludedConnections: params.uncoveredConnections,
    excludedProfiles,
    excludedSessionKeys: sessionKeysForRows(params.carriedRows, params.connectionId),
    kind: isAll ? 'all' : 'owner',
    profile: params.sessionProfile,
    startedAt: params.startedAt,
    target
  })
}
