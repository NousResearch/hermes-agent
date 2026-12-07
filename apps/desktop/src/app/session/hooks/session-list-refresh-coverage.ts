/** Computes per-slice delta-refresh coverage metadata (`excludedProfiles`,
 *  owner-qualified `excludedSessionKeys` for carried-forward rows, and
 *  `coveredSessionKeys` for primary `profile: 'all'` error remote overrides)
 *  so `use-session-list-actions.ts` stays focused on list fetching and paging. */
import type { SessionInfo } from '@/hermes'
import {
  deltaSessionExclusionKey,
  type DeltaWriteTarget,
  recordDeltaRefreshCommit
} from '@/store/delta-refresh-watermarks'
import { ALL_PROFILES } from '@/store/profile'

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
  const isAll = params.sessionProfile === 'all' || params.sessionProfile === ALL_PROFILES
  const excludedProfiles = failedProfileNames(params.errors)
  // On a primary `profile: 'all'` scan error, per-profile remote overrides can still
  // return fresh untagged rows in the same unified response; pass their exact keys
  // so those returned rows stay fenced while carried primary rows stay eligible.
  const coveredSessionKeys = excludedProfiles?.includes('all')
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
