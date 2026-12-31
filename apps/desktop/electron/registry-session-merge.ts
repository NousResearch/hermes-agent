/** Splicing connected registry gateways' session rows into the unified list, and the per-profile
 *  totals of the result. */
import {
  connectionIdOf,
  fetchRegistrySessionRows,
  type GetJsonForDescriptor,
  joinPrimaryRead,
  type PartialReads,
  primaryAggregateConnectionId,
  profileSessionId,
  type RegistrySessionSource,
  wantsRowsPerConnection
} from './profile-session-routing'

/** The rows the primary aggregate returned and the connection it read, for the rows it left untagged. */
export interface PrimaryAggregateRows {
  connectionId: null | string
  rows: ReadonlySet<unknown>
}

/** The primary's rows with their connection, for a read that wants one row per connection; undefined
 *  for one that wants every chat once. */
export async function primaryRowsPerConnection(
  searchParams: URLSearchParams,
  rows: readonly unknown[],
  aggregateBackend: () => Promise<unknown>
): Promise<PrimaryAggregateRows | undefined> {
  return wantsRowsPerConnection(searchParams)
    ? { connectionId: await primaryAggregateConnectionId(aggregateBackend), rows: new Set(rows) }
    : undefined
}

interface ListedChat {
  /** The backend its rows come from; empty when unknown. */
  backend: string
  connections: Set<string>
}

/** The chats `merged` already lists, by profile + session id. */
function listedChats(
  merged: unknown[],
  primary: PrimaryAggregateRows | undefined,
  identity: RegistryBackendIdentity
): Map<string, ListedChat> {
  const listed = new Map<string, ListedChat>()

  for (const row of merged) {
    const id = profileSessionId(row)

    if (id && !listed.has(id)) {
      const fromPrimary = primary?.rows.has(row)
      const connection = connectionIdOf(row) || (fromPrimary ? primary?.connectionId : '') || ''
      const backend = (fromPrimary ? identity.primaryBackendId : identity.backendIds?.get(connection)) || ''
      listed.set(id, { backend: connection && backend, connections: new Set([connection]) })
    }
  }

  return listed
}

/** Splice registry-gateway rows into an already-merged unified list: dedupe by
 *  profile + session id (a v1 remote-override splice may already carry a row), keep the
 *  recency sort, and extend the per-profile totals so truncation flags stay
 *  honest. Mutates and returns `merged`/`profileTotals` the way the v1 splice
 *  does.
 *
 *  Given `primary`, a listed chat gets a row per connection when `identity` says both connections
 *  reach the same backend (#166267). Copies on different or unknown backends (a chat transferred to
 *  another machine) stay one row: the sidebar can't act on one id with two owners. */
export function spliceRegistrySessionRows(
  merged: unknown[],
  registryRows: unknown[],
  profileTotals: Record<string, number>,
  primary?: PrimaryAggregateRows,
  identity: RegistryBackendIdentity = {}
): { added: number } {
  const listed = listedChats(merged, primary, identity)
  let added = 0

  for (const row of registryRows) {
    const id = profileSessionId(row)

    if (id) {
      const connection = connectionIdOf(row)
      const backend = identity.backendIds?.get(connection) || ''
      const chat = listed.get(id)

      if (chat && (!primary || !backend || chat.backend !== backend || chat.connections.has(connection))) {
        continue
      }

      if (chat) {
        chat.connections.add(connection)
      } else {
        listed.set(id, { backend, connections: new Set([connection]) })
      }
    }

    merged.push(row)
    added += 1

    const profile =
      row && typeof row === 'object' && 'profile' in row && typeof row.profile === 'string' && row.profile
        ? row.profile
        : 'default'

    profileTotals[profile] = (profileTotals[profile] || 0) + 1
  }

  return { added }
}

/** Which backend each side of a unified session list read, for counting each backend once.
 *  Identities are the gateway `install_id` (`hermes_cli/install_identity.py`), never a row tag:
 *  production primary rows carry no `connection_id`, so a row can't say which backend served it. */
export interface RegistryBackendIdentity {
  /** install_id of the backend the primary aggregate read; absent when unknown. */
  primaryBackendId?: null | string
  /** Profiles whose primary-side rows came from somewhere other than the primary backend
   *  (per-profile remote overrides), so their backend is unknown. */
  unknownPrimaryProfiles?: Iterable<string>
  /** install_id per registry connection id; a connection without one is unknown. */
  backendIds?: ReadonlyMap<string, string>
}

/** Recompute each profile's total once a registry scan is spliced in, counting each backend once.
 *
 *  The fetched prefix can be shorter than the backend's total and can include pins outside the
 *  ordinary cursor, so each registry scope contributes its backend-reported total, not its rows.
 *  Per profile, every contributor (the primary side and each registry scope) is grouped by the
 *  backend it read:
 *  - contributors with the same known install_id are one backend: the larger total counts once;
 *  - distinct known backends are summed, since they are known to differ;
 *  - a contributor whose backend is unknown can't be compared with anything, so it only raises
 *    the profile to its own total (max), never adds to it. An undercount is possible there; a
 *    double count is not.
 *  The result never drops below the rows the merged list visibly holds for that profile.
 *  `primaryRows` are the merged rows BEFORE the registry splice. Returns the change to the
 *  grand total. */
export function applyRegistrySessionTotals(
  fetchedRows: unknown[],
  addedRows: unknown[],
  reportedTotals: Map<string, number>,
  profileTotals: Record<string, number>,
  primaryRows: unknown[] = [],
  identity: RegistryBackendIdentity = {}
): number {
  const connectionOf = (row: unknown) =>
    row && typeof row === 'object' && typeof (row as { connection_id?: unknown }).connection_id === 'string'
      ? (row as { connection_id: string }).connection_id
      : ''

  const profileOf = (row: unknown) => {
    const profile = row && typeof row === 'object' ? (row as { profile?: unknown }).profile : undefined

    return typeof profile === 'string' && profile ? profile : 'default'
  }

  const counts = (rows: unknown[], keyOf: (row: unknown) => string) => {
    const tally = new Map<string, number>()

    for (const row of rows) {
      if (!row || typeof row !== 'object') {
        continue
      }

      const key = keyOf(row)
      tally.set(key, (tally.get(key) || 0) + 1)
    }

    return tally
  }

  const scopeOf = (row: unknown) => `${connectionOf(row)}\0${profileOf(row)}`
  const fetched = counts(fetchedRows, scopeOf)
  const addedPerProfile = counts(addedRows, profileOf)
  // A chat listed under two connections is one chat of its profile.
  const visibleChats = new Map([...primaryRows, ...addedRows].map(row => [profileSessionId(row) ?? row, row]))
  const visiblePerProfile = counts([...visibleChats.values()], profileOf)
  // Per-profile totals as the primary/override side left them, before this scan's splice.
  const primaryTotals: Record<string, number> = { ...profileTotals }

  for (const [profile, n] of addedPerProfile) {
    primaryTotals[profile] = (primaryTotals[profile] || 0) - n
  }

  const scopes = new Map<string, Array<{ backend: null | string; total: number }>>()

  for (const key of new Set([...fetched.keys(), ...reportedTotals.keys()])) {
    const connection = key.slice(0, key.indexOf('\0'))
    const profile = key.slice(key.indexOf('\0') + 1)
    // An older aggregate without profile_totals: its fetched rows are all it vouches for.
    const total = reportedTotals.get(key) ?? fetched.get(key) ?? 0
    const list = scopes.get(profile) ?? []
    list.push({ backend: identity.backendIds?.get(connection) || null, total })
    scopes.set(profile, list)
  }

  const unknownPrimary = new Set(identity.unknownPrimaryProfiles ?? [])
  const primaryBackend = identity.primaryBackendId || null
  let contribution = 0

  for (const [profile, list] of scopes) {
    const primaryCount = Math.max(0, primaryTotals[profile] || 0)
    const known = new Map<string, number>()
    let unknownMax = 0

    const add = (backend: null | string, total: number) => {
      if (backend) {
        known.set(backend, Math.max(known.get(backend) || 0, total))
      } else {
        unknownMax = Math.max(unknownMax, total)
      }
    }

    if (primaryCount > 0) {
      add(unknownPrimary.has(profile) ? null : primaryBackend, primaryCount)
    }

    for (const { backend, total } of list) {
      add(backend, total)
    }

    let knownSum = 0

    for (const total of known.values()) {
      knownSum += total
    }

    const visible = visiblePerProfile.get(profile) || 0
    const union = Math.max(primaryCount, knownSum, unknownMax, visible)
    profileTotals[profile] = union
    contribution += union - primaryCount
  }

  return contribution
}

/** Per-profile totals each registry connection reported, keyed by connection id. A pinned
 *  window's own agents paginate on these (HADESK-1174). */
export type RegistrySessionTotals = Map<string, Record<string, number>>

/** Fetch and merge one registry scan, retaining its backend totals for deep pages. Each source's
 *  `backendId` and `identity.primaryBackendId` decide which totals are the same backend.
 *  `connectionTotals` receives every connection's reported per-profile totals. `primary` asks for
 *  one row per connection to the same backend (see `spliceRegistrySessionRows`). `partial` receives
 *  the connections that answered for some of their profiles only, `primaryRead` being one more read of its owner. */
export async function mergeRegistrySessionRows(
  sources: RegistrySessionSource[],
  searchParams: URLSearchParams,
  getJson: GetJsonForDescriptor,
  merged: unknown[],
  profileTotals: Record<string, number>,
  identity: Omit<RegistryBackendIdentity, 'backendIds'> = {},
  answered?: Set<string>,
  connectionTotals?: RegistrySessionTotals,
  primary?: PrimaryAggregateRows,
  partial?: PartialReads,
  primaryRead?: { data: unknown; owner: null | string }
): Promise<number> {
  const reportedTotals = new Map<string, number>()
  const registryRows = await fetchRegistrySessionRows(sources, searchParams, getJson, reportedTotals, answered, partial)

  if (partial && primaryRead) {
    joinPrimaryRead(partial, primaryRead.data, primaryRead.owner)
  }

  if (connectionTotals) {
    for (const [scope, value] of reportedTotals) {
      const separator = scope.indexOf('\0')
      const connection = scope.slice(0, separator)
      connectionTotals.set(connection, { ...(connectionTotals.get(connection) ?? {}), [scope.slice(separator + 1)]: value })
    }
  }

  const backendIds = new Map<string, string>()

  for (const source of sources) {
    const id = typeof source.backendId === 'string' ? source.backendId.trim() : ''

    if (id) {
      backendIds.set(source.connectionId, id)
    }
  }

  const backends = { ...identity, backendIds }
  const before = merged.length
  spliceRegistrySessionRows(merged, registryRows, profileTotals, primary, backends)

  return applyRegistrySessionTotals(
    registryRows,
    merged.slice(before),
    reportedTotals,
    profileTotals,
    merged.slice(0, before),
    backends
  )
}
