/** Which saved connection stands for a backend that several of them reach (same `install_id`). */
import type { ConnectionKind, RegistryConnection } from './connection-registry'
import type { RosterProfileMetadata } from './connection-registry-profile-metadata'

export interface RosterCandidate {
  connection: RegistryConnection
  installId?: string
  order: number
  profile: string
  profileMetadata?: RosterProfileMetadata
}

/** Deterministic route priority for same-backend rows: local is definitionally
 * this box; ssh beats HTTP remotes; cloud last. */
const CANONICAL_KIND_PRIORITY: Record<ConnectionKind, number> = { cloud: 3, local: 0, remote: 2, ssh: 1 }

/**
 * Which connection represents a collapsed same-backend roster row: the ACTIVE
 * (primary) connection when it is one of the candidates — the row should route
 * where the window already routes — else the highest kind priority, else the
 * earliest-registered (enumeration order follows registry order).
 */
function pickCanonicalConnection(candidates: RosterCandidate[], primaryConnectionId?: string): RosterCandidate {
  const active = primaryConnectionId ? candidates.find(c => c.connection.id === primaryConnectionId) : undefined

  if (active) {
    return active
  }

  return [...candidates].sort(
    (a, b) =>
      CANONICAL_KIND_PRIORITY[a.connection.kind] - CANONICAL_KIND_PRIORITY[b.connection.kind] || a.order - b.order
  )[0]
}

/**
 * One row per collapsed group, every agent of one backend on ONE of its connections: an agent only
 * another connection has listed (created after an ssh source's inventory was cached) is served by
 * the same backend, so it joins the others instead of starting a second machine section (#169316).
 * A connection pinned to one remote profile serves nothing else, so it neither takes nor gives rows.
 */
export function onOneConnectionPerBackend(
  groups: RosterCandidate[][],
  primaryConnectionId?: string
): RosterCandidate[] {
  const unpinned = groups.flat().filter(row => row.installId && !row.connection.remoteProfile)

  return groups.map(group => {
    const picked = pickCanonicalConnection(group, primaryConnectionId)

    if (!picked.installId || picked.connection.remoteProfile) {
      return picked
    }

    const { connection } = pickCanonicalConnection(
      unpinned.filter(row => row.installId === picked.installId),
      primaryConnectionId
    )

    return group.find(row => row.connection === connection) ?? { ...picked, connection }
  })
}
