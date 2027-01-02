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
 * One row per collapsed group. An ssh source's agent list is a cached one, so an agent created later
 * is missing from it and split its machine into two sections (#169316). When that happens, the
 * machine's agents go to a connection that lists every one of them. No agent moves to a connection
 * that did not list it: that may be an idle ssh host, which search skips and a click has to dial.
 * The window's own connection, and one pinned to a single remote profile, keep their rows.
 */
export function onOneConnectionPerBackend(
  groups: RosterCandidate[][],
  primaryConnectionId?: string
): RosterCandidate[] {
  return groups.map(group => {
    const picked = pickCanonicalConnection(group, primaryConnectionId)
    const { id, kind, remoteProfile } = picked.connection

    if (!picked.installId || kind !== 'ssh' || remoteProfile || id === primaryConnectionId) {
      return picked
    }

    const siblings = groups.filter(other => other[0].installId === picked.installId)

    const complete = group.filter(row =>
      siblings.every(other => other.some(({ connection }) => connection.id === row.connection.id))
    )

    return complete.length ? pickCanonicalConnection(complete) : picked
  })
}
