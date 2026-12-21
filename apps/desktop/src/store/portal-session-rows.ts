import type { SessionInfo } from '@/hermes'
import {
  $portalNonExplicitShelfSessions,
  $portalProjectSessions,
  type PortalProjectBackendSessions
} from '@/store/portal-projects'
import {
  $portalCarriedSessions,
  $portalNoProjectPreviewSessions,
  visiblePortalCarriedRows
} from '@/store/portal-projects-carried'
import { isSessionRemovalPending, tombstoneRowIds } from '@/store/session-removal'

/** The machine + profile a Portal cache key is filed under.
 *
 *  Every one of these caches is keyed by `agentSidebarKey(owner)`
 *  (`["<connection>"|null,"<profile>"]`, with `::<projectId>` appended for the
 *  project reads), so the key — not the row's optional `connection_id` tag —
 *  says which backend a cached copy came from. `[null, profile]` is the local
 *  machine; carrying that owner alongside the rows is what keeps a leftover
 *  local copy from being read as the currently-fronted remote gateway's row
 *  after a switch. */
export interface PortalSessionOwner {
  connectionId: string
  profile: string
}

const LOCAL_OWNER: PortalSessionOwner = { connectionId: 'local', profile: 'default' }

/** Parse `["<connection>"|null,"<profile>"]` out of a Portal cache key, ignoring a `::projectId` tail. */
function portalKeyOwner(key: string): PortalSessionOwner {
  if (key.startsWith('[')) {
    let quote = false
    let escaped = false

    for (let index = 1; index < key.length; index += 1) {
      const char = key[index]

      if (escaped) {
        escaped = false

        continue
      }

      if (char === '\\' && quote) {
        escaped = true

        continue
      }

      if (char === '"') {
        quote = !quote

        continue
      }

      if (char !== ']' || quote) {
        continue
      }

      try {
        const parsed: unknown = JSON.parse(key.slice(0, index + 1))

        if (Array.isArray(parsed)) {
          const [connection, profile] = parsed
          const connectionId = typeof connection === 'string' ? connection.trim() : ''
          const profileId = typeof profile === 'string' ? profile.trim() : ''

          return {
            connectionId: connectionId || 'local',
            profile: profileId || 'default'
          }
        }
      } catch {
        // Not a key this module writes; read it as local below.
      }

      break
    }
  }

  return LOCAL_OWNER
}

/** The row as its cache key's owner sees it. A tagged row already names its own connection; an
 *  untagged one is only "unqualified" because the Portal writes local rows that way, so returning
 *  it bare would let the primary gateway's route claim it. */
function withOwner(row: SessionInfo, owner: PortalSessionOwner): SessionInfo {
  if (row.connection_id?.trim()) {
    return row
  }

  return { ...row, connection_id: owner.connectionId, profile: row.profile?.trim() || owner.profile }
}

/** A row the user can still see: archived/hidden rows are gone from every list, and a tombstoned or
 *  removal-in-flight session is only waiting for the backend to catch up. Returning one to the pin
 *  sync lets `pullRemotePins` adopt its stale `pinned` flag and resurrect the chat the user just
 *  archived or deleted. */
function isLiveRow(row: SessionInfo): boolean {
  if (row.archived || row.hidden) {
    return false
  }

  return !tombstoneRowIds(row).some(id => isSessionRemovalPending(id))
}

/**
 * Every row the Portal caches hold alongside `$sessions`.
 *
 * A chat can live only here after it falls past the `$sessions` page (an older
 * pinned chat back-filled into a project/shelf read, or a carried row), and
 * consumers that resolve a session's owning profile or `connection_id` must see
 * it: without it a pin write for a Portal-only chat falls back to the ambient
 * profile and PATCHes the wrong backend.
 *
 * Each row is returned under the owner its cache key names — an untagged local
 * row keeps `connection_id: 'local'` instead of being read as whichever gateway
 * `$primaryGatewayRoute` now points at — and rows the user removed are left out,
 * so a stale cache copy can never re-adopt a pin.
 */
export function portalSessionRows(): SessionInfo[] {
  const rows: SessionInfo[] = []

  const add = (owner: PortalSessionOwner, row: SessionInfo | undefined): void => {
    if (!row || !isLiveRow(row)) {
      return
    }

    rows.push(withOwner(row, owner))
  }

  for (const [key, list] of Object.entries($portalNonExplicitShelfSessions.get())) {
    const owner = portalKeyOwner(key)

    for (const row of list) {
      add(owner, row)
    }
  }

  for (const [key, entry] of Object.entries($portalProjectSessions.get())) {
    const owner = portalKeyOwner(key)

    for (const row of entry.sessions ?? []) {
      add(owner, row)
    }

    for (const row of entry.shelfSessions ?? []) {
      add(owner, row)
    }
  }

  // Carried entries keep their tombstones and are intentionally retained in the atom, so the
  // visibility filter from `portal-projects-carried` decides which of them are still shown.
  const carried = $portalCarriedSessions.get()
  const visible = new Set(visiblePortalCarriedRows(carried))

  for (const [key, entry] of Object.entries(carried)) {
    if (visible.has(entry.row)) {
      add(portalKeyOwner(entry.agent || key), entry.row)
    }
  }

  for (const [key, list] of Object.entries($portalNoProjectPreviewSessions.get())) {
    const owner = portalKeyOwner(key)

    for (const row of list) {
      add(owner, row)
    }
  }

  return rows
}

/**
 * Apply a row-level patch (pin flag, title) to every Portal cache.
 *
 * These caches outlive a list page: a row cached here is not replaced by the
 * next `$sessions` page when it drops out of the pin/backfill window, so a
 * change painted only onto `$sessions` leaves the stale copy behind and the
 * sidebar reads it back once the writer's guard expires. `apply` must return
 * its input array unchanged when no row matched, so an unrelated reconcile does
 * not republish every cache.
 *
 * `owner` is the machine + profile whose key this slice belongs to. A caller
 * painting a row for one gateway must compare against it rather than against
 * the row's optional tag: two caches can hold a same `(profile, id)` row for
 * different machines, and an untagged local copy must never take a remote
 * gateway's value.
 */
export function patchPortalSessionRows(
  apply: (rows: SessionInfo[], owner: PortalSessionOwner) => SessionInfo[]
): void {
  const shelf = $portalNonExplicitShelfSessions.get()
  let nextShelf: Record<string, SessionInfo[]> | null = null

  for (const [key, rows] of Object.entries(shelf)) {
    const patched = apply(rows, portalKeyOwner(key))

    if (patched !== rows) {
      nextShelf ??= { ...shelf }
      nextShelf[key] = patched
    }
  }

  if (nextShelf) {
    $portalNonExplicitShelfSessions.set(nextShelf)
  }

  const projects = $portalProjectSessions.get()
  let nextProjects: Record<string, PortalProjectBackendSessions> | null = null

  for (const [key, entry] of Object.entries(projects)) {
    const owner = portalKeyOwner(key)
    let nextEntry = entry

    if (entry.sessions) {
      const sessions = apply(entry.sessions, owner)

      if (sessions !== entry.sessions) {
        nextEntry = { ...nextEntry, sessions }
      }
    }

    if (entry.shelfSessions) {
      const shelfSessions = apply(entry.shelfSessions, owner)

      if (shelfSessions !== entry.shelfSessions) {
        nextEntry = { ...nextEntry, shelfSessions }
      }
    }

    if (nextEntry !== entry) {
      nextProjects ??= { ...projects }
      nextProjects[key] = nextEntry
    }
  }

  if (nextProjects) {
    $portalProjectSessions.set(nextProjects)
  }

  const carried = $portalCarriedSessions.get()
  let nextCarried: Record<string, (typeof carried)[string]> | null = null

  for (const [key, entry] of Object.entries(carried)) {
    const [row] = apply([entry.row], portalKeyOwner(entry.agent || key))

    if (row && row !== entry.row) {
      nextCarried ??= { ...carried }
      nextCarried[key] = { ...entry, row }
    }
  }

  if (nextCarried) {
    $portalCarriedSessions.set(nextCarried)
  }

  const preview = $portalNoProjectPreviewSessions.get()
  let nextPreview: Record<string, SessionInfo[]> | null = null

  for (const [key, rows] of Object.entries(preview)) {
    const patched = apply(rows, portalKeyOwner(key))

    if (patched !== rows) {
      nextPreview ??= { ...preview }
      nextPreview[key] = patched
    }
  }

  if (nextPreview) {
    $portalNoProjectPreviewSessions.set(nextPreview)
  }
}
