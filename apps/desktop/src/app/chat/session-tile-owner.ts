import { useCallback, useSyncExternalStore } from 'react'

import { $projectTree } from '@/store/projects'
import {
  $cronSessions,
  $messagingSessions,
  $sessions,
  $unlistedSessionOwnerRows,
  knownSessionOwner,
  ownerLookupSessionRows,
  sessionMatchesStoredId
} from '@/store/session'
import type { SessionOwnerRoute, SessionOwnerScope } from '@/store/session-request-router'
import { $sessionTiles, type SessionTile } from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

/**
 * The owner a session tile routes its own RPCs through — the tile's explicit
 * route first, then the session row's `(connection, profile)` tag, with
 * `knownSessionOwner` folding in the owner hint.
 *
 * A tile opened without an explicit route — a branch child, which
 * `openSessionTile` creates with no `workspaceScope` — has no tile route, so
 * the row/hint rung is the only thing keeping its model and composer RPCs on
 * the backend that owns the session instead of the ambient one.
 *
 * A bare profile string carries no connection and is not a usable route:
 * handing it to `requestForSessionProfile` would resolve it against whichever
 * connection is active, which is the bug this ladder exists to avoid.
 */
export function tileOwnerRoute(
  tiles: readonly SessionTile[],
  rows: readonly SessionInfo[],
  storedSessionId: string
): SessionOwnerRoute | undefined {
  const owner: SessionOwnerScope =
    tiles.find(tile => tile.storedSessionId === storedSessionId)?.ownerRoute ?? knownSessionOwner(rows, storedSessionId)

  if (!owner || typeof owner !== 'object' || !owner.connectionId) {
    return undefined
  }

  return {
    connectionId: owner.connectionId,
    profile: owner.profile,
    ...(owner.targetProfile ? { targetProfile: owner.targetProfile } : {})
  }
}

/** Resolve a tile's stored row: every loaded sidebar slice first, then the
 *  project tree. A session opened as a tab from a project group is often older
 *  than the paginated recents page, so it has no `$sessions` row at all until
 *  new activity lands it there — resolving through the tree keeps its tab
 *  titled and tinted instead of a grey "Session" placeholder.
 *
 *  The slice scan is `ownerLookupSessionRows`, not `$sessions`: the sidebar
 *  fetch splits its rows three ways, and a telegram/discord/cron conversation
 *  is listed ONLY in `$messagingSessions` / `$cronSessions` — recents excludes
 *  those sources outright. Searching recents alone made every such tab read
 *  "New session" forever, since the row it needed was one atom over and no
 *  amount of activity would ever move it into recents. */
export function tileStoredRow(storedSessionId: string): SessionInfo | undefined {
  const match = (s: SessionInfo) => sessionMatchesStoredId(s, storedSessionId)

  return (
    ownerLookupSessionRows().find(match) ??
    $projectTree
      .get()
      .flatMap(p => [
        ...p.repos.flatMap(r => r.groups.flatMap(g => g.sessions)),
        ...(p.previewSessions ?? []),
        ...(p.shelfSessions ?? [])
      ])
      .find(match)
  )
}

/** `tileOwnerRoute` for a component, following rows that arrive after mount. */
export function useSessionOwnerRoute(storedSessionId: string): SessionOwnerRoute | undefined {
  const subscribe = useCallback((onChange: () => void) => {
    const stores = [$sessions, $cronSessions, $messagingSessions, $unlistedSessionOwnerRows, $projectTree, $sessionTiles]
    const off = stores.map(store => store.listen(onChange))

    return () => off.forEach(stop => stop())
  }, [])

  // A string snapshot stays equal across unrelated session churn.
  const snapshot = useSyncExternalStore(subscribe, () => {
    const row = tileStoredRow(storedSessionId)

    return JSON.stringify(tileOwnerRoute($sessionTiles.get(), row ? [row] : [], storedSessionId) ?? null)
  })

  return (JSON.parse(snapshot) as null | SessionOwnerRoute) ?? undefined
}
