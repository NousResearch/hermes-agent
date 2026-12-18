import type { SessionInfo } from '@/hermes'
import {
  $portalNonExplicitShelfSessions,
  $portalProjectSessions,
  type PortalProjectBackendSessions
} from '@/store/portal-projects'
import { $portalCarriedSessions, $portalNoProjectPreviewSessions } from '@/store/portal-projects-carried'

/**
 * Every row the Portal caches hold alongside `$sessions`.
 *
 * A chat can live only here after it falls past the `$sessions` page (an older
 * pinned chat back-filled into a project/shelf read, or a carried row), and
 * consumers that resolve a session's owning profile or `connection_id` must see
 * it: without it a pin write for a Portal-only chat falls back to the ambient
 * profile and PATCHes the wrong backend.
 */
export function portalSessionRows(): SessionInfo[] {
  return [
    ...Object.values($portalNonExplicitShelfSessions.get()).flat(),
    ...Object.values($portalProjectSessions.get()).flatMap(entry => [
      ...(entry.sessions ?? []),
      ...(entry.shelfSessions ?? [])
    ]),
    ...Object.values($portalCarriedSessions.get()).map(entry => entry.row),
    ...Object.values($portalNoProjectPreviewSessions.get()).flat()
  ]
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
 */
export function patchPortalSessionRows(apply: (rows: SessionInfo[]) => SessionInfo[]): void {
  const shelf = $portalNonExplicitShelfSessions.get()
  let nextShelf: Record<string, SessionInfo[]> | null = null

  for (const [key, rows] of Object.entries(shelf)) {
    const patched = apply(rows)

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
    let nextEntry = entry

    if (entry.sessions) {
      const sessions = apply(entry.sessions)

      if (sessions !== entry.sessions) {
        nextEntry = { ...nextEntry, sessions }
      }
    }

    if (entry.shelfSessions) {
      const shelfSessions = apply(entry.shelfSessions)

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
    const [row] = apply([entry.row])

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
    const patched = apply(rows)

    if (patched !== rows) {
      nextPreview ??= { ...preview }
      nextPreview[key] = patched
    }
  }

  if (nextPreview) {
    $portalNoProjectPreviewSessions.set(nextPreview)
  }
}
