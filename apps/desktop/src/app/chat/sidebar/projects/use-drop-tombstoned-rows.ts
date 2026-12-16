import { useEffect, useRef } from 'react'

import { $removedSessionIds, tombstoneRowIds } from '@/store/session-removal'

import { excludeProjectSessions, type SidebarProjectTree } from './workspace-groups'

type SnapshotSetter = (update: (current: SidebarProjectTree | null) => SidebarProjectTree | null) => void

/** Strip `added` tombstoned ids from a held project snapshot (same reference when nothing matched). */
export function dropTombstonedProjectRows(
  project: SidebarProjectTree | null,
  added: ReadonlySet<string>
): SidebarProjectTree | null {
  if (!project || !added.size) {
    return project
  }

  return excludeProjectSessions(project, session => tombstoneRowIds(session).some(id => added.has(id)))
}

/**
 * Evict archived/deleted rows from a component-held project snapshot.
 *
 * The drill-in and the overview "Show all" each keep their own hydrated copy of
 * a project's lanes. The removal tombstone hides an archived row only until the
 * next `projects.tree` refresh stops listing it, at which point the tombstone is
 * pruned — but the held snapshot still carries the row, so it re-surfaces until
 * something refetches that snapshot (in practice, an app restart). Removing the
 * row from the snapshot on the tombstone's ADD edge makes the removal stick
 * regardless of when the tombstone is later pruned, and keeps paged older rows
 * intact (a page-1 refetch would merge them straight back).
 */
export function useDropTombstonedRows(setSnapshot: SnapshotSetter): void {
  const setterRef = useRef(setSnapshot)
  setterRef.current = setSnapshot

  useEffect(() => {
    let previous = $removedSessionIds.get()

    return $removedSessionIds.listen(next => {
      const added = new Set([...next].filter(id => !previous.has(id)))
      previous = next

      if (added.size) {
        setterRef.current(current => dropTombstonedProjectRows(current, added))
      }
    })
  }, [])
}
