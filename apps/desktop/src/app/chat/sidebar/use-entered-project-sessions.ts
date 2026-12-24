import { useStore } from '@nanostores/react'
import { replaceEqualDeep } from '@tanstack/react-query'
import { useCallback, useEffect, useState } from 'react'

import { fetchProjectSessions } from '@/store/projects'
import {
  $removedSessionIds,
  captureSessionTombstoneGenerations,
  removedFromProjectSnapshot,
  type SessionTombstoneGenerationSnapshot
} from '@/store/session-removal'

import { useDropTombstonedRows } from './projects/use-drop-tombstoned-rows'
import {
  excludeProjectSessions,
  mergePagedProjectHead,
  mergePagedProjectTreePage,
  type SidebarProjectTree
} from './projects/workspace-groups'

export interface EnteredProjectPaging {
  hasMore: boolean
  loadingMore: boolean
  loadOlder: () => void
}

const inFlightLoadOlder = new Map<string, Promise<SidebarProjectTree | null>>()

type ProjectSnapshot = { project: SidebarProjectTree | null; removals: SessionTombstoneGenerationSnapshot }

const NO_REMOVED: ReadonlySet<string> = new Set()

// Rows fetched before an archive/delete must stay hidden even after the tree
// refresh prunes the tombstone: this drill-in is fetched separately and can
// still hold the pre-archive page until its own refetch lands.
function excludeStaleRows(
  project: SidebarProjectTree,
  removals: SessionTombstoneGenerationSnapshot,
  removed: ReadonlySet<string>
) {
  return excludeProjectSessions(project, row => removedFromProjectSnapshot(row, removals, removed))
}

// The mounted drill-in owns its outcome. A global error flag lets a departed
// project's slow failure overwrite the next project's successful load.
export function useEnteredProjectSessions(
  projectId: string | undefined,
  ready: boolean,
  treeRevision: readonly SidebarProjectTree[],
  scope: string
) {
  const [snapshot, setSnapshot] = useState<ProjectSnapshot | null>(null)
  // Subscribing also makes tombstone changes a render dependency, so the
  // compiler-memoized view below is recomputed when one is added or pruned.
  const removed = useStore($removedSessionIds)
  const project = snapshot?.project ? excludeStaleRows(snapshot.project, snapshot.removals, removed) : null
  const [failed, setFailed] = useState(false)
  const [loading, setLoading] = useState(false)
  const [loadingMore, setLoadingMore] = useState(false)
  const [retryToken, setRetryToken] = useState(0)

  useDropTombstonedRows(setProject)

  // Refetch when the entered project's own overview node changes, not on every
  // tree refresh: each `projects.project_sessions` call hydrates the whole tree
  // on the backend, which takes seconds over a remote gateway (#77591). The
  // tree keeps unchanged nodes by reference, so this is stable across no-ops.
  const enteredNode = projectId ? treeRevision.find(node => node.id === projectId) : undefined

  useEffect(() => {
    setSnapshot(null)
    setLoadingMore(false)
  }, [projectId, scope])

  useEffect(() => {
    let cancelled = false
    setFailed(false)

    if (!projectId || !ready) {
      setSnapshot(null)
      setLoading(false)
      setLoadingMore(false)

      return
    }

    setLoading(true)
    const removals = captureSessionTombstoneGenerations()
    void fetchProjectSessions(projectId)
      .then(next => {
        if (!cancelled) {
          // An unchanged answer keeps its reference, so the lanes don't rebuild.
          // If the user already paged past page 1, keep their loaded older rows
          // and tail cursor while folding fresh page-1 updates on top.
          setSnapshot(previous => {
            const current = previous?.project && excludeStaleRows(previous.project, previous.removals, NO_REMOVED)
            const fresh = next && excludeStaleRows(next, removals, NO_REMOVED)
            const merged =
              current && fresh && current.id === fresh.id && typeof fresh.hasMore === 'boolean'
                ? mergePagedProjectHead(current, fresh)
                : fresh

            return { project: replaceEqualDeep(previous?.project, merged), removals }
          })
        }
      })
      .catch(() => {
        if (!cancelled) {
          setFailed(true)
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false)
        }
      })

    return () => {
      cancelled = true
    }
  }, [projectId, ready, enteredNode, scope, retryToken])

  const loadOlder = useCallback(() => {
    const cursor = project?.nextCursor

    if (!projectId || !ready || !project?.hasMore || !cursor) {
      return
    }

    const requestKey = `${scope}::${projectId}::${cursor}`

    if (inFlightLoadOlder.has(requestKey)) {
      return
    }

    setLoadingMore(true)
    const job = fetchProjectSessions(projectId, { cursor, supersedable: false })
      .then(page => {
        if (page) {
          setSnapshot(previous => {
            if (!previous?.project || previous.project.id !== page.id || previous.project.nextCursor !== cursor) {
              return previous
            }

            const current = excludeStaleRows(previous.project, previous.removals, NO_REMOVED)

            return { ...previous, project: mergePagedProjectTreePage(current, page) }
          })
        }

        return page
      })
      .catch(() => null)
      .finally(() => {
        inFlightLoadOlder.delete(requestKey)
        setLoadingMore(false)
      })

    inFlightLoadOlder.set(requestKey, job)
  }, [project, projectId, ready, scope])

  const paging: EnteredProjectPaging = {
    hasMore: Boolean(project?.hasMore),
    loadingMore,
    loadOlder
  }

  // A background refetch keeps painting the rows it has; only a drill-in with
  // nothing loaded yet reports loading (the sidebar shows skeletons for it).
  return {
    failed,
    hasMore: paging.hasMore,
    loading: loading && !project,
    loadingMore,
    loadOlder,
    paging,
    project,
    retry: () => setRetryToken(token => token + 1)
  }
}
