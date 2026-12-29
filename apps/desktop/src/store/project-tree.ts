import { atom } from 'nanostores'

import type { SidebarProjectTree } from '@/app/chat/sidebar/projects/workspace-groups'
import type { SessionInfo } from '@/hermes'

// The project tree atom lives in this leaf so store/session-states.ts can
// read it (a focused tile's session is often older than the paginated recents
// page, so the tree is the only loaded copy of its row, #76535) without
// pulling store/projects.ts — and through it store/gateway.ts — into every
// suite that partially mocks the gateway. store/projects.ts owns all writes
// and re-exports the atom so existing call sites keep their import path.
export const $projectTree = atom<SidebarProjectTree[]>([])

/** Every session row currently held in `$projectTree` (previews, shelf, and hydrated lanes). */
export function allProjectTreeSessions(): SessionInfo[] {
  return $projectTree
    .get()
    .flatMap(project => [
      ...(project.previewSessions ?? []),
      ...(project.shelfSessions ?? []),
      ...project.repos.flatMap(repo => repo.groups.flatMap(group => group.sessions))
    ])
}

/**
 * Apply a pure row transform to every session row the tree holds, keeping untouched projects,
 * repos, groups and lists by reference. A chat older than the recents page may exist only here, so
 * an optimistic pin repaint has to reach it — but the tree also drives the sidebar's own memoized
 * nodes, which must not redraw for a row that did not change.
 */
export function patchProjectTreeSessions(apply: (rows: SessionInfo[]) => SessionInfo[]): void {
  const current = $projectTree.get()

  if (current.length === 0) {
    return
  }

  let changed = false

  const next = current.map(project => {
    const preview = project.previewSessions ? apply(project.previewSessions) : project.previewSessions
    const shelf = project.shelfSessions ? apply(project.shelfSessions) : project.shelfSessions
    let reposChanged = false

    const repos = project.repos.map(repo => {
      let groupsChanged = false

      const groups = repo.groups.map(group => {
        const sessions = apply(group.sessions)

        if (sessions === group.sessions) {
          return group
        }

        groupsChanged = true

        return { ...group, sessions }
      })

      if (!groupsChanged) {
        return repo
      }

      reposChanged = true

      return { ...repo, groups }
    })

    if (
      preview === project.previewSessions &&
      shelf === project.shelfSessions &&
      !reposChanged
    ) {
      return project
    }

    changed = true

    return {
      ...project,
      ...(preview ? { previewSessions: preview } : {}),
      ...(shelf ? { shelfSessions: shelf } : {}),
      repos
    }
  })

  if (changed) {
    $projectTree.set(next)
  }
}
