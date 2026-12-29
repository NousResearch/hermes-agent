import { atom } from 'nanostores'

import type { SidebarProjectTree, SidebarSessionGroup } from '@/app/chat/sidebar/projects/workspace-groups'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'

/** One owner's project tree snapshot: the `repos[].groups[]` lanes a project's chats split across. */
export interface PortalProjectTreeSnapshot {
  node: SidebarProjectTree
  /** True for a `projects.project_sessions` node, whose lanes carry hydrated session rows and win
   *  over the preview-only lanes in `projects.tree`. */
  hydrated: boolean
}

/** Owner-scoped lane snapshots for Portal project branch tags (HADESK-531), keyed by owner then
 *  project id. Never read the active profile's global `$projectTree`: another profile/gateway
 *  must not borrow its lanes. */
export const $portalProjectTrees = atom<Record<string, Record<string, PortalProjectTreeSnapshot>>>({})

/** Carry hydrated session rows onto matching lane ids in the fresh tree. A full `projects.tree`
 *  refresh owns the lane structure (new, removed, relabeled lanes); the prior hydrated rows still
 *  disambiguate same-root branch lanes where that lane survived. */
function carryHydratedSessions(previous: SidebarProjectTree, next: SidebarProjectTree): SidebarProjectTree {
  const hydratedSessions = new Map<string, SidebarSessionGroup['sessions']>()

  for (const repo of previous.repos ?? []) {
    for (const group of repo.groups ?? []) {
      if (group.id && group.sessions.length > 0) {
        hydratedSessions.set(group.id, group.sessions)
      }
    }
  }

  if (hydratedSessions.size === 0) {
    return next
  }

  return {
    ...next,
    repos: (next.repos ?? []).map(repo => ({
      ...repo,
      groups: (repo.groups ?? []).map(group => {
        const sessions = group.id ? hydratedSessions.get(group.id) : undefined

        return sessions ? { ...group, sessions } : group
      })
    }))
  }
}

/** Retain the lane structure for one owner's projects. A hydrated `projects.project_sessions`
 *  snapshot keeps its session rows; a full `projects.tree` sync rebuilds the owner's map (evicting
 *  deleted projects) while carrying those rows onto lanes that still exist. */
export function setPortalProjectTrees(
  owner: AgentSidebarOwner,
  nodes: readonly SidebarProjectTree[],
  hydrated = false
): void {
  const ownerKey = agentSidebarKey(owner)
  const current = $portalProjectTrees.get()
  const previous = current[ownerKey] ?? {}

  if (hydrated) {
    const next = { ...previous }
    let changed = false

    for (const node of nodes) {
      if (!node?.id) {
        continue
      }

      next[node.id] = { hydrated: true, node }
      changed = true
    }

    if (changed) {
      $portalProjectTrees.set({ ...current, [ownerKey]: next })
    }

    return
  }

  const next: Record<string, PortalProjectTreeSnapshot> = {}

  for (const node of nodes) {
    if (!node?.id) {
      continue
    }

    const prior = previous[node.id]
    next[node.id] = prior?.hydrated
      ? { hydrated: true, node: carryHydratedSessions(prior.node, node) }
      : { hydrated: false, node }
  }

  $portalProjectTrees.set({ ...current, [ownerKey]: next })
}
