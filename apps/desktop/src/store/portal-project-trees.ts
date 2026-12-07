import { atom } from 'nanostores'

import type { SidebarProjectTree } from '@/app/chat/sidebar/projects/workspace-groups'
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

/** Retain the lane structure for one owner's projects. A non-hydrated `projects.tree` refresh
 *  keeps an already-hydrated node in place: `projects.project_sessions` lanes carry the session
 *  rows that disambiguate same-root branch lanes. */
export function setPortalProjectTrees(
  owner: AgentSidebarOwner,
  nodes: readonly SidebarProjectTree[],
  hydrated = false
): void {
  const ownerKey = agentSidebarKey(owner)
  const current = $portalProjectTrees.get()
  const snapshots = { ...(current[ownerKey] ?? {}) }
  let changed = false

  for (const node of nodes) {
    if (!node?.id || (!hydrated && snapshots[node.id]?.hydrated)) {
      continue
    }

    snapshots[node.id] = { hydrated, node }
    changed = true
  }

  if (changed) {
    $portalProjectTrees.set({ ...current, [ownerKey]: snapshots })
  }
}
