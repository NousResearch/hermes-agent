import type { SessionInfo } from '@/hermes'
import { forkParentId, type SidebarSessionEntry } from '@/lib/session-branch-tree'

import { sessionRowKey } from './simplified-session-identity'

/** A top-level row of a v2 list and the rows nested under it (`/branch` forks, delegate runs). */
export interface SessionBranchGroup {
  row: SessionInfo
  /** Depth-first, each with the TUI-style stem (`├─ ` / `└─ `) the classic sidebar draws. */
  children: SidebarSessionEntry[]
}

const recency = (row: SessionInfo): number => row.last_active || row.started_at || 0

/**
 * Group a v2 list's rows under their fork parent: the nesting the classic sidebar draws through
 * `flattenSessionsWithBranches`, with the parent edge decided the same way (`forkParentId`: a
 * `/branch` fork or a delegate run nests, a `/new` continuation does not).
 *
 * Unlike the classic helper this never merges rows. A v2 list keys rows by owner (gateway,
 * profile, id), so a parent is looked up under the child's own owner — by its id or by any
 * lineage id it carries, since compression may have rotated the parent's live id since the
 * child was spawned — and same-id twins of other owners stay separate rows.
 *
 * Top-level rows keep the list's order (pinned, dragged and recency orders are the caller's);
 * siblings under one parent are newest first. A child whose parent is not in `rows` stays a
 * top-level row of its own.
 */
export function groupSessionBranches(rows: readonly SessionInfo[]): SessionBranchGroup[] {
  const byKey = new Map<string, SessionInfo>()

  for (const row of rows) {
    for (const id of [row.id, row._lineage_root_id, ...(row._lineage_ids ?? [])]) {
      const key = id?.trim() && sessionRowKey(row, id.trim())

      if (key && !byKey.has(key)) {
        byKey.set(key, row)
      }
    }
  }

  const childrenOf = new Map<SessionInfo, SessionInfo[]>()
  const nested = new Set<SessionInfo>()

  for (const row of rows) {
    const parentId = forkParentId(row)
    const parent = parentId ? byKey.get(sessionRowKey(row, parentId)) : undefined

    if (parent && parent !== row) {
      nested.add(row)
      childrenOf.set(parent, [...(childrenOf.get(parent) ?? []), row])
    }
  }

  for (const siblings of childrenOf.values()) {
    siblings.sort((left, right) => recency(right) - recency(left))
  }

  // Depth-first so a fork of a fork still sits under its own parent; `seen` guards parent cycles.
  const seen = new Set<SessionInfo>()

  const descendants = (row: SessionInfo): SidebarSessionEntry[] => {
    const children = (childrenOf.get(row) ?? []).filter(child => !seen.has(child))

    return children.flatMap((child, index) => {
      seen.add(child)

      return [{ branchStem: index === children.length - 1 ? '└─ ' : '├─ ', session: child }, ...descendants(child)]
    })
  }

  const groups: SessionBranchGroup[] = []

  for (const row of rows) {
    if (!nested.has(row) && !seen.has(row)) {
      seen.add(row)
      groups.push({ children: descendants(row), row })
    }
  }

  // A row caught only in a parent cycle has no root to hang from: list it on its own.
  for (const row of rows) {
    if (!seen.has(row)) {
      seen.add(row)
      groups.push({ children: descendants(row), row })
    }
  }

  return groups
}
