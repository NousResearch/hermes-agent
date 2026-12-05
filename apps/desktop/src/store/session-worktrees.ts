import type { SessionWorktree } from '@hermes/shared'
import { atom } from 'nanostores'

import type { HermesBranchPullRequest } from '@/global'

import { branchPrKey, pullRequestBucket } from './pull-requests'

/** One lane that worked in a checkout: a delegated child, or (`subagentId: null`) the chat itself. */
export interface SessionLane {
  goal: null | string
  subagentId: null | string
}

/** One checkout of the conversation, with every lane that worked there. */
export interface SessionBranch {
  branch: null | string
  lanes: SessionLane[]
  path: string
  /** The main checkout `path` belongs to: PR lookups are asked per repository. */
  repo: string
}

/** `session.worktrees` per session id: the checkouts the backend saw its lanes work in. */
export const $sessionWorktreesBySession = atom<Record<string, SessionWorktree[]>>({})

export function setSessionWorktrees(sessionId: string, rows: SessionWorktree[]): void {
  const current = $sessionWorktreesBySession.get()

  if (JSON.stringify(current[sessionId] ?? null) === JSON.stringify(rows)) {
    return
  }

  $sessionWorktreesBySession.set({ ...current, [sessionId]: rows })
}

const trimSlash = (path: string): string => path.replace(/[\\/]+$/, '') || path

/** The PR a checkout's branch has, under the repo-level key the lookups write. */
export function sessionBranchPr(
  branch: Pick<SessionBranch, 'branch' | 'repo'>,
  prs: Record<string, HermesBranchPullRequest>
): HermesBranchPullRequest | undefined {
  return branch.branch ? prs[branchPrKey(branch.repo, branch.branch)] : undefined
}

/**
 * The conversation's live checkouts, one per folder: the composer's own folder
 * first, then each lane's in the order the backend first saw it. A checkout
 * whose PR merged or closed is finished work and drops out (a removed folder
 * is already gone from the backend's answer), so a 20-lane fan-out lists only
 * the lanes still in flight.
 */
export function liveSessionBranches(
  rows: readonly SessionWorktree[],
  prs: Record<string, HermesBranchPullRequest>,
  folder?: { branch: null | string; path: string }
): SessionBranch[] {
  const byPath = new Map<string, SessionBranch>()

  if (folder?.path) {
    const path = trimSlash(folder.path)
    byPath.set(path, { branch: folder.branch, lanes: [], path, repo: path })
  }

  for (const row of rows) {
    const path = trimSlash(row.path)

    const entry = byPath.get(path) ?? {
      branch: row.branch ?? null,
      lanes: [],
      path,
      repo: row.repo || path
    }

    // The backend reads the repo root; the composer's folder only knew itself.
    entry.repo = row.repo || entry.repo
    entry.branch = row.branch ?? entry.branch
    const subagentId = row.subagent_id ?? null

    if (!entry.lanes.some(lane => lane.subagentId === subagentId)) {
      entry.lanes.push({ goal: row.goal ?? null, subagentId })
    }

    byPath.set(path, entry)
  }

  return [...byPath.values()].filter(entry => {
    const bucket = pullRequestBucket(sessionBranchPr(entry, prs))

    return bucket !== 'merged' && bucket !== 'closed'
  })
}

/** Branch lookups for every recorded checkout, grouped per repository (one `gh` call each). */
export function sessionBranchLookups(rows: readonly SessionWorktree[]): Record<string, string[]> {
  const byRepo: Record<string, string[]> = {}

  for (const row of rows) {
    const repo = row.repo || trimSlash(row.path)

    if (row.branch && !byRepo[repo]?.includes(row.branch)) {
      byRepo[repo] = [...(byRepo[repo] ?? []), row.branch]
    }
  }

  return byRepo
}
