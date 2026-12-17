import type { SessionWorktree } from '@hermes/shared'
import { atom } from 'nanostores'

import { getApiRequestConnection } from '@/api/client'
import type { HermesBranchPullRequest } from '@/global'
import type { GitOwnerRoute } from '@/lib/desktop-git'

import { $primaryGatewayGeneration, $primaryGatewayRoute } from './gateway-primary-route'
import { branchPrKey, ownedRepoKey, pullRequestBucket } from './pull-requests'
import {
  $activeSessionId,
  $cronSessions,
  $messagingSessions,
  $selectedStoredSessionId,
  $sessionOwnerHintsVersion,
  $sessions,
  $unlistedSessionOwnerRows
} from './session'
import { isSessionOwnerRoute } from './session-request-router'
import { $runtimeSessionOwnersVersion } from './session-runtime-owners'
import { $sessionTiles, knownOwnerForSession } from './session-states'
import { $storedIdByRuntime } from './stored-id-by-runtime'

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

const EMPTY_WORKTREES: SessionWorktree[] = []
const worktreeSliceOwner = new WeakMap<readonly SessionWorktree[], string>()

/** Authoritative stores read by `sessionWorktreeOwnerKey` (tiles, session rows, owner hints,
 *  runtime bindings, and the primary gateway's generation/route for profile-only owners). */
export const SESSION_WORKTREE_OWNER_STORES = [
  $sessionTiles,
  $sessions,
  $cronSessions,
  $messagingSessions,
  $unlistedSessionOwnerRows,
  $sessionOwnerHintsVersion,
  $storedIdByRuntime,
  $activeSessionId,
  $selectedStoredSessionId,
  $runtimeSessionOwnersVersion,
  $primaryGatewayRoute,
  $primaryGatewayGeneration
] as const

/** Canonical owner identity for worktree request sharing, acceptance, and display fencing.
 *  Profile-only owners resolve against the window primary (or its pool) so they include the
 *  primary generation and serving route to prevent collisions across local/remote primary swaps. */
export function sessionWorktreeOwnerKey(sessionId: null | string | undefined): string {
  const owner = knownOwnerForSession(sessionId)

  if (!owner) {
    return ''
  }

  if (typeof owner === 'string') {
    const primary = $primaryGatewayRoute.get()

    return `profile:${owner}\0${$primaryGatewayGeneration.get()}\0${primary.connectionId ?? ''}\0${primary.mode ?? ''}`
  }

  return `${owner.connectionId}\0${owner.profile}\0${owner.targetProfile ?? ''}`
}

/** The owner key that published `rows`, when stamped via `setSessionWorktrees`. */
export function sessionWorktreesOwnerOf(rows: readonly SessionWorktree[] | undefined): string | undefined {
  return rows ? worktreeSliceOwner.get(rows) : undefined
}

/** Read a session's worktree rows fenced to `ownerKey`: returns empty when the stored slice
 *  was published by a different owner so stale cross-machine rows never display. */
export function readSessionWorktrees(
  sessionId: null | string | undefined,
  rowsBySession: Record<string, SessionWorktree[] | undefined> = $sessionWorktreesBySession.get(),
  ownerKey = sessionWorktreeOwnerKey(sessionId)
): SessionWorktree[] {
  if (!sessionId) {
    return EMPTY_WORKTREES
  }

  const rows = rowsBySession[sessionId]

  if (!rows) {
    return EMPTY_WORKTREES
  }

  const taggedOwner = worktreeSliceOwner.get(rows)

  if (taggedOwner !== undefined && taggedOwner !== ownerKey) {
    return EMPTY_WORKTREES
  }

  return rows
}

export function setSessionWorktrees(
  sessionId: string,
  rows: SessionWorktree[],
  ownerKey = sessionWorktreeOwnerKey(sessionId)
): void {
  const current = $sessionWorktreesBySession.get()
  const existing = current[sessionId]

  if (existing && worktreeSliceOwner.get(existing) === ownerKey && JSON.stringify(existing) === JSON.stringify(rows)) {
    return
  }

  const stamped = [...rows]
  worktreeSliceOwner.set(stamped, ownerKey)
  $sessionWorktreesBySession.set({ ...current, [sessionId]: stamped })
}

export function clearSessionWorktrees(sessionId: string): void {
  const current = $sessionWorktreesBySession.get()

  if (!(sessionId in current)) {
    return
  }

  const { [sessionId]: _removed, ...rest } = current
  $sessionWorktreesBySession.set(rest)
}

const trimSlash = (path: string): string => path.replace(/[\\/]+$/, '') || path

/** The gateway whose machine holds a session's checkouts when it is not the window's: its PRs and
 *  diffs are asked there. Undefined for a session on the window's own connection (any profile:
 *  profiles share the machine's git and `gh`) or with no known connection. */
export function sessionGitOwner(sessionId: null | string | undefined): GitOwnerRoute | undefined {
  const owner = knownOwnerForSession(sessionId)

  if (!isSessionOwnerRoute(owner) || owner.connectionId === (getApiRequestConnection() ?? 'local')) {
    return undefined
  }

  return { connectionId: owner.connectionId, profile: owner.targetProfile ?? owner.profile }
}

/** The PR a checkout's branch has, under the repo-level key the lookups write. */
export function sessionBranchPr(
  branch: Pick<SessionBranch, 'branch' | 'repo'>,
  prs: Record<string, HermesBranchPullRequest>,
  owner?: GitOwnerRoute
): HermesBranchPullRequest | undefined {
  return branch.branch ? prs[branchPrKey(ownedRepoKey(branch.repo, owner), branch.branch)] : undefined
}

/**
 * The conversation's live checkouts, one per folder: the composer's own folder
 * first, then each lane's in the order the backend first saw it. A subagent is
 * listed under the checkout it reached last: every lane starts in the folder
 * its parent gave it, and naming all twenty under that folder says nothing
 * (another checkout no lane ended in keeps the lanes that touched it). A checkout
 * whose PR merged or closed is finished work and drops out (a removed folder
 * is already gone from the backend's answer), so a 20-lane fan-out lists only
 * the lanes still in flight.
 */
export function liveSessionBranches(
  rows: readonly SessionWorktree[],
  prs: Record<string, HermesBranchPullRequest>,
  folder?: { branch: null | string; path: string },
  owner?: GitOwnerRoute
): SessionBranch[] {
  const byPath = new Map<string, SessionBranch>()
  const passedThrough = new Map<string, SessionLane[]>()
  const lastPath = new Map<string, string>()

  for (const row of rows) {
    if (row.subagent_id) {
      lastPath.set(row.subagent_id, trimSlash(row.path))
    }
  }

  // The composer's folder can sit inside a checkout (a chat started in `repo/src`): it is that
  // checkout's row, not a second branch of its own (see `checkoutOf`).
  const folderPath = folder?.path ? checkoutOf(trimSlash(folder.path), folder.branch, rows) : null

  if (folder && folderPath) {
    byPath.set(folderPath, { branch: folder.branch, lanes: [], path: folderPath, repo: folderPath })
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
    const lane = { goal: row.goal ?? null, subagentId }
    const lanes = subagentId && lastPath.get(subagentId) !== path ? (passedThrough.get(path) ?? []) : entry.lanes

    if (!lanes.some(known => known.subagentId === subagentId)) {
      lanes.push(lane)
    }

    if (lanes !== entry.lanes) {
      passedThrough.set(path, lanes)
    }

    byPath.set(path, entry)
  }

  return (
    [...byPath.values()]
      // The composer's own folder with no lane of its own is the chat's ("This chat").
      .map(entry =>
        entry.lanes.length || entry.path === folderPath
          ? entry
          : { ...entry, lanes: passedThrough.get(entry.path) ?? [] }
      )
      .filter(entry => {
        const bucket = pullRequestBucket(sessionBranchPr(entry, prs, owner))

        return bucket !== 'merged' && bucket !== 'closed'
      })
  )
}

/** The recorded checkout *folder* belongs to: its own path, or the deepest recorded ancestor with
 *  the same branch checked out. Git checks a branch out in one worktree at a time, so a matching branch
 *  means the same checkout; a linked worktree nested under its repo (`repo/.worktrees/x`) has another
 *  branch and stays its own row. A detached folder only matches its exact path. */
function checkoutOf(folder: string, branch: null | string, rows: readonly SessionWorktree[]): string {
  let best: null | string = null

  for (const row of rows) {
    const path = trimSlash(row.path)
    const inside = folder.startsWith(`${path}/`) || folder.startsWith(`${path}\\`)

    if (folder === path) {
      return path
    }

    if (inside && branch && row.branch === branch && (!best || path.length > best.length)) {
      best = path
    }
  }

  return best ?? folder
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
