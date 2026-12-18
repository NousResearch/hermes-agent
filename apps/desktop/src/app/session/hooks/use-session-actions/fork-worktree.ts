import type { Translations } from '@/i18n/types'
import { notify } from '@/store/notifications'
import { refreshWorktrees } from '@/store/projects'
import type { SessionCreateResponse } from '@/types/hermes'

import { branchThroughRowId } from './branch-boundary'
import type { BranchMessage } from './utils'

type DesktopCopy = Translations['desktop']

interface BranchRequestInput {
  branchCount?: number
  branchMessages: BranchMessage[]
  copy: DesktopCopy
  key: string
  sourceSessionId: null | string
  worktree?: boolean
}

// `session.branch` / `session.branch_whole` params for a live source chat.
export const branchRequestParams = ({
  branchCount,
  branchMessages,
  copy,
  key,
  sourceSessionId,
  worktree
}: BranchRequestInput) => ({
  session_id: sourceSessionId,
  // Stable per-attempt key: a lost-response retry of session.branch /
  // session.branch_whole returns the SAME child (#65410).
  idempotency_key: key,
  ...(branchCount !== undefined ? { count: branchCount, through_message_id: branchThroughRowId(branchMessages) } : {}),
  ...forkWorktreeFields(worktree, sourceSessionId, copy)
})

interface StoredBranchInput {
  cwd?: string
  key: string
  parentStoredId: null | string
  profile?: null | string
}

// `session.create` / `session.branch_stored` params when there is no live source chat.
export const storedBranchParams = ({ cwd, key, parentStoredId, profile }: StoredBranchInput) => ({
  cols: 96,
  source: 'desktop',
  ...(cwd && { cwd }),
  ...(profile ? { profile } : {}),
  ...(parentStoredId && { parent_session_id: parentStoredId }),
  // Stable per-attempt key: a backend retry after a lost response
  // returns the SAME child instead of spawning a duplicate (#65410).
  idempotency_key: key
})

// The branch fields of a fork into its own checkout: the backend makes it BEFORE the child and
// refuses the branch when it can't, so a failed checkout never leaves a fork writing in this folder.
// Only a live source chat can ask for one (the stored-history fallback has no parent folder).
export function forkWorktreeFields(
  worktree: boolean | undefined,
  sourceSessionId: null | string | undefined,
  copy: DesktopCopy
): { worktree?: true } {
  if (!worktree) {
    return {}
  }

  if (!sourceSessionId) {
    throw new Error(copy.forkWorktreeNeedsLiveChat)
  }

  return { worktree: true }
}

// A whole-chat branch has its own method; a worktree fork always goes through `session.branch`.
export const branchMethodFor = (branchCount: number | undefined, worktree: boolean | undefined) =>
  branchCount === undefined && !worktree ? 'session.branch_whole' : 'session.branch'

// Tell the user where the fork lives and which commit it starts from.
export function announceForkWorktree(branched: SessionCreateResponse, copy: DesktopCopy): void {
  const tree = branched.worktree

  if (!tree) {
    return
  }

  refreshWorktrees()
  notify({
    kind: 'success',
    title: copy.forkWorktreeDone,
    message: copy.forkWorktreeDetail(tree.branch, tree.source_branch ?? null, tree.base_sha.slice(0, 7), tree.dirty)
  })
}
