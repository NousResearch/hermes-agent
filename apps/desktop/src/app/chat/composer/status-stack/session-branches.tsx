import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { PrTag } from '@/app/chat/pr-tag'
import { Codicon } from '@/components/ui/codicon'
import { DiffCount } from '@/components/ui/diff-count'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import type { HermesRepoStatus } from '@/global'
import { useI18n } from '@/i18n'
import { desktopGitFor, type GitOwnerRoute } from '@/lib/desktop-git'
import { displayPath, pathLeaf } from '@/lib/display-path'
import { useSessionSlice } from '@/lib/use-session-slice'
import { registerRepoStatusCwd, repoStatusForCwd } from '@/store/coding-status'
import { $pullRequestsByBranch } from '@/store/pull-requests'
import {
  $sessionWorktreesBySession,
  liveSessionBranches,
  type SessionBranch,
  sessionBranchPr,
  sessionGitOwner
} from '@/store/session-worktrees'

import { useSessionWorktrees } from './use-session-worktrees'

interface SessionBranchesChipProps {
  /** The branch checked out in the composer's own folder (the row's subject). */
  folderBranch: null | string
  folderPath: string | undefined
  sessionId: null | string | undefined
}

/**
 * "N branches" beside the coding row's folder when the conversation works in
 * more than one checkout (a subagent per worktree, say). The row stays the
 * folder's tool; the chip opens the list of every live checkout: folder,
 * branch, which lane works there, its PR and its uncommitted +/-. One checkout
 * renders nothing, so a plain chat's row is unchanged.
 */
export function SessionBranchesChip({ folderBranch, folderPath, sessionId }: SessionBranchesChipProps) {
  const { t } = useI18n()
  const s = t.statusStack.coding
  useSessionWorktrees(sessionId)
  const rows = useSessionSlice($sessionWorktreesBySession, sessionId ?? null)
  const prs = useStore($pullRequestsByBranch)
  // Another gateway's session: its checkouts, PRs and diffs are on that machine.
  const owner = sessionGitOwner(sessionId)

  const branches = liveSessionBranches(
    rows,
    prs,
    folderPath ? { branch: folderBranch, path: folderPath } : undefined,
    owner
  )

  if (branches.length <= 1) {
    return null
  }

  return (
    <Popover>
      <PopoverTrigger asChild>
        <button
          className="flex shrink-0 items-center gap-0.5 rounded-sm px-1 text-[0.68rem] leading-4 text-muted-foreground/90 hover:bg-(--ui-bg-tertiary) hover:text-foreground"
          data-slot="coding-status-branches"
          type="button"
        >
          {s.sessionBranches(branches.length)}
          <Codicon name="chevron-down" size="0.7rem" />
        </button>
      </PopoverTrigger>
      <PopoverContent align="start" className="w-96 p-1" side="top">
        <div className="px-2 pt-1 pb-1.5 text-[0.625rem] font-semibold tracking-wider text-(--ui-text-tertiary) uppercase">
          {s.sessionBranchesTitle}
        </div>
        <ul className="max-h-[40vh] overflow-y-auto" data-slot="coding-status-branch-list">
          {branches.map(branch => (
            <SessionBranchItem branch={branch} key={branch.path} owner={owner} />
          ))}
        </ul>
      </PopoverContent>
    </Popover>
  )
}

/** A checkout's uncommitted +/-, probed only while the list is open (the content unmounts on close):
 *  the window's shared status store, or the owning gateway's git for another gateway's checkout. */
function useCheckoutStatus(path: string, owner: GitOwnerRoute | undefined): HermesRepoStatus | null {
  const local = useStore(repoStatusForCwd(owner ? undefined : path))
  const [owned, setOwned] = useState<HermesRepoStatus | null>(null)
  const ownerConnection = owner?.connectionId
  const ownerProfile = owner?.profile

  useEffect(() => {
    if (!ownerConnection || !ownerProfile) {
      return registerRepoStatusCwd(path)
    }

    let cancelled = false

    void desktopGitFor({ connectionId: ownerConnection, profile: ownerProfile })
      ?.repoStatus(path)
      .then(status => !cancelled && setOwned(status))
      .catch(() => undefined)

    return () => {
      cancelled = true
    }
  }, [path, ownerConnection, ownerProfile])

  return owner ? owned : local
}

function SessionBranchItem({ branch, owner }: { branch: SessionBranch; owner?: GitOwnerRoute }) {
  const { t } = useI18n()
  const s = t.statusStack.coding
  const pr = sessionBranchPr(branch, useStore($pullRequestsByBranch), owner)
  const status = useCheckoutStatus(branch.path, owner)

  const lanes =
    branch.lanes.length === 0
      ? s.mainLane
      : branch.lanes.map(lane => (lane.subagentId ? lane.goal || lane.subagentId : s.mainLane)).join(', ')

  return (
    <li
      className="flex min-w-0 flex-col gap-0.5 rounded-md px-2 py-1.5 hover:bg-(--ui-bg-tertiary)"
      data-slot="coding-status-branch"
    >
      <div className="flex min-w-0 items-center gap-1.5">
        <span className="max-w-[40%] shrink-0 truncate text-xs font-medium text-foreground/85" title={branch.path}>
          {pathLeaf(branch.path)}
        </span>
        {pr && <PrTag pr={pr} />}
        <span className="min-w-0 truncate text-xs text-muted-foreground/92" title={displayPath(branch.path)}>
          {branch.branch || s.detached}
        </span>
        {status && (status.added > 0 || status.removed > 0) && (
          <DiffCount added={status.added} className="ml-auto text-[0.68rem]" removed={status.removed} />
        )}
      </div>
      <span className="truncate text-[0.66rem] text-(--ui-text-tertiary)" title={lanes}>
        {lanes}
      </span>
    </li>
  )
}
