// A worktree refused because its folder already holds files and is not a Git
// repository: Electron (electron/git-worktree-ops.ts) rejects with
// "worktree_needs_git_init: {detail}", the REST mirror (hermes_cli/web_git.py)
// with HTTP "409: {"detail": {...}}". Making the user's folder a repo is their
// call, so nothing is created until they agree; Cancel leaves the folder as is.
import { translateNow } from '@/i18n'
import { desktopFsProfile, isDesktopFsRemoteMode } from '@/lib/desktop-fs'
import type { GitOwnerRoute } from '@/lib/desktop-git'
import { ambientRequestScope, confirm } from '@/store/confirm'

import { worktreeRefusalDetail } from './worktree-low-disk'

export interface WorktreeNeedsGitInit {
  code: 'worktree_needs_git_init'
  path: string
}

/** The refusal an error carries, or null for any other failure. */
export function worktreeNeedsGitInitOf(error: unknown): null | WorktreeNeedsGitInit {
  const detail = worktreeRefusalDetail(error)

  return detail?.code === 'worktree_needs_git_init' && typeof detail.path === 'string'
    ? { code: 'worktree_needs_git_init', path: detail.path }
    : null
}

/** Ask whether to make the folder a Git repository. True only on "Initialize Git". */
export function confirmGitInit(refusal: WorktreeNeedsGitInit): Promise<boolean> {
  return confirm({
    title: translateNow('sidebar.projects.gitInitTitle'),
    description: translateNow('sidebar.projects.gitInitBody'),
    details: [{ label: translateNow('sidebar.projects.gitInitFolder'), value: refusal.path }],
    confirmLabel: translateNow('sidebar.projects.gitInitConfirm'),
    cancelLabel: translateNow('common.cancel')
  })
}

/** Where a worktree request goes: the named owner gateway, or the window's own git (Electron, or the
 *  ambient gateway's /api/git in remote mode). A consent answer only covers the route it was asked on. */
export function gitRouteOf(owner?: GitOwnerRoute): string {
  return owner
    ? `owner\0${owner.connectionId}\0${owner.profile}`
    : `window\0${isDesktopFsRemoteMode()}\0${desktopFsProfile() ?? ''}\0${ambientRequestScope()}`
}
