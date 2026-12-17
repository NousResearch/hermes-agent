// A worktree refused because its folder already holds files and is not a Git
// repository: Electron (electron/git-worktree-ops.ts) rejects with
// "worktree_needs_git_init: {detail}", the REST mirror (hermes_cli/web_git.py)
// with HTTP "409: {"detail": {...}}". Making the user's folder a repo is their
// call, so nothing is created until they agree; Cancel leaves the folder as is.
import { translateNow } from '@/i18n'
import { confirm } from '@/store/confirm'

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
