// `.worktreeinclude` inputs around Desktop worktree creation: the preview the
// New worktree dialog shows before creating, and the notice after it.

import type { HermesWorktreeInclude } from '@/global'
import { translateNow } from '@/i18n'
import { desktopGit, type GitOwnerRoute } from '@/lib/desktop-git'
import { notify } from '@/store/notifications'

// The `.worktreeinclude` candidates a new worktree of `repoPath` would get, for
// the New worktree dialog. Empty when there is nothing to preview or the repo
// lives on another gateway (that backend has no preview; it still holds
// credential-like files back).
export async function previewWorktreeInputs(repoPath: string, owner?: GitOwnerRoute): Promise<HermesWorktreeInclude[]> {
  const preview = owner ? undefined : desktopGit()?.worktreeIncludePreview

  if (!preview || !repoPath) {
    return []
  }

  try {
    return await preview(repoPath)
  } catch {
    return []
  }
}

// The new tree is a valid checkout but may lack the ignored inputs its tests
// need (`.worktreeinclude`): say which are absent and which were held back.
export function notifyWorktreeInputs(includes?: HermesWorktreeInclude[]): void {
  const paths = (action: HermesWorktreeInclude['action']) =>
    (includes ?? []).filter(item => item.action === action).map(item => item.path)

  for (const [key, list] of [
    ['sidebar.projects.worktreeInputsMissing', paths('missing')],
    ['sidebar.projects.worktreeInputsReview', paths('review')]
  ] as const) {
    if (list.length) {
      notify({ kind: 'warning', message: translateNow(key, list.join(', ')) })
    }
  }
}
