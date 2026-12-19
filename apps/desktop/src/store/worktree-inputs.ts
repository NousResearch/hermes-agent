// `.worktreeinclude` inputs around Desktop worktree creation: the preview the
// New worktree dialog shows before creating, and the notice after it.

import type { HermesWorktreeInclude } from '@/global'
import { translateNow } from '@/i18n'
import { desktopGit, type GitOwnerRoute } from '@/lib/desktop-git'
import { notify } from '@/store/notifications'

// The `.worktreeinclude` candidates a new worktree of `repoPath` branched from
// `base` (HEAD when empty) would get, for the New worktree dialog. Empty when there is nothing to preview or the repo
// lives on another gateway (that backend has no preview; it still holds
// credential-like files back).
export async function previewWorktreeInputs(
  repoPath: string,
  owner?: GitOwnerRoute,
  base?: string
): Promise<HermesWorktreeInclude[]> {
  const preview = owner ? undefined : desktopGit()?.worktreeIncludePreview

  if (!preview || !repoPath) {
    return []
  }

  try {
    return await preview(repoPath, base || undefined)
  } catch {
    return []
  }
}

// The new tree is a valid checkout but may lack the ignored inputs its tests
// need (`.worktreeinclude`): say which are absent, which were held back, and
// which failed to be placed (a failed write never passes silently). Persistent:
// creating the tree opens a fresh chat, whose `clearNotifications()` would
// otherwise wipe the notice before it paints; the user dismisses it.
export function notifyWorktreeInputs(includes?: HermesWorktreeInclude[]): void {
  const items = includes ?? []
  const paths = (match: (item: HermesWorktreeInclude) => boolean) => items.filter(match).map(item => item.path)

  // One card: the toast stack shows only its newest card, so separate toasts hid
  // all but one of these lines behind a "+N more".
  const lines = (
    [
      ['sidebar.projects.worktreeInputsMissing', paths(item => item.action === 'missing')],
      ['sidebar.projects.worktreeInputsReview', paths(item => item.action === 'review')],
      ['sidebar.projects.worktreeInputsFailed', paths(item => item.action === 'skip' && item.reason === 'failed')]
    ] as const
  )
    .filter(([, list]) => list.length)
    .map(([key, list]) => translateNow(key, list.join(', ')))

  if (lines.length) {
    notify({
      kind: 'warning',
      title: translateNow('sidebar.projects.worktreeInputsHeading'),
      message: lines.map(line => (/[.!?。]$/.test(line) ? line : `${line}.`)).join(' '),
      persistent: true
    })
  }
}
