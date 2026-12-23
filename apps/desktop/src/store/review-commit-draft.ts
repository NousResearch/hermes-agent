import { atom, computed } from 'nanostores'

import { desktopFsCacheKey } from '@/lib/desktop-fs'

import { $reviewScopeCwd } from './review'
import { $connection, $currentCwd } from './session'

// Unsent commit messages, one per repository. The review pane is rebuilt whenever it closes or the
// focused chat moves to another folder, so text held in the component was lost, and a pane re-pointed
// at another worktree without a rebuild carried one repository's message into the other's commit.
const $commitDrafts = atom<Record<string, string>>({})

/** The repository on screen: the same path on two machines is two repositories. */
export const $commitDraftKey = computed([$connection, $reviewScopeCwd, $currentCwd], (connection, scopeCwd, cwd) =>
  JSON.stringify([desktopFsCacheKey(connection), scopeCwd?.trim() || cwd?.trim() || ''])
)

export const $commitDraft = computed([$commitDrafts, $commitDraftKey], (drafts, key) => drafts[key] ?? '')

export function setCommitDraft(key: string, message: string): void {
  const { [key]: _previous, ...rest } = $commitDrafts.get()

  $commitDrafts.set(message ? { ...rest, [key]: message } : rest)
}

/** Drop the draft a commit used, unless it was edited while the commit ran. */
export function clearCommittedDraft(key: string, committed: string): void {
  if ($commitDrafts.get()[key] === committed) {
    setCommitDraft(key, '')
  }
}
