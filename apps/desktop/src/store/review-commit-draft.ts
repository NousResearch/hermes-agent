import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { atom, computed } from 'nanostores'

import type { HermesConnection } from '@/global'

import { $reviewScopeCwd } from './review'
import { $connection, $currentCwd } from './session'

// Unsent commit messages, one per repository. The review pane is rebuilt whenever it closes or the
// focused chat moves to another folder, so text held in the component was lost, and a pane re-pointed
// at another worktree without a rebuild carried one repository's message into the other's commit.
const $commitDrafts = atom<Record<string, string>>({})

let lastMachine: string = LOCAL_CONNECTION_ID

/** The machine a connection reaches, whatever profile or local port it uses. Null is a reconnect
 *  in progress, so it stays the last machine. */
function machineOf(connection: HermesConnection | null): string {
  if (connection) {
    const local = connection.launcher || (connection.mode ?? 'local') === 'local'
    const remote =
      connection.remoteKind === 'ssh' ? connection.remoteIdentity || connection.remoteHost : connection.baseUrl

    lastMachine = connection.connectionId || (local ? LOCAL_CONNECTION_ID : remote || '')
  }

  return lastMachine
}

/** The repository on screen: the same path on two machines is two repositories. */
export const $commitDraftKey = computed([$connection, $reviewScopeCwd, $currentCwd], (connection, scopeCwd, cwd) =>
  JSON.stringify([machineOf(connection), scopeCwd?.trim() || cwd?.trim() || ''])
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
