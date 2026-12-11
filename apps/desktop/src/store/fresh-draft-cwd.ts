import { NO_PROJECT_ID } from '@/app/chat/sidebar/projects/workspace-groups'
import { $projectScope } from '@/store/project-scope'
import { resolveNewSessionCwd } from '@/store/projects'
import { $currentCwd, $newChatWorkspaceTarget, type NewChatWorkspaceTarget } from '@/store/session'

// The folder main's sessionless draft is in: the cwd its first send creates the
// session with. A one-shot target wins (null = Home, a string = that folder),
// Home scope stays detached, else the live workspace, else the new-chat default.
// Inputs default to the live atoms; a subscribed hook passes its own snapshot.
export function resolveFreshDraftCwd(
  target: NewChatWorkspaceTarget = $newChatWorkspaceTarget.get(),
  liveCwd: string = $currentCwd.get(),
  scope: string = $projectScope.get(),
  profile?: string
): string {
  if (target === null || (target === undefined && scope === NO_PROJECT_ID)) {
    return ''
  }

  if (typeof target === 'string') {
    return target.trim()
  }

  return liveCwd.trim() || resolveNewSessionCwd(profile)
}

// The folder each draft tab was opened in, as requested ('' = Home). The gateway
// answers a Home create with its own fallback folder, which can sit inside a
// project, so a tab's live cwd cannot tell a Home draft from a project draft.
const requestedTabFolders = new Map<string, string>()

export function noteDraftTabFolder(storedSessionId: string, cwd: string): void {
  requestedTabFolders.set(storedSessionId, cwd.trim())
}

/** The folder a draft tab was opened in this run; undefined for a tab opened elsewhere. */
export function draftTabFolder(storedSessionId: string): string | undefined {
  return requestedTabFolders.get(storedSessionId)
}
