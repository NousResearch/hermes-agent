import { atom } from 'nanostores'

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

// The folder the client last asked each tab to work in ('' = Home), by runtime id:
// written when the tab is created and whenever its folder is changed. A Home
// tab's live cwd is the gateway's fallback folder, which can sit inside a
// project, so the live cwd alone cannot tell a Home draft from a project draft.
export const $draftTabFolders = atom<Readonly<Record<string, string>>>({})

// The default folder a tab's older gateway refused, so the tab is in Home instead. A "+" that names no
// folder asks for that default again, and goes back to this tab rather than stacking another blank one.
const refusedDefaults = new Map<string, string>()

export function noteDraftTabFolder(runtimeId: string, cwd: string, refusedDefault = ''): void {
  $draftTabFolders.set({ ...$draftTabFolders.get(), [runtimeId]: cwd.trim() })

  if (refusedDefault) {
    refusedDefaults.set(runtimeId, refusedDefault)
  } else {
    refusedDefaults.delete(runtimeId)
  }
}

export const refusedDefaultFolder = (runtimeId: string): string | undefined => refusedDefaults.get(runtimeId)

/** The folder a tab was last asked to use in this run; undefined for a tab set up elsewhere. */
export function draftTabFolder(
  runtimeId: string | undefined,
  folders: Readonly<Record<string, string>> = $draftTabFolders.get()
): string | undefined {
  return runtimeId ? folders[runtimeId] : undefined
}
