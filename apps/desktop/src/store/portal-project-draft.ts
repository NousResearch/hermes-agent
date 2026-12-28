import { atom } from 'nanostores'

import { agentSidebarKey, type AgentSidebarOwner } from './agent-sidebar-preferences'
import { matchActiveFolderPortalProject } from './portal-project-folder-match'
import {
  $pendingPortalProjectForNewChat,
  $portalAgentProjects,
  agentPortalProjectsFor,
  clearPendingPortalProjectNewChat
} from './portal-projects'
import { $activeGatewayProfile, $newChatProfile, normalizeProfileKey, resolveNewChatOwnerRoute } from './profile'
import { $freshDraftKey } from './session'

/** The unsent chat was pointed at `folder` outside the project controls: a folder another project owns
 *  ends the armed filing, so the chat is never filed in one project while working in another's folder. */
export function releasePendingPortalProjectForFolder(owner: AgentSidebarOwner, folder: string): void {
  const pending = $pendingPortalProjectForNewChat.get()

  if (!pending || agentSidebarKey(pending.owner) !== agentSidebarKey(owner)) {
    return
  }

  const match = matchActiveFolderPortalProject(
    agentPortalProjectsFor($portalAgentProjects.get(), owner).projects,
    [folder]
  )

  if (match && match !== pending.projectId) {
    clearPendingPortalProjectNewChat()
  }
}

// Project changes still running for an unsent chat, by `draftChatKey`. A send waits for its own chat's, so it
// never goes out with one project shown and the previous folder in use.
const changes = new Map<string, Promise<unknown>>()

/** Main's sessionless draft by its lifecycle key, a tab by its runtime id. */
export const draftChatKey = (runtimeId?: null | string): string => runtimeId || `draft:${$freshDraftKey.get()}`

export const draftProjectChanging = (key: string): boolean => changes.has(key)

export async function trackDraftProjectChange(key: string, change: Promise<unknown>): Promise<void> {
  const job = Promise.allSettled([changes.get(key), change])
  changes.set(key, job)
  await job

  if (changes.get(key) === job) {
    changes.delete(key)
  }
}

/** Settles with the chat's running change; undefined when there is none. */
export const draftProjectSettled = (key: string): Promise<unknown> | undefined => changes.get(key)

/** Whose folder main's draft was last given on its composer. */
export const $composerDraftOwner = atom<null | { draftKey: string; ownerKey: string }>(null)

/** The agent main's next chat goes to right now. */
export function mainDraftOwnerKey(): string {
  const route = resolveNewChatOwnerRoute()
  const fallback = $newChatProfile.get() || $activeGatewayProfile.get()

  return agentSidebarKey({
    connectionId: route?.connectionId ?? null,
    profile: normalizeProfileKey(route?.targetProfile || route?.profile || fallback)
  })
}
