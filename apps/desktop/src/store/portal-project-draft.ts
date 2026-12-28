import { agentSidebarKey, type AgentSidebarOwner } from './agent-sidebar-preferences'
import { matchActiveFolderPortalProject } from './portal-project-folder-match'
import {
  $pendingPortalProjectForNewChat,
  $portalAgentProjects,
  agentPortalProjectsFor,
  clearPendingPortalProjectNewChat
} from './portal-projects'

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
