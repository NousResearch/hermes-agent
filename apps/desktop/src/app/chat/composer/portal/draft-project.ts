import { applyFreshDraftWorkspace } from '@/app/session/hooks/use-session-actions/fresh-draft-workspace'
import { noteNewChatProject } from '@/app/session/hooks/use-session-actions/pending-project-create'
import { settleDraftFolder } from '@/app/session/workspace-session-target'
import { pathLeaf } from '@/lib/display-path'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import { noteDraftTabFolder } from '@/store/fresh-draft-cwd'
import { $composerDraftOwner } from '@/store/portal-project-draft'
import { matchActiveFolderPortalProject } from '@/store/portal-project-folder-match'
import {
  $portalAgentProjects,
  activePortalProjects,
  agentPortalProjectsFor,
  armPortalProjectNewChat,
  clearPendingPortalProjectNewChat,
  PORTAL_PROJECT_NAME_MAX,
  type PortalProject
} from '@/store/portal-projects'
import {
  createPortalProjectSynced,
  moveSessionToPortalProjectSynced,
  moveWorkspaceSession,
  syncPortalAgentProjects
} from '@/store/portal-projects-sync'
import { $activeSessionId, $freshDraftKey, $sessions, setCurrentBranch } from '@/store/session'
import { writeSessionState } from '@/store/session-states'

/** An unsent chat: main's sessionless draft (no `storedId`), or a tab whose session exists but has no turn. */
export interface DraftChat {
  owner: AgentSidebarOwner
  runtimeId?: null | string
  storedId?: null | string
}

/** File an unsent chat in `project` (null: none) and point it at `folder`, by default the project's own. The
 *  composer's text and attachments are never touched. Main's draft takes both with its first send; a tab's session
 *  already exists, so its machine is asked now and a refusal throws with nothing filed. */
export async function applyDraftProject(
  chat: DraftChat,
  project: null | PortalProject,
  folder: null | string = project?.path ?? null
): Promise<void> {
  const { owner, runtimeId, storedId } = chat

  if (!storedId) {
    applyFreshDraftWorkspace({ workspaceTarget: folder })

    $composerDraftOwner.set({ detached: !project, draftKey: $freshDraftKey.get(), ownerKey: agentSidebarKey(owner) })

    if (folder) {
      settleDraftFolder(owner, folder, () => Boolean($activeSessionId.get()))
    } else {
      setCurrentBranch('')
    }

    if (project) {
      armPortalProjectNewChat(
        owner,
        project.id,
        $sessions.get().map(row => row.id),
        null,
        { backend: Boolean(project.backend), fromComposer: true }
      )
    } else {
      clearPendingPortalProjectNewChat()
    }

    return
  }

  if (folder) {
    await moveWorkspaceSession(owner, storedId, folder)

    if (runtimeId) {
      noteDraftTabFolder(runtimeId, folder)
      writeSessionState(runtimeId, state => ({ ...state, cwd: folder }), storedId)
    }
  }

  // An older gateway files by folder, so it is handed the folder chosen, not the project's own.
  const filed = await moveSessionToPortalProjectSynced(
    owner,
    storedId,
    project && { backend: project.backend, id: project.id, path: folder },
    { detach: true }
  )

  if (filed) {
    noteNewChatProject(storedId, project?.id ?? null)
  }
}

/** The project a picked folder belongs to, created from the folder's name when no project holds it yet. Null when
 *  the create failed (already reported). */
export async function projectForFolder(owner: AgentSidebarOwner, folder: string): Promise<null | PortalProject> {
  // An agent just connected has no list yet, and every folder would look unclaimed.
  await syncPortalAgentProjects(owner)
  const projects = activePortalProjects(agentPortalProjectsFor($portalAgentProjects.get(), owner).projects)
  const existing = matchActiveFolderPortalProject(projects, [folder])

  if (existing) {
    return projects.find(project => project.id === existing) ?? null
  }

  const leaf = pathLeaf(folder) || folder
  const taken = projects.some(project => project.name.trim().toLowerCase() === leaf.toLowerCase())
  const parent = pathLeaf(folder.replace(/[/\\]+[^/\\]*[/\\]*$/, ''))
  const name = (taken && parent ? `${leaf} (${parent})` : leaf).slice(0, PORTAL_PROJECT_NAME_MAX)

  return (await createPortalProjectSynced(owner, name, { folder }))?.project ?? null
}
