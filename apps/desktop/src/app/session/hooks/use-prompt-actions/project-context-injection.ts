// Project context handoff: when a new chat is created inside a Hermes project, prepend the
// project's bounded "Project context" note (the row's `description`, edited explicitly in the
// project dialog) to the user's first prompt, so the fresh session continues from the durable
// project state — goal, constraints, decisions, status — without copying an old transcript.
//
// The note is user-authored reference data: injected verbatim inside labelled tags, never
// auto-summarized, never silently overwritten, and the user's own prompt text is untouched.

import { NO_PROJECT_ID } from '@/app/chat/sidebar/projects/workspace-groups'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import { clearPendingProjectContext, pendingProjectContext, resolveFreshDraftCwd } from '@/store/fresh-draft-cwd'
import { $pendingPortalProjectForNewChat, $portalAgentProjects, agentPortalProjectsFor } from '@/store/portal-projects'
import { projectForCwd } from '@/store/project-cwd-match'
import { $projectScope } from '@/store/project-scope'
import { $projectTree } from '@/store/project-tree'
import { $projects } from '@/store/projects'
import { formatProjectSourcesIndex, projectSourcesFor, type ProjectSource } from '@/store/project-sources'
import { $newChatWorkspaceTarget } from '@/store/session'

export const PROJECT_CONTEXT_TAG = 'project-context'

// A pasted transcript must not balloon every future prompt of the project.
export const PROJECT_CONTEXT_MAX_CHARS = 8_000

/** Format the note and the project's source index for injection. Empty or
 *  whitespace-only notes and empty source lists inject nothing; a project with
 *  only sources still hands off its index. */
export function formatProjectContextInjection(note: null | string | undefined, sources: ProjectSource[] = []): string {
  const trimmed = (note ?? '').trim()
  let noteBlock = ''

  if (trimmed) {
    const bounded =
      trimmed.length > PROJECT_CONTEXT_MAX_CHARS
        ? `${trimmed.slice(0, PROJECT_CONTEXT_MAX_CHARS).trimEnd()}\n…[truncated]`
        : trimmed

    noteBlock = `<${PROJECT_CONTEXT_TAG}>\n${bounded}\n</${PROJECT_CONTEXT_TAG}>`
  }

  return [noteBlock, formatProjectSourcesIndex(sources)].filter(Boolean).join('\n\n')
}

export function hasExplicitHomeTarget(): boolean {
  const target = $newChatWorkspaceTarget.get()

  return target === null || (target === undefined && $projectScope.get() === NO_PROJECT_ID)
}

/** Folder drafts resolve by cwd. Explicit projects resolve after session creation. */
export function resolveProjectContextInjection(): string {
  if ($pendingPortalProjectForNewChat.get()?.backend) {
    return ''
  }

  const cwd = resolveFreshDraftCwd()
  const project = cwd ? projectForCwd($projectTree.get(), cwd) : null

  if (!project) {
    return ''
  }

  return formatProjectContextInjection(
    $projects.get().find(candidate => candidate.id === project.id)?.description,
    projectSourcesFor(project.id)
  )
}

function matchingPendingProjectContext(storedId: string, destination: AgentSidebarOwner) {
  const draft = pendingProjectContext(storedId)

  return draft && agentSidebarKey(draft.owner) === agentSidebarKey(destination) ? draft : undefined
}

export function resolvePendingProjectContext(storedId: string, destination: AgentSidebarOwner): string {
  const draft = matchingPendingProjectContext(storedId, destination)
  const projects = draft ? agentPortalProjectsFor($portalAgentProjects.get(), draft.owner).projects : []
  const project = draft ? projects.find(candidate => candidate.id === draft.projectId) : undefined

  return formatProjectContextInjection(
    project?.description,
    project && draft ? projectSourcesFor(project.id, draft.owner) : []
  )
}

export function finishPendingProjectContext(storedId: string, destination: AgentSidebarOwner): void {
  if (matchingPendingProjectContext(storedId, destination)) {
    clearPendingProjectContext(storedId)
  }
}

/** Prepend the project note block to the first message of a new chat, keeping the user's
 *  text exactly as typed. No note → the text unchanged. */
export function withProjectContext(text: string, noteBlock: string): string {
  return noteBlock ? `${noteBlock}\n\n${text}` : text
}
