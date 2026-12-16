// Project instructions: what a new chat in each of a project's folders loads, and a revision-checked
// edit of a folder's own .hermes.md. The backend is the authority (it reads the files with the prompt
// builder's own discovery walk), so this store only holds the open dialog and the last read.
import { JsonRpcGatewayError, type ProjectInstructionFile, type ProjectInstructionsResult } from '@hermes/shared'
import { atom } from 'nanostores'

import { requestGatewayForAgent } from './gateway'
import { activeProjectsContext, projectParams } from './projects'

/** Error codes `projects.save_instructions` answers (tui_gateway/methods_projects.py). */
export const INSTRUCTIONS_STALE = 5067

/** The machine and agent that own the project. Absent = the active gateway's profile (classic sidebar). */
export interface ProjectInstructionsOwner {
  connectionId: null | string
  profile: string
}

export interface ProjectInstructionsDialogState {
  projectId: string
  name: string
  owner?: ProjectInstructionsOwner
}

export const $projectInstructionsDialog = atom<null | ProjectInstructionsDialogState>(null)

export function openProjectInstructions(project: { id: string; name: string }, owner?: ProjectInstructionsOwner): void {
  $projectInstructionsDialog.set({ name: project.name, projectId: project.id, ...(owner ? { owner } : {}) })
}

/** Sends to the project's own machine and agent; without an owner, to the active project context. */
async function requestForProject<T>(
  method: string,
  params: Record<string, unknown>,
  owner?: ProjectInstructionsOwner
): Promise<T> {
  if (owner) {
    return requestGatewayForAgent<T>(owner.connectionId, owner.profile, method, { ...params, profile: owner.profile })
  }

  const context = await activeProjectsContext()

  return context.gateway.request<T>(method, projectParams(params, context.profile))
}

export function closeProjectInstructions(): void {
  $projectInstructionsDialog.set(null)
}

export async function loadProjectInstructions(
  projectId: string,
  owner?: ProjectInstructionsOwner
): Promise<ProjectInstructionsResult> {
  return requestForProject<ProjectInstructionsResult>('projects.instructions', { id: projectId }, owner)
}

/** Saves only while `revision` still matches the file on disk; a stale save throws with code 5067. */
export async function saveProjectInstructions(
  projectId: string,
  folder: string,
  content: string,
  revision: string,
  owner?: ProjectInstructionsOwner
): Promise<ProjectInstructionFile> {
  const result = await requestForProject<{ editable: ProjectInstructionFile }>(
    'projects.save_instructions',
    { content, id: projectId, path: folder, revision },
    owner
  )

  return result.editable
}

export function isStaleInstructionsError(error: unknown): boolean {
  return error instanceof JsonRpcGatewayError && error.code === INSTRUCTIONS_STALE
}
