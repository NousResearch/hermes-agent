// Project instructions: what a new chat in each of a project's folders loads, and a revision-checked
// edit of a folder's own .hermes.md. The backend is the authority (it reads the files with the prompt
// builder's own discovery walk), so this store only holds the open dialog and the last read.
import { JsonRpcGatewayError, type ProjectInstructionFile, type ProjectInstructionsResult } from '@hermes/shared'
import { atom } from 'nanostores'

import { activeProjectsContext, projectParams } from './projects'

/** Error codes `projects.save_instructions` answers (tui_gateway/methods_projects.py). */
export const INSTRUCTIONS_STALE = 5067

export interface ProjectInstructionsDialogState {
  projectId: string
  name: string
}

export const $projectInstructionsDialog = atom<null | ProjectInstructionsDialogState>(null)

export function openProjectInstructions(project: { id: string; name: string }): void {
  $projectInstructionsDialog.set({ name: project.name, projectId: project.id })
}

export function closeProjectInstructions(): void {
  $projectInstructionsDialog.set(null)
}

export async function loadProjectInstructions(projectId: string): Promise<ProjectInstructionsResult> {
  const context = await activeProjectsContext()

  return context.gateway.request<ProjectInstructionsResult>(
    'projects.instructions',
    projectParams({ id: projectId }, context.profile)
  )
}

/** Saves only while `revision` still matches the file on disk; a stale save throws with code 5067. */
export async function saveProjectInstructions(
  projectId: string,
  folder: string,
  content: string,
  revision: string
): Promise<ProjectInstructionFile> {
  const context = await activeProjectsContext()

  const result = await context.gateway.request<{
    editable: ProjectInstructionFile
  }>('projects.save_instructions', projectParams({ content, id: projectId, path: folder, revision }, context.profile))

  return result.editable
}

export function isStaleInstructionsError(error: unknown): boolean {
  return error instanceof JsonRpcGatewayError && error.code === INSTRUCTIONS_STALE
}
