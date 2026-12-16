// Project instructions: what a new chat in each of a project's folders loads, and a revision-checked
// edit of a folder's own .hermes.md. The backend is the authority (it reads the files with the prompt
// builder's own discovery walk), so this store only holds the open dialog and the last read.
import { JsonRpcGatewayError, type ProjectInstructionFile, type ProjectInstructionsResult } from '@hermes/shared'
import { atom } from 'nanostores'

import { activeGatewayConnectionId, requestGatewayForAgent } from './gateway'
import { $activeGatewayProfile, normalizeProfileKey } from './profile'
import { onInstructionOwnerLost } from './project-instruction-drafts'
import { concreteInstructionsConnection } from './project-instruction-owner'
import { activeProjectsContext, projectParams } from './projects'

/** Error codes `projects.save_instructions` answers (tui_gateway/methods_projects.py). */
export const INSTRUCTIONS_STALE = 5067

/** The machine and agent that own the project. `window` marks a classic sidebar project: it lives on
 *  the window's active gateway, so requests use that socket, and only while it still is this owner. */
export interface ProjectInstructionsOwner {
  connectionId: null | string
  profile: string
  window?: true
}

/** The window's active gateway and profile: the owner of a classic sidebar project. Pin it when the
 *  dialog opens, so a later profile or connection switch cannot redirect its reads and saves. */
export function activeProjectInstructionsOwner(): ProjectInstructionsOwner {
  const profile = normalizeProfileKey($activeGatewayProfile.get())

  return { connectionId: concreteInstructionsConnection(activeGatewayConnectionId(), profile), profile, window: true }
}

export interface ProjectInstructionsDialogState {
  projectId: string
  name: string
  owner?: ProjectInstructionsOwner
}

export const $projectInstructionsDialog = atom<null | ProjectInstructionsDialogState>(null)

let stopWatching: (() => void) | undefined

export function openProjectInstructions(project: { id: string; name: string }, owner?: ProjectInstructionsOwner): void {
  stopWatching?.()
  stopWatching = onInstructionOwnerLost(owner, closeProjectInstructions)
  $projectInstructionsDialog.set({ name: project.name, projectId: project.id, ...(owner ? { owner } : {}) })
}

/** Sends to the project's own machine and agent. A window-owned project goes over the active socket,
 *  refused once the window has switched to another profile or connection. No owner = the window's now. */
async function requestForProject<T>(
  method: string,
  params: Record<string, unknown>,
  owner: ProjectInstructionsOwner = activeProjectInstructionsOwner()
): Promise<T> {
  const controller = new AbortController()
  const release = onInstructionOwnerLost(owner, () => controller.abort())
  try {
    if (!owner.window) {
      return await requestGatewayForAgent<T>(
        owner.connectionId,
        owner.profile,
        method,
        { ...params, profile: owner.profile },
        undefined,
        controller.signal
      )
    }

    const current = activeProjectInstructionsOwner()

    if (current.connectionId !== owner.connectionId || current.profile !== owner.profile) {
      throw new Error('Project instructions belong to a profile or connection that is no longer active')
    }

    // activeProjectsContext re-checks the same profile and connection after any reconnect.
    const context = await activeProjectsContext(owner.profile)

    controller.signal.throwIfAborted()
    return await context.gateway.request<T>(method, projectParams(params, context.profile))
  } finally {
    release()
  }
}

export function closeProjectInstructions(): void {
  stopWatching?.()
  stopWatching = undefined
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
