// Project instructions: what a new chat in each of a project's folders loads, and a revision-checked
// edit of a folder's own .hermes.md. The backend is the authority (it reads the files with the prompt
// builder's own discovery walk), so this store only holds the open dialog and the last read.
import { JsonRpcGatewayError, type ProjectInstructionFile, type ProjectInstructionsResult } from '@hermes/shared'
import { atom } from 'nanostores'

import { activeGatewayConnectionId, requestGatewayForAgent } from './gateway'
import { $activeGatewayProfile, normalizeProfileKey } from './profile'
import { onInstructionOwnerLost } from './project-instruction-drafts'
import { concreteInstructionsConnection, localTokenFollows } from './project-instruction-owner'
import { activeProjectsContext, projectParams } from './projects'

/** Error codes `projects.save_instructions` answers (tui_gateway/methods_projects.py). */
export const INSTRUCTIONS_STALE = 5067

/** The machine and agent that own the project. `connectionId` is the machine as the draft store
 *  keys it (concreteInstructionsConnection); `route` is the token requests travel with, kept apart
 *  because `'local'` and a missing id route differently in Electron even when they reach the same
 *  machine (absent: `connectionId` is the token too). `window` marks a classic sidebar project: it
 *  lives on the window's active gateway, so requests use that socket, and only while it still is
 *  this owner. */
export interface ProjectInstructionsOwner {
  connectionId: null | string
  /** For an explicit `'local'`, the route move that can carry its requests off the machine it was
   *  pinned to (localTokenFollows): the primary's override while Electron delegates it, the app-wide
   *  mode while a global remote force-locals it. */
  follows?: 'mode' | 'primary'
  profile: string
  route?: null | string
  window?: true
}

/** The owner of *profile* reached with the routing token *route*, pinned now: its storage identity
 *  is resolved once, so a later override or mode change cannot move its drafts under it. */
export function projectInstructionsOwner(route: null | string | undefined, profile: string): ProjectInstructionsOwner {
  const key = normalizeProfileKey(profile)
  const token = route?.trim() || null
  const follows = token === 'local' ? localTokenFollows(key) : undefined

  return {
    connectionId: concreteInstructionsConnection(token, key),
    ...(follows ? { follows } : {}),
    profile: key,
    route: token
  }
}

/** The window's active gateway and profile: the owner of a classic sidebar project. Pin it when the
 *  dialog opens, so a later profile or connection switch cannot redirect its reads and saves. */
export function activeProjectInstructionsOwner(): ProjectInstructionsOwner {
  return {
    ...projectInstructionsOwner(activeGatewayConnectionId(), $activeGatewayProfile.get()),
    window: true
  }
}

const routeOf = (owner: ProjectInstructionsOwner) => (owner.route === undefined ? owner.connectionId : owner.route)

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
        routeOf(owner),
        owner.profile,
        method,
        { ...params, profile: owner.profile },
        undefined,
        controller.signal
      )
    }

    const current = activeProjectInstructionsOwner()

    if (
      current.connectionId !== owner.connectionId ||
      routeOf(current) !== routeOf(owner) ||
      current.profile !== owner.profile
    ) {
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
