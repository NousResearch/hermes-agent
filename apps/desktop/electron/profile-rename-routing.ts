import { profileNameFromPath } from './profile-delete-routing'

export interface ProfileRenameRequest {
  body?: unknown
  method?: unknown
  path?: unknown
}

export interface ProfileRename {
  newName: string
  oldName: string
}

export interface ProfileRenameLifecycleDeps {
  isValidProfileName: (profile: string) => boolean
  /** The agent of the live primary backend on this device; null when that primary runs on another machine, whose
   *  agent of the same name is not the one being renamed. */
  primaryProfileKey: () => null | string | Promise<null | string>
  /** Whether this device has a folder for the named agent. */
  profileExists: (profile: string) => boolean
  /** The agent this device starts on next, as saved. It moves only when it names the renamed agent. */
  readActiveDesktopProfile: () => null | string
  restartPrimaryBackend: (profile: string) => Promise<void>
  teardownPoolBackendAndWait: (profile: string) => Promise<void>
  teardownPrimaryBackendAndWait: () => Promise<void>
  writeActiveDesktopProfile: (profile: string) => void
}

export interface ProfileRenameLifecycle {
  complete: () => Promise<void>
  kind: 'pool' | 'primary'
  /** The rename happened on disk, also when its answer was lost: the old name must not be started again. */
  landed: () => boolean
  rename: ProfileRename
  rollback: () => Promise<void>
  routeProfile: null
}

function parseJsonBody(body: unknown): Record<string, unknown> {
  if (body == null || body === '') {
    return {}
  }

  if (typeof body === 'object' && !Array.isArray(body)) {
    return body as Record<string, unknown>
  }

  try {
    const parsed = JSON.parse(String(body))

    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {}
  } catch {
    return {}
  }
}

export function profileRenameFromRequest(request: ProfileRenameRequest | null | undefined): ProfileRename | null {
  if (!request || String(request.method || 'GET').toUpperCase() !== 'PATCH') {
    return null
  }

  const oldName = profileNameFromPath(request.path)

  if (!oldName || oldName === 'default') {
    return null
  }

  const body = parseJsonBody(request.body)

  const newName = String(body.new_name || '')
    .trim()
    .toLowerCase()

  if (!newName || newName === 'default') {
    return null
  }

  return { newName, oldName }
}

/** The agent the live primary backend runs on this device. Null when that primary is on another machine: its agent of
 *  the same name is another agent. `live` decides; the saved route only when nothing has connected yet. */
export async function thisDevicePrimaryKey(
  live: null | Promise<{ mode?: string }> | undefined,
  savedRouteIsRemote: () => boolean,
  primaryProfileKey: () => string
): Promise<null | string> {
  const connection = await live?.catch(() => null)

  return (connection ? connection.mode === 'remote' : savedRouteIsRemote()) ? null : primaryProfileKey()
}

export async function prepareProfileRenameLifecycle(
  request: ProfileRenameRequest | null | undefined,
  deps: ProfileRenameLifecycleDeps
): Promise<ProfileRenameLifecycle | null> {
  const rename = profileRenameFromRequest(request)

  if (!rename || !deps.isValidProfileName(rename.oldName) || !deps.isValidProfileName(rename.newName)) {
    return null
  }

  const existed = deps.profileExists(rename.oldName)
  const landed = () => existed && !deps.profileExists(rename.oldName) && deps.profileExists(rename.newName)

  if (rename.oldName !== (await deps.primaryProfileKey())) {
    await deps.teardownPoolBackendAndWait(rename.oldName)

    return {
      complete: async () => {},
      kind: 'pool',
      landed,
      rename,
      rollback: async () => {},
      routeProfile: null
    }
  }

  // Make `default` the temporary primary before stopping the old backend.
  // Concurrent primary requests then share the temporary connection instead
  // of respawning the old profile and recreating its directory mid-rename.
  // A saved agent that is another one already is that temporary primary.
  const saved = deps.readActiveDesktopProfile() === rename.oldName

  const saveActive = (profile: string) => {
    if (saved) {
      deps.writeActiveDesktopProfile(profile)
    }
  }

  saveActive('default')

  try {
    // The old name can also own an explicit-local pool backend
    // (`conn:local::<name>`); it holds the same profile home open.
    await Promise.all([deps.teardownPrimaryBackendAndWait(), deps.teardownPoolBackendAndWait(rename.oldName)])
  } catch (error) {
    saveActive(rename.oldName)

    try {
      await deps.restartPrimaryBackend(rename.oldName)
    } catch {
      // Preserve the teardown error that prevented the rename from starting.
    }

    throw error
  }

  return {
    complete: async () => {
      saveActive(rename.newName)
      await deps.teardownPrimaryBackendAndWait()
    },
    kind: 'primary',
    landed,
    rename,
    rollback: async () => {
      saveActive(rename.oldName)

      try {
        await deps.teardownPrimaryBackendAndWait()
      } finally {
        await deps.restartPrimaryBackend(rename.oldName)
      }
    },
    routeProfile: null
  }
}

/** What a rename whose answer was lost, but which is done on disk, would have answered. */
export interface LandedRename {
  connection: { mode: 'local' }
  response: { name: string; ok: true; path: string }
}

/** Send the rename. When it fails, the old agent is brought back, unless its folder already has the new name. */
export async function sendProfileRename<T>(
  lifecycle: null | ProfileRenameLifecycle,
  send: () => Promise<T>,
  logRollbackError: (error: unknown) => void
): Promise<LandedRename | T> {
  try {
    return await send()
  } catch (error) {
    if (lifecycle?.landed()) {
      return { connection: { mode: 'local' }, response: { name: lifecycle.rename.newName, ok: true, path: '' } }
    }

    try {
      await lifecycle?.rollback()
    } catch (rollbackError) {
      logRollbackError(rollbackError)
    }

    throw error
  }
}

export interface ConnectionScopedProfileRenameRequest extends ProfileRenameRequest {
  connectionId?: unknown
  profile?: unknown
}

export interface ConnectionScopedProfileRenameDeps<T> {
  acquire: (profile: string) => () => void
  /** Post-success bookkeeping. A failure here must not roll back a rename the backend already made. */
  afterResponse: (result: LandedRename | T) => void
  connectionKind: (connectionId: string) => string
  dispatch: (routeProfile: 'default' | null, scope: { thisDeviceOnly: boolean }) => Promise<T>
  /** The window's main machine now runs the renamed agent under its new name; its backend stays up. */
  followRemotePrimary: (connectionId: string, newName: string) => void
  /** Whether the window's main machine is this connection, booted on this agent. */
  isRemotePrimary: (connectionId: string, profile: string) => Promise<boolean>
  isValidProfileName: (profile: string) => boolean
  logRollbackError: (error: unknown) => void
  /** Every window that connects under the old name of this machine's agent uses the new one from here on. */
  moveWindows: (connectionId: string, rename: ProfileRename) => void
  prepareLocal: (request: ProfileRenameRequest) => Promise<null | ProfileRenameLifecycle>
  teardownConnection: (connectionId: string, profile: string) => Promise<void>
}

/**
 * Run a rename PATCH pinned to a registry connection under the same gate as
 * dispatchConnectionScopedProfileDelete. The old name's backends stop first and
 * the PATCH dispatches through a route that is not the old name: dialling that
 * would trip the gate this call holds, which is how a registry-pinned rename
 * used to fail with `Profile "<name>" is being deleted.` Another machine is
 * dialled as its `default`, because a null profile means the primary's own agent,
 * which can be the one being renamed. A local rename also re-homes the primary
 * on success and restores it on failure, and dispatches null `thisDeviceOnly`.
 */
export async function dispatchConnectionScopedProfileRename<T>(
  request: ConnectionScopedProfileRenameRequest,
  deps: ConnectionScopedProfileRenameDeps<T>
): Promise<LandedRename | T> {
  const rename = profileRenameFromRequest(request)
  const connectionId = String(request.connectionId ?? '').trim()

  if (!rename || !connectionId) {
    throw new Error('Connection-scoped profile rename requires a connection and profile.')
  }

  for (const profile of [rename.oldName, rename.newName]) {
    if (!deps.isValidProfileName(profile)) {
      throw new Error(`Invalid profile name: ${profile}`)
    }
  }

  const release = deps.acquire(rename.oldName)

  try {
    let lifecycle: null | ProfileRenameLifecycle = null

    const thisDeviceOnly = deps.connectionKind(connectionId) === 'local'

    if (thisDeviceOnly) {
      lifecycle = await deps.prepareLocal(request)
    } else {
      await deps.teardownConnection(connectionId, String(request.profile ?? '').trim() || rename.oldName)
    }

    const remotePrimary = !thisDeviceOnly && (await deps.isRemotePrimary(connectionId, rename.oldName))

    const result = await sendProfileRename(
      lifecycle,
      () => deps.dispatch(thisDeviceOnly ? null : 'default', { thisDeviceOnly }),
      deps.logRollbackError
    )

    try {
      deps.afterResponse(result)
    } finally {
      try {
        await lifecycle?.complete()
      } finally {
        if (remotePrimary) {
          deps.followRemotePrimary(connectionId, rename.newName)
        }

        deps.moveWindows(connectionId, rename)
      }
    }

    return result
  } finally {
    release()
  }
}
