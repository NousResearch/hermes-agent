import { transferOwner, updateTransferOwner } from '@/store/agent-transfer'
import { forgetInstructionDrafts } from '@/store/project-instruction-drafts'
import {
  concreteInstructionsConnection,
  primaryInstructionsConnection,
  resolveUnprofiledLocalTokenConnection
} from '@/store/project-instruction-owner'
import { forgetUserDeviceAgent } from '@/store/user-device'
import type {
  ProfileCreatePayload,
  ProfileDesktopOverlay,
  ProfileSetupCommand,
  ProfileSoul,
  ProfilesResponse
} from '@/types/hermes'

import { $apiRequestScope, capabilityScoped, hermesApi, type ProfileScope, STARTUP_REQUEST_TIMEOUT_MS } from './client'

export function getProfiles(scope?: ProfileScope): Promise<ProfilesResponse> {
  return hermesApi<ProfilesResponse>({
    ...(scope === undefined ? {} : capabilityScoped(scope)),
    path: '/api/profiles',
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  })
}

/**
 * A connection's unscoped `/api/status`. `/api/profiles` lists every INSTALLED
 * profile; `gateway_shared_with` here is the set its gateway actually serves.
 */
export function getConnectionServedProfiles(connectionId: string): Promise<{ gateway_shared_with?: null | string[] }> {
  return hermesApi<{ gateway_shared_with?: null | string[] }>({
    ...capabilityScoped({ connectionId }),
    path: '/api/status',
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  })
}

// Matches CREATE_RPC_TIMEOUT (hermes_cli/profile_provision_gateway.py): fresh profile creation
// seeds bundled skills (up to 60s) and runs the bounded default-plugins preflight (120s).
export const PROFILE_CREATE_TIMEOUT_MS = 300_000

export async function createProfile(
  body: ProfileCreatePayload,
  scope?: ProfileScope
): Promise<{ name: string; ok: boolean; path: string; soul_set?: boolean }> {
  const owner = deviceAgent(body.name, scope)
  const drafts = draftOwner(owner, scope)
  const created = await hermesApi<{ name: string; ok: boolean; path: string; soul_set?: boolean }>({
    ...(scope === undefined ? {} : capabilityScoped(scope)),
    path: '/api/profiles',
    method: 'POST',
    body,
    timeoutMs: PROFILE_CREATE_TIMEOUT_MS
  })

  if (created.ok) {
    // A fresh agent under a name that may have existed before (deleted elsewhere, or by an older
    // window): nothing the old one left unsaved belongs to it.
    forgetInstructionDrafts(drafts, created.name || owner.profile)
  }

  return created
}

// Explicit (connection, profile) pin for a profile that lives on a gateway
// other than the foreground one — the fleet profile rail edits a remote
// square's SOUL/name in place. capabilityScoped now forwards a `'local'` pin
// itself (it must, or a remote registry PRIMARY absorbs "This device" reads),
// so this is a plain alias kept for the call sites' self-documenting name.
function profileOwnerScoped(scope?: ProfileScope): { connectionId?: string; profile?: string } {
  return capabilityScoped(scope)
}

/** The machine whose unsaved project instructions a profile change on *owner* invalidates: the
 *  same concrete owner the instructions dialog pinned. An unpinned request travels the legacy route
 *  of the profile it names (else the active one), which may be a remote override, never assumed local. */
function draftOwner(owner: { connectionId: null | string | undefined }, scope?: ProfileScope): null | string {
  const routed = profileOwnerScoped(scope).profile ?? $apiRequestScope.get().profile

  return concreteInstructionsConnection(owner.connectionId, routed)
}

/** The agent *name* on the machine *scope* reaches, as "Execution on this computer" keys it. */
function deviceAgent(name: string, scope?: ProfileScope) {
  return {
    connectionId: profileOwnerScoped(scope).connectionId ?? $apiRequestScope.get().connectionId,
    profile: name
  }
}

export async function renameProfile(
  name: string,
  newName: string,
  scope?: ProfileScope
): Promise<{ name: string; ok: boolean; path: string }> {
  const owner = deviceAgent(name, scope)
  // Electron sends an untagged rename to the primary (profile-rename-routing: no route profile),
  // so it renames the primary's agent ('local' or the remote primary's), never the override's.
  const drafts = owner.connectionId ? draftOwner(owner, scope) : primaryInstructionsConnection()
  const transfer = transferOwner(owner)
  const renamed = await hermesApi<{ name: string; ok: boolean; path: string }>({
    ...profileOwnerScoped(scope),
    path: `/api/profiles/${encodeURIComponent(name)}`,
    method: 'PATCH',
    body: { new_name: newName }
  })

  if (renamed.ok) {
    // Changing the default agent's display name does not change its canonical profile.
    if ((renamed.name || newName) !== owner.profile) {
      forgetInstructionDrafts(drafts, owner.profile)
    }
    updateTransferOwner(transfer, renamed.name || newName)
    await forgetUserDeviceAgent(owner, renamed.name || newName)
  }

  return renamed
}

export async function deleteProfile(name: string, scope?: ProfileScope): Promise<{ ok: boolean; path: string }> {
  const normalized = name.trim()
  const scopedProfile = scope && typeof scope === 'object' ? scope.profile?.trim() : undefined

  if (!normalized) {
    throw new Error('Profile name required')
  }

  if (normalized.toLowerCase() === 'default' || scopedProfile?.toLowerCase() === 'default') {
    throw new Error('The default profile cannot be deleted.')
  }

  const owner = deviceAgent(normalized, scope)
  // Electron tears down the named backend first and sends untagged deletes to the primary, so they
  // forget the primary's drafts ('local' or the remote primary's), never the target's override.
  // Registry-pinned requests go to dispatchRegistryApiRequest with no route profile either, so an
  // explicit 'local' lands where that unprofiled token does, not on the target profile's own route.
  // Its identity is settled before the DELETE leaves, asking Electron when no read has named it yet
  // (the profile rail is hidden): the agent it deletes is the one that request reaches.
  const request = {
    ...profileOwnerScoped(scope),
    path: `/api/profiles/${encodeURIComponent(normalized)}`,
    method: 'DELETE' as const
  }
  const transfer = transferOwner(owner)
  const drafts = !owner.connectionId
    ? primaryInstructionsConnection()
    : owner.connectionId === 'local'
      ? await resolveUnprofiledLocalTokenConnection()
      : draftOwner(owner, scope)
  const deleted = await hermesApi<{ ok: boolean; path: string }>(request)

  if (deleted.ok) {
    forgetInstructionDrafts(drafts, owner.profile)
    updateTransferOwner(transfer)
    await forgetUserDeviceAgent(owner)
  }

  return deleted
}

export function getProfileSoul(name: string, scope?: ProfileScope): Promise<ProfileSoul> {
  return hermesApi<ProfileSoul>({
    ...profileOwnerScoped(scope),
    path: `/api/profiles/${encodeURIComponent(name)}/soul`
  })
}

export function updateProfileSoul(name: string, content: string, scope?: ProfileScope): Promise<{ ok: boolean }> {
  return hermesApi<{ ok: boolean }>({
    ...profileOwnerScoped(scope),
    path: `/api/profiles/${encodeURIComponent(name)}/soul`,
    method: 'PUT',
    body: { content }
  })
}

export function getProfileSetupCommand(name: string): Promise<ProfileSetupCommand> {
  return hermesApi<ProfileSetupCommand>({
    path: `/api/profiles/${encodeURIComponent(name)}/setup-command`
  })
}

/** Export a profile to a shareable .tar.gz on the backend's filesystem.
 *  `extraFiles` stages extra root-level files (desktop.json — the appearance/
 *  interface overlay) into the archive alongside the profile's own artifacts. */
export function exportProfileArchive(
  name: string,
  opts: { extraFiles?: Record<string, string>; output?: string } = {}
): Promise<{ archive: string; ok: boolean }> {
  return hermesApi<{ archive: string; ok: boolean }>({
    path: `/api/profiles/${encodeURIComponent(name)}/export`,
    method: 'POST',
    body: { extra_files: opts.extraFiles ?? {}, output: opts.output ?? '' },
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  })
}

/** Import a profile .tar.gz as a new profile. Returns the bundled desktop
 *  appearance overlay too (when the archive carried one) so the caller can
 *  apply theme/layout without another round-trip. */
export function importProfileArchive(
  archive: string,
  name?: string
): Promise<{ desktop: null | ProfileDesktopOverlay; name: string; ok: boolean; path: string }> {
  return hermesApi<{ desktop: null | ProfileDesktopOverlay; name: string; ok: boolean; path: string }>({
    path: '/api/profiles/import',
    method: 'POST',
    body: { archive, name: name || null },
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  })
}
