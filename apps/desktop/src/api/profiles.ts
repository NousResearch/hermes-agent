import { transferOwner, updateTransferOwner } from '@/store/agent-transfer'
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

export function createProfile(
  body: ProfileCreatePayload,
  scope?: ProfileScope
): Promise<{ name: string; ok: boolean; path: string; soul_set?: boolean }> {
  return hermesApi<{ name: string; ok: boolean; path: string; soul_set?: boolean }>({
    ...(scope === undefined ? {} : capabilityScoped(scope)),
    path: '/api/profiles',
    method: 'POST',
    body,
    timeoutMs: PROFILE_CREATE_TIMEOUT_MS
  })
}

// Explicit (connection, profile) pin for a profile that lives on a gateway
// other than the foreground one — the fleet profile rail edits a remote
// square's SOUL/name in place. capabilityScoped now forwards a `'local'` pin
// itself (it must, or a remote registry PRIMARY absorbs "This device" reads),
// so this is a plain alias kept for the call sites' self-documenting name.
function profileOwnerScoped(scope?: ProfileScope): { connectionId?: string; profile?: string } {
  return capabilityScoped(scope)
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
  const transfer = transferOwner(owner)
  const renamed = await hermesApi<{ name: string; ok: boolean; path: string }>({
    ...profileOwnerScoped(scope),
    path: `/api/profiles/${encodeURIComponent(name)}`,
    method: 'PATCH',
    body: { new_name: newName }
  })

  if (renamed.ok) {
    updateTransferOwner(transfer, renamed.name || newName)
    await forgetUserDeviceAgent(owner, renamed.name || newName)
  }

  return renamed
}

/** Set (or clear, with `''`) an agent's presentation-only display name. The id, its folder and its
 *  wrapper scripts stay as they are, so nothing keyed by the id needs to move. */
export function setProfileDisplayName(
  name: string,
  displayName: string,
  scope?: ProfileScope
): Promise<{ display_name: string; name: string; ok: boolean; path: string }> {
  return hermesApi<{ display_name: string; name: string; ok: boolean; path: string }>({
    ...profileOwnerScoped(scope),
    path: `/api/profiles/${encodeURIComponent(name)}`,
    method: 'PATCH',
    body: { display_name: displayName }
  })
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
  const transfer = transferOwner(owner)
  const deleted = await hermesApi<{ ok: boolean; path: string }>({
    ...profileOwnerScoped(scope),
    path: `/api/profiles/${encodeURIComponent(normalized)}`,
    method: 'DELETE'
  })

  if (deleted.ok) {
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
