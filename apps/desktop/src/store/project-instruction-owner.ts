// Which machine a project instructions owner names, as the draft store keys it. This is a storage
// identity, never a routing token: the owner keeps the token it was handed for requests, because
// Electron routes `'local'` and a missing id differently even when they reach the same machine.
//
// Electron's routes (resolveRegistryLocalRoute, resolveProfileBackendRoute):
//  - a per-profile remote override owns its profile's backend: a missing id follows it, and an
//    explicit `'local'` delegates to that same legacy route, so both land on the override;
//  - otherwise an explicit `'local'` is this machine (a global remote force-locals it);
//  - otherwise a missing id is the legacy route: this machine while the window's primary is local,
//    else the remote primary (a global remote mode, or the primary profile's own override), except
//    for a profile that route keeps on this machine: any other profile while a plugin launches the
//    primary, or one with a stored local entry while the primary's own override is remote.
// The dialog's owner and the profile lifecycle both resolve it here, so they agree on whose drafts
// are whose. A leaf module: api/profiles imports it, so it must not reach the stores that import that.
import { $apiRequestLocalMode, $apiRequestScope } from '@/api/client'

import { $primaryGatewayRoute } from './gateway-primary-route'
import { gatewayState } from './gateway-registry-state'
import { $profileRemoteOverrides, $profileRouteFacts } from './profile-remote-override'
import { REMOTE_PRIMARY_INSTRUCTIONS_CONNECTION, remoteOverrideInstructionsConnection } from './project-instruction-drafts'

/** The storage identity of the window's primary route: this machine, or the remote primary. The
 *  primary's own route wins; the ambient mode follows whichever gateway is in front, so it is only
 *  the fallback before the primary has reported. */
export function primaryInstructionsConnection(): string {
  const mode = $primaryGatewayRoute.get().mode ?? ($apiRequestLocalMode.get() ? 'local' : 'remote')

  return mode === 'local' ? 'local' : REMOTE_PRIMARY_INSTRUCTIONS_CONNECTION
}

/** The storage identity behind *connectionId* for *profile*: another registry connection keeps its
 *  id; a per-profile remote override (reached by `'local'` or a missing id alike) is its own owner;
 *  `'local'` is this machine; a missing id is this machine or the remote primary, as the legacy
 *  route resolves; and null while a registry source in front leaves that route unknown. Idempotent,
 *  so a resolved identity passed back in (the lifecycle's forget) names the same owner. */
export function concreteInstructionsConnection(
  connectionId: null | string | undefined,
  profile: null | string
): null | string {
  const id = connectionId?.trim()

  if (id && id !== 'local') {
    return id
  }

  const key = profile?.trim() || 'default'

  if ($profileRemoteOverrides.get()[key]) {
    return remoteOverrideInstructionsConnection(key)
  }

  if (id) {
    return 'local'
  }

  if ($apiRequestScope.get().connectionId) {
    return null
  }

  const primary = primaryInstructionsConnection()

  return primary === 'local' ? primary : legacyRouteUnderRemotePrimary(key)
}

/** Where the legacy route takes *profile* (no override of its own) while the window's primary is
 *  remote, as resolveProfileBackendRoute's cases 1, 3 and 4 order it. */
function legacyRouteUnderRemotePrimary(profile: string): string {
  const primaryProfile = gatewayState().primaryProfile?.trim() || 'default'

  if (profile === primaryProfile) {
    return REMOTE_PRIMARY_INSTRUCTIONS_CONNECTION
  }

  const primaryOverride = $profileRemoteOverrides.get()[primaryProfile]
  const facts = $profileRouteFacts.get()

  // Without its own override, a remote primary is the one host every profile shares.
  if (!primaryOverride || facts.globalRemote) {
    return REMOTE_PRIMARY_INSTRUCTIONS_CONNECTION
  }

  // A launched primary serves only its own home; a stored local entry stays on this machine.
  return primaryOverride.launcher || facts.localEntries[profile] ? 'local' : REMOTE_PRIMARY_INSTRUCTIONS_CONNECTION
}
