// Which machine a project instructions owner names, as the draft store keys it. This is a storage
// identity, never a routing token: the owner keeps the token it was handed for requests, because
// Electron routes `'local'` and a missing id differently even when they reach the same machine.
//
// Electron's routes (resolveRegistryLocalRoute, resolveProfileBackendRoute):
//  - a per-profile override (URL, cloud, launcher or SSH) owns its profile's backend: a missing id
//    follows it, and an explicit `'local'` delegates to that same legacy route, so both land on it;
//  - otherwise a global remote force-locals an explicit `'local'` onto this machine, and without one
//    `'local'` delegates to the legacy route below (resolveRegistryLocalRoute), which reaches a
//    remote primary override for a profile that route does not keep here;
//  - otherwise a missing id is the legacy route: this machine while the window's primary is local,
//    else the remote primary (a global remote mode, or the primary profile's own override), except
//    for a profile that route keeps on this machine: any other profile while a plugin launches the
//    primary, or one with a stored local entry while the primary's own override is remote.
// The dialog's owner and the profile lifecycle both resolve it here, so they agree on whose drafts
// are whose. A leaf module: api/profiles imports it, so it must not reach the stores that import that.
import { $apiRequestLocalMode, $apiRequestScope } from '@/api/client'

import { $primaryGatewayRoute } from './gateway-primary-route'
import { gatewayState } from './gateway-registry-state'
import { $profileRemoteOverrides, $profileRouteFacts, profileHasOwnOverride } from './profile-remote-override'
import {
  REMOTE_PRIMARY_INSTRUCTIONS_CONNECTION,
  remoteOverrideInstructionsConnection
} from './project-instruction-drafts'

/** True while *profile*'s last route read failed (refreshProfileRemoteOverrides). */
const routeUnknown = (profile: string) => Boolean($profileRouteFacts.get().unknown?.[profile])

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

  // A failed route read: an override saved meanwhile would route it anywhere.
  if (routeUnknown(key)) {
    return null
  }

  if (profileHasOwnOverride(key)) {
    return remoteOverrideInstructionsConnection(key)
  }

  if (id) {
    return localTokenDelegates() ? localTokenUnderPrimary(key) : 'local'
  }

  if ($apiRequestScope.get().connectionId) {
    return null
  }

  const primary = primaryInstructionsConnection()

  return primary === 'local' ? primary : legacyRouteUnderRemotePrimary(key)
}

/** Where an explicit `'local'` request without a route profile lands: Electron dispatches a
 *  registry profile DELETE so (profile-delete-routing), and resolveRegistryLocalRoute then judges
 *  `default`: force-localed under a global remote unless `default` has an override of its own,
 *  else delegated to the primary's route, whatever the deleted profile's own route is. */
export function unprofiledLocalTokenConnection(): null | string {
  // Unread, `default` may carry an override, and the global mode is then only the last read's.
  if (routeUnknown('default')) {
    return null
  }

  return $profileRouteFacts.get().globalRemote && !profileHasOwnOverride('default')
    ? 'local'
    : primaryInstructionsConnection()
}

/** True while Electron hands an explicit `'local'` (no override of its own) to the legacy route:
 *  every time but under a global remote, which force-locals it (resolveRegistryLocalRoute). */
function localTokenDelegates(): boolean {
  return !$profileRouteFacts.get().globalRemote
}

/** Which move can carry an explicit `'local'` editor of *profile* off the machine it was opened on:
 *  `'primary'` while delegated (no global remote), a move of the primary profile's own override;
 *  `'mode'` while a global remote force-locals it, the app-wide mode change that turns that remote
 *  off and hands it to the legacy route (a remote primary override there, say). A stored local
 *  entry keeps it here either way; its own override moving is the per-profile forget's business. */
export function localTokenFollows(profile: string): 'mode' | 'primary' | undefined {
  if ($profileRouteFacts.get().localEntries[profile]) {
    return undefined
  }

  if (localTokenDelegates()) {
    return 'primary'
  }

  return profileHasOwnOverride(profile) ? undefined : 'mode'
}

const primaryProfileKey = () => gatewayState().primaryProfile?.trim() || 'default'

/** Where a delegated explicit `'local'` lands: the legacy route, which leaves this machine only
 *  for the primary profile's own override (a global remote would have force-localed it). */
function localTokenUnderPrimary(profile: string): null | string {
  const primaryProfile = primaryProfileKey()

  if (routeUnknown(primaryProfile)) {
    return null
  }

  return profileHasOwnOverride(primaryProfile) ? legacyRouteUnderRemotePrimary(profile) : 'local'
}

/** Where the legacy route takes *profile* (no override of its own) while the window's primary is
 *  remote, as resolveProfileBackendRoute's cases 1, 3 and 4 order it. */
function legacyRouteUnderRemotePrimary(profile: string): null | string {
  const primaryProfile = primaryProfileKey()

  if (profile === primaryProfile) {
    return REMOTE_PRIMARY_INSTRUCTIONS_CONNECTION
  }

  if (routeUnknown(primaryProfile)) {
    return null
  }

  const facts = $profileRouteFacts.get()

  // Without its own override, a remote primary is the one host every profile shares.
  if (!profileHasOwnOverride(primaryProfile) || facts.globalRemote) {
    return REMOTE_PRIMARY_INSTRUCTIONS_CONNECTION
  }

  // A launched primary serves only its own home; a stored local entry stays on this machine.
  return $profileRemoteOverrides.get()[primaryProfile]?.launcher || facts.localEntries[profile]
    ? 'local'
    : REMOTE_PRIMARY_INSTRUCTIONS_CONNECTION
}
