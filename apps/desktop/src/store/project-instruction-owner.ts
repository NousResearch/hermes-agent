// Which machine a project instructions owner names, as the draft store keys it. This is a storage
// identity, never a routing token: the owner keeps the token it was handed for requests, because
// Electron routes `'local'` and a missing id differently even when they reach the same machine.
//
// Where each token lands is Electron's answer, never this module's: every profile read
// (refreshProfileRemoteOverrides) carries the target its own route decisions give it
// (electron/project-instructions-route.ts: resolveRegistryLocalRoute, then
// resolveProfileBackendRoute). This module only names those targets: this machine, the profile's
// own override, or the window's primary, which is this machine or the remote primary.
// The dialog's owner and the profile lifecycle both resolve it here, so they agree on whose drafts
// are whose. A leaf module: api/profiles imports it, so it must not reach the stores that import that.
import { $apiRequestLocalMode, $apiRequestScope } from '@/api/client'
import type { DesktopInstructionsRoute, DesktopInstructionsRouteTarget } from '@/global'

import { $primaryGatewayRoute } from './gateway-primary-route'
import { $profileRouteFacts } from './profile-remote-override'
import {
  REMOTE_PRIMARY_INSTRUCTIONS_CONNECTION,
  remoteOverrideInstructionsConnection
} from './project-instruction-drafts'

/** Electron's last answer for *profile*, or undefined while it is unknown (never read, or the last
 *  read failed): an override saved meanwhile would route it anywhere. */
function reportedRoute(profile: string): DesktopInstructionsRoute | undefined {
  const facts = $profileRouteFacts.get()

  return facts.unknown?.[profile] ? undefined : facts.routes[profile]
}

/** The storage identity of the window's primary route: this machine, or the remote primary. The
 *  primary's own route wins; the ambient mode follows whichever gateway is in front, so it is only
 *  the fallback before the primary has reported. */
export function primaryInstructionsConnection(): string {
  const mode = $primaryGatewayRoute.get().mode ?? ($apiRequestLocalMode.get() ? 'local' : 'remote')

  return mode === 'local' ? 'local' : REMOTE_PRIMARY_INSTRUCTIONS_CONNECTION
}

function targetConnection(target: DesktopInstructionsRouteTarget, profile: string): string {
  if (target === 'override') {
    return remoteOverrideInstructionsConnection(profile)
  }

  return target === 'primary' ? primaryInstructionsConnection() : 'local'
}

/** The storage identity behind *connectionId* for *profile*: another registry connection keeps its
 *  id; `'local'` and a missing id are wherever Electron routes them; and null while that route is
 *  unknown, or a registry source in front leaves the legacy route unknown. Idempotent, so a resolved
 *  identity passed back in (the lifecycle's forget) names the same owner. */
export function concreteInstructionsConnection(
  connectionId: null | string | undefined,
  profile: null | string
): null | string {
  const id = connectionId?.trim()

  if (id && id !== 'local') {
    return id
  }

  const key = profile?.trim() || 'default'
  const route = reportedRoute(key)

  if (!route) {
    return null
  }

  const target = id ? route.local : route.missing

  // The legacy route rides whichever gateway is in front; a registry source there is not ours to name.
  if (!id && target !== 'override' && $apiRequestScope.get().connectionId) {
    return null
  }

  return targetConnection(target, key)
}

/** Where an explicit `'local'` request without a route profile lands: Electron dispatches a
 *  registry profile DELETE so (profile-delete-routing), and judges `default` for it. */
export function unprofiledLocalTokenConnection(): null | string {
  const target = reportedRoute('default') ? $profileRouteFacts.get().unprofiledLocal : undefined

  return target ? targetConnection(target, 'default') : null
}

/** Which move can carry an explicit `'local'` editor of *profile* off the machine it was opened on,
 *  as Electron's route decision for it reports (`'primary'` while delegated, `'mode'` while a global
 *  remote force-locals it); undefined while a stored entry pins it, or its route is unknown. */
export function localTokenFollows(profile: string): 'mode' | 'primary' | undefined {
  return reportedRoute(profile)?.localFollows
}
