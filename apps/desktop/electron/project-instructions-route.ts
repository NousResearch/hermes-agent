// Where a profile's project instructions requests land, read off the same route decisions the
// requests themselves take (resolveRegistryLocalRoute, then resolveProfileBackendRoute), so the
// renderer's draft owners never keep a second copy of that ladder. Pure: main.ts feeds it the live
// connection setup on each `hermes:connection-config:get` of a profile.
import type { ProfileRouteOptions } from './connection-config'
import { resolveProfileBackendRoute } from './connection-config'
import { resolveRegistryLocalRoute } from './connection-registry'

/** `local`: this machine's own backend (a pooled or force-localed child). `override`: the
 *  profile's own per-profile override. `primary`: the window's primary backend, wherever it is. */
export type InstructionsRouteTarget = 'local' | 'override' | 'primary'

export interface InstructionsRoute {
  /** An explicit `'local'` token for this profile. */
  local: InstructionsRouteTarget
  /** For an explicit `'local'`: the move that can carry it off its target. `mode` while a global
   *  remote force-locals it (turning that remote off delegates it); `primary` while delegated to
   *  the legacy route; absent while a stored entry of its own pins it. */
  localFollows?: 'mode' | 'primary'
  /** A missing connection id: the legacy route. */
  missing: InstructionsRouteTarget
  /** An explicit `'local'` with no route profile (Electron judges `default`). */
  unprofiledLocal: InstructionsRouteTarget
}

export interface InstructionsRouteInputs {
  /** Whether `default` carries an override of its own (the unprofiled `'local'` judges it). */
  defaultRemoteOverride: boolean
  globalRemote: boolean
  /** profileRouteOptions(profile): the options ensureBackend routes this profile by. */
  routeOptions: ProfileRouteOptions
}

export function instructionsRouteFor(
  profile: string | null,
  profileRouteOptions: (profile: string) => ProfileRouteOptions,
  profileHasRemoteOverride: (profile: string) => boolean,
  globalRemoteActive: () => boolean
) {
  if (!profile) {
    return {}
  }
  const instructionsRoute = resolveInstructionsRoute(profile, {
    defaultRemoteOverride: Boolean(profileHasRemoteOverride('default')),
    globalRemote: globalRemoteActive(),
    routeOptions: profileRouteOptions(profile)
  })
  return { instructionsRoute }
}

export function resolveInstructionsRoute(profile: string, inputs: InstructionsRouteInputs): InstructionsRoute {
  const { globalRemote, routeOptions } = inputs
  const profileRemoteOverride = Boolean(routeOptions.profileRemoteOverride)
  const legacy = resolveProfileBackendRoute(profile, routeOptions)

  // The override owns its profile's backend on every route that reaches it (case 1 for the primary
  // profile's own, case 2 otherwise), so it is one owner however it was reached.
  const missing: InstructionsRouteTarget = profileRemoteOverride
    ? 'override'
    : legacy.backend === 'primary'
      ? 'primary'
      : 'local'

  const local = resolveRegistryLocalRoute(profile, {
    globalRemote,
    profileRemoteOverride
  })

  const unprofiled = resolveRegistryLocalRoute(null, {
    globalRemote,
    profileRemoteOverride: inputs.defaultRemoteOverride
  })

  const localFollows = routeOptions.ownEntry ? undefined : local.delegate ? 'primary' : 'mode'

  return {
    local: local.delegate ? missing : 'local',
    ...(localFollows ? { localFollows } : {}),
    missing,
    // A delegated unprofiled 'local' enters ensureBackend(null): the primary's own route.
    unprofiledLocal: unprofiled.delegate ? 'primary' : 'local'
  }
}
