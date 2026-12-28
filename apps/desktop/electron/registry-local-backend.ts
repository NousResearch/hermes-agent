import { backendScopePrefix, LOCAL_CONNECTION_ID, resolveRegistryLocalRoute } from './connection-registry'

/**
 * Every cache key a 'local' registry descriptor for `profileKey` can live under: the forced-local
 * child, the delegated v1 pool entry, and the pool entry an unprofiled delegation keys by the primary
 * profile. The primary's own descriptor is checked separately.
 */
export function registryLocalDescriptorKeys(profileKey: string, primaryProfileKey: string): string[] {
  return [`${backendScopePrefix(LOCAL_CONNECTION_ID)}${profileKey}`, profileKey, primaryProfileKey]
}

/** main.ts state and dialers the registry 'local' route needs; injected so this module owns no process. */
export interface RegistryLocalBackendDeps {
  assertCanStart: (profileKey: string) => void
  delegate: (profile: unknown, opts: { passive: boolean }) => Promise<any>
  dialForcedLocal: (profileKey: string, poolKey: string, opts: { passive: boolean; retry?: boolean }) => Promise<any>
  globalRemote: () => boolean
  localProfileExists: (rawProfile: string) => boolean
  profileRemoteOverride: (profileKey: string) => boolean
}

/**
 * The registry's 'local' entry means THIS machine's runtime, always. The v1 route (ensureBackend)
 * resolves REMOTE when the v1 global mode is remote or the profile has its own remote override, so a
 * migrated remote-mode user's "This device" rows would enumerate and dial the remote box. Delegate only
 * when the v1 route is genuinely local; otherwise spawn/reuse a forced-local child pooled under the
 * composite 'conn:local::<profile>' key so it can't collide with a v1 remote descriptor at the bare key.
 */
export function ensureRegistryLocalBackend(
  deps: RegistryLocalBackendDeps,
  profile: unknown,
  opts: { authHost?: boolean; passive: boolean; retryLocal?: boolean; thisDeviceOnly?: boolean }
): Promise<any> {
  const rawProfile = String(profile ?? '').trim()
  const profileKey = rawProfile || 'default'

  deps.assertCanStart(profileKey)

  // Pass the raw profile, not profileKey: profileKey collapses null to
  // 'default' and would refuse an unprofiled enumeration as a concrete dial.
  const localRoute = resolveRegistryLocalRoute(rawProfile || null, {
    authHost: opts.authHost,
    globalRemote: deps.globalRemote(),
    profileRemoteOverride: deps.profileRemoteOverride(profileKey),
    ...(rawProfile ? { localProfileExists: deps.localProfileExists(rawProfile) } : {}),
    ...(opts.thisDeviceOnly ? { thisDeviceOnly: true } : {})
  })

  if (localRoute.refuse) {
    throw new Error(localRoute.refuse)
  }

  if (localRoute.delegate) {
    return deps.delegate(profile, { passive: opts.passive })
  }

  // A confirmed This device mutation may retry after repair without waiting out an automatic
  // start refusal. The dialer still enforces the passive no-start guard before considering retry.
  return deps.dialForcedLocal(profileKey, localRoute.poolKey, {
    passive: opts.passive,
    retry: opts.thisDeviceOnly || opts.authHost || opts.retryLocal
  })
}
