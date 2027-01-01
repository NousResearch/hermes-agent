import { forgetFailedDescriptor } from './backend-descriptor-cache'
import {
  backendScopePrefix,
  LOCAL_CONNECTION_ID,
  type RegistryLocalRoute,
  resolveRegistryLocalRoute
} from './connection-registry'
import { assertNotPassiveSpawn } from './host-backend-singleton'

/**
 * Every cache key a 'local' registry descriptor for `profileKey` can live under: the forced-local
 * child, the delegated v1 pool entry, and the pool entry an unprofiled delegation keys by the primary
 * profile. The primary's own descriptor is checked separately.
 */
export function registryLocalDescriptorKeys(profileKey: string, primaryProfileKey: string): string[] {
  return [`${backendScopePrefix(LOCAL_CONNECTION_ID)}${profileKey}`, profileKey, primaryProfileKey]
}

interface RegistryLocalPoolEntry {
  connectionPromise: Promise<any> | null
}

/** main.ts state and dialers the registry 'local' route needs; injected so this module owns no process. */
export interface RegistryLocalBackendDeps<TEntry extends RegistryLocalPoolEntry> {
  assertCanStart: (profileKey: string) => void
  backendPool: Map<string, TEntry>
  delegate: (profile: unknown, opts: { passive: boolean }) => Promise<any>
  dialForcedLocal: (profileKey: string, entry: TEntry, opts: { forceLocal: true; poolKey: string }) => Promise<any>
  /** The agent's v1 route is, or was left on, another machine without a saved remote of its own. */
  globalRemote: (profileKey: string) => boolean
  localProfileExists: (rawProfile: string) => boolean
  logSpawnFailure: (label: string, error: unknown) => void
  newEntry: () => TEntry
  profileRemoteOverride: (profileKey: string) => boolean
}

export function registryLocalRoute(
  deps: Pick<RegistryLocalBackendDeps<any>, 'globalRemote' | 'localProfileExists' | 'profileRemoteOverride'>,
  profile: unknown,
  opts: { authHost?: boolean; thisDeviceOnly?: boolean }
): RegistryLocalRoute {
  const rawProfile = String(profile ?? '').trim()
  const profileKey = rawProfile || 'default'

  // Pass the raw profile, not profileKey: profileKey collapses null to
  // 'default' and would refuse an unprofiled enumeration as a concrete dial.
  return resolveRegistryLocalRoute(rawProfile || null, {
    authHost: opts.authHost,
    globalRemote: deps.globalRemote(profileKey),
    profileRemoteOverride: deps.profileRemoteOverride(profileKey),
    ...(rawProfile ? { localProfileExists: deps.localProfileExists(rawProfile) } : {}),
    ...(opts.thisDeviceOnly ? { thisDeviceOnly: true } : {})
  })
}

/**
 * The registry's 'local' entry means THIS machine's runtime, always. The v1 route (ensureBackend)
 * resolves REMOTE when the v1 global mode is remote or the profile has its own remote override, so a
 * migrated remote-mode user's "This device" rows would enumerate and dial the remote box. Delegate only
 * when the v1 route is genuinely local; otherwise spawn/reuse a forced-local child pooled under the
 * composite 'conn:local::<profile>' key so it can't collide with a v1 remote descriptor at the bare key.
 */
export function ensureRegistryLocalBackend<TEntry extends RegistryLocalPoolEntry>(
  deps: RegistryLocalBackendDeps<TEntry>,
  profile: unknown,
  opts: { authHost?: boolean; passive: boolean; thisDeviceOnly?: boolean }
): Promise<any> {
  const profileKey = String(profile ?? '').trim() || 'default'

  deps.assertCanStart(profileKey)

  const localRoute = registryLocalRoute(deps, profile, opts)

  if (localRoute.refuse) {
    throw new Error(localRoute.refuse)
  }

  if (localRoute.delegate) {
    return deps.delegate(profile, { passive: opts.passive })
  }

  const poolKey = localRoute.poolKey
  const existing = deps.backendPool.get(poolKey)

  if (existing) {
    return existing.connectionPromise as Promise<any>
  }

  assertNotPassiveSpawn(opts.passive, poolKey)
  const entry = deps.newEntry()

  entry.connectionPromise = deps.dialForcedLocal(profileKey, entry, { forceLocal: true, poolKey }).catch(error => {
    // Same trace rule as the v1 path: a forced-local dial that rejects must still land in desktop.log.
    deps.logSpawnFailure(`"${profileKey}" (forced-local)`, error)
    forgetFailedDescriptor(deps.backendPool, poolKey, entry)
    throw error
  })
  deps.backendPool.set(poolKey, entry)

  return entry.connectionPromise
}
