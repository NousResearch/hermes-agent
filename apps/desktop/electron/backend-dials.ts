import type { BackendDialClaims } from './backend-dial-claim'
import { backendScopeKey, LOCAL_CONNECTION_ID, type RegistryLocalRoute } from './connection-registry'
import { assertConnectionAllowed } from './desktop-remote-route'
import { primaryDialClaimKey } from './primary-boot-join'

export interface DialScope {
  authHost?: boolean
  inheritsPrimary?: boolean
  thisDeviceOnly?: boolean
}

export interface BackendDialsDeps {
  claims: BackendDialClaims
  /** Where This device's request for this agent goes: the decision ensureRegistryLocalBackend itself acts on. */
  localRoute: (profile: null | string | undefined, scope: DialScope) => RegistryLocalRoute
  primaryProfile: () => string
  /** The agent's own (v1) route answers from another machine right now. */
  ridesRemote: (profile: string) => boolean
}

const remoteKey = (profile: string) => `${profile}\u0000remote`

/**
 * Every shared backend dial. A caller joins a dial already in flight only when both go to the same machine: the key
 * names the machine, not just the agent. An agent's bare name can mean this computer or a remote, and changes meaning
 * while a dial is in flight ("Make primary", a removed override).
 */
export function createBackendDials({ claims, localRoute, primaryProfile, ridesRemote }: BackendDialsDeps) {
  const isThisDevice = (connectionId: null | string | undefined) =>
    String(connectionId ?? '').trim() === LOCAL_CONNECTION_ID
  const named = (profile: null | string | undefined) => String(profile ?? '').trim() || primaryProfile()

  const key = (connectionId: null | string | undefined, profile: null | string | undefined, scope: DialScope = {}) => {
    // Light has no This device: refused before it can join a dial.
    assertConnectionAllowed(connectionId)

    if (String(connectionId ?? '').trim() && !isThisDevice(connectionId)) {
      return backendScopeKey(connectionId, profile)
    }

    const route = isThisDevice(connectionId) ? localRoute(profile, scope) : null

    if (route && !route.delegate) {
      return route.poolKey
    }

    const name = named(profile)

    return primaryDialClaimKey(ridesRemote(name) ? remoteKey(name) : name, Boolean(scope.inheritsPrimary))
  }

  /** A This device request never goes out on another machine's backend, unless the agent's saved route is that remote. */
  const checked = <T>(
    connectionId: null | string | undefined,
    profile: null | string | undefined,
    backend: T,
    scope: DialScope = {}
  ): T => {
    const remote = (backend as { mode?: string } | null)?.mode === 'remote'

    if (remote && isThisDevice(connectionId) && !(localRoute(profile, scope).delegate && ridesRemote(named(profile)))) {
      throw new Error('This device was about to be answered by another machine; nothing was sent. Try again.')
    }

    return backend
  }

  return {
    checked,
    /** Drop the dials in flight for an agent's own route, whichever machine they go to. */
    forget: (profile: string) => {
      for (const held of [profile, remoteKey(profile)]) {
        claims.forget(held)
        claims.forget(primaryDialClaimKey(held, true))
      }
    },
    key,
    run: async <T>(
      connectionId: null | string | undefined,
      profile: null | string | undefined,
      dial: () => Promise<T> | T,
      scope: DialScope = {}
    ) => checked(connectionId, profile, await claims.run(key(connectionId, profile, scope), dial), scope)
  }
}
