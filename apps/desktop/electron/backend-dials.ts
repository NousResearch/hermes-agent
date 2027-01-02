import type { BackendDialClaims } from './backend-dial-claim'
import {
  backendScopeKey,
  backendScopePrefix,
  LOCAL_CONNECTION_ID,
  type RegistryLocalRoute
} from './connection-registry'
import { assertConnectionAllowed } from './desktop-remote-route'
import { primaryDialClaimKey } from './primary-boot-join'
import { type RegistryLocalDialIntent, retriesForcedLocal } from './registry-local-backend'

export interface DialScope extends RegistryLocalDialIntent {
  inheritsPrimary?: boolean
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
const localRetryKey = (poolKey: string) => `${poolKey}\u0000retry`

/**
 * Every shared backend dial. A caller joins a dial already in flight only when both go to the same machine: the key
 * names the machine, not just the agent. An agent's bare name can mean this computer or a remote, and changes meaning
 * while a dial is in flight ("Make primary", a removed override).
 */
export function createBackendDials({ claims, localRoute, primaryProfile, ridesRemote }: BackendDialsDeps) {
  const isThisDevice = (connectionId: null | string | undefined) => String(connectionId ?? '').trim() === LOCAL_CONNECTION_ID
  const named = (profile: null | string | undefined) => String(profile ?? '').trim() || primaryProfile()

  const key = (connectionId: null | string | undefined, profile: null | string | undefined, scope: DialScope = {}) => {
    // Light has no This device: refused before it can join a dial.
    assertConnectionAllowed(connectionId)

    if (String(connectionId ?? '').trim() && !isThisDevice(connectionId)) {
      return backendScopeKey(connectionId, profile)
    }

    const route = isThisDevice(connectionId) ? localRoute(profile, scope) : null

    if (route && !route.delegate) {
      // An explicit retry cannot inherit an automatic cooldown rejection.
      // Both claims still join an actual start through the descriptor pool.
      return retriesForcedLocal(scope) ? localRetryKey(route.poolKey) : route.poolKey
    }

    const name = named(profile)

    return primaryDialClaimKey(ridesRemote(name) ? remoteKey(name) : name, Boolean(scope.inheritsPrimary))
  }

  /** A This device request never goes out on another machine's backend, unless the agent's saved route is that remote. */
  const checked = <T>(connectionId: null | string | undefined, profile: null | string | undefined, backend: T, scope: DialScope = {}): T => {
    const remote = (backend as { mode?: string } | null)?.mode === 'remote'

    if (remote && isThisDevice(connectionId) && !(localRoute(profile, scope).delegate && ridesRemote(named(profile)))) {
      throw new Error('This device was about to be answered by another machine; nothing was sent. Try again.')
    }

    return backend
  }

  return {
    checked,
    /** A route edit invalidates claims made under the old decision, including for This device. */
    forget: (profile: string) => {
      for (const held of [profile, remoteKey(profile)]) {
        claims.forget(held)
        claims.forget(primaryDialClaimKey(held, true))
      }

      const local = `${backendScopePrefix(LOCAL_CONNECTION_ID)}${profile}`
      claims.forget(local)
      claims.forget(localRetryKey(local))
    },
    key,
    run: async <T>(connectionId: null | string | undefined, profile: null | string | undefined, dial: () => Promise<T> | T, scope: DialScope = {}) =>
      checked(connectionId, profile, await claims.run(key(connectionId, profile, scope), dial), scope)
  }
}
