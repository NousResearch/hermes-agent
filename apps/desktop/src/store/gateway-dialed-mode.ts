import { registryBackendScopeKey } from '@hermes/shared'

import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { gatewayState } from '@/store/gateway-registry-state'
import { normKey } from '@/store/gateway-socket-entry'

const g = gatewayState()

/**
 * Mode of the socket this window already dialed for `(connectionId, profile)`,
 * following gatewayForProfile's precedence: the primary socket when it serves
 * that profile, else a secondary's own descriptor. Null until one is dialed.
 */
export function dialedGatewayModeFor(connectionId: null | string, profile: string): 'local' | 'remote' | null {
  const id = String(connectionId ?? '').trim() || null
  const key = normKey(profile)

  const primary = $primaryGatewayRoute.get()

  if (key === g.primaryProfile && (!id || id === primary.connectionId) && primary.mode) {
    return primary.mode
  }

  const mode = g.secondaries.get(registryBackendScopeKey(id, key))?.connection?.mode

  return mode === 'local' || mode === 'remote' ? mode : null
}
