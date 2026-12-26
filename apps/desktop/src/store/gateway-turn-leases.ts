import { registryBackendScopeKey } from '@hermes/shared'

import { gatewayState } from './gateway-registry-state'
import { isPrimaryRegistryRoute } from './gateway-shared-route'
import { normKey } from './gateway-socket-entry'

// Whole-turn lease bookkeeping keyed by `<route scope>\u0000<session id>`: the timers that settle a
// finished turn's lease and the release callbacks themselves live in the registry state.

export const turnLeaseKey = (scope: string, sessionId: string): string => `${scope}\u0000${sessionId}`

export function cancelTurnLeaseRelease(key: string): void {
  const timers = gatewayState().turnLeaseReleaseTimers
  const timer = timers.get(key)

  if (timer !== undefined) {
    clearTimeout(timer)
    timers.delete(key)
  }
}

/** True while a running turn holds a whole-turn lease on this route scope. */
export function hasTurnLeaseForScope(scope: string): boolean {
  const prefix = `${scope}\u0000`

  for (const key of gatewayState().turnLeases.keys()) {
    if (key.startsWith(prefix)) {
      return true
    }
  }

  return false
}

export function releaseTurnLeasesForScope(scope: string): void {
  const prefix = `${scope}\u0000`
  const { turnLeaseReleaseTimers, turnLeases } = gatewayState()

  for (const [key, timer] of [...turnLeaseReleaseTimers]) {
    if (key.startsWith(prefix)) {
      clearTimeout(timer)
      turnLeaseReleaseTimers.delete(key)
    }
  }

  for (const [key, release] of [...turnLeases]) {
    if (key.startsWith(prefix)) {
      release()
    }
  }
}

/** The turn's lease when nothing has to be dialed or retained for it (the primary route, or a
 *  lease another submit already holds), else null. Synchronous so a prompt can go on the wire in
 *  the Enter task: an await here yields to the optimistic render scheduled just before it. */
export function retainGatewayForSessionTurnNow(
  connectionId: null | string,
  profile: string,
  sessionId: string
): (() => void) | null {
  // Primary events do not flow through a Secondary's terminal-event listener.
  // Registering a no-op lease here would leave a phantom key that can suppress
  // the real hold if this route is later re-homed as a secondary.
  if (isPrimaryRegistryRoute(connectionId, normKey(profile))) {
    return () => undefined
  }

  const key = turnLeaseKey(registryBackendScopeKey(connectionId, normKey(profile)), sessionId)

  cancelTurnLeaseRelease(key)

  // A busy-session redirect/queue can submit again while the original turn is
  // still retained. The existing lease owns that turn; the extra submit must
  // not replace or release it. The no-op means "another caller owns the
  // shared lease", not "this caller acquired a separately releasable lease".
  return gatewayState().turnLeases.has(key) ? () => undefined : null
}
