import { isAgentToolsOnlyConnection, LOCAL_CONNECTION_ID } from '@hermes/shared'

import type { DesktopConnectionsRegistry } from '@/global'
import { cloudMachineAsleep } from '@/store/cloud-machine-sleep'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import { disposeSecondariesForConnection, gatewayRouteState, openGatewayForAgent } from '@/store/gateway'
import { keepRoute } from '@/store/gateway-kept-routes'
import { $primaryGatewayRoute, type PrimaryGatewayRoute } from '@/store/gateway-primary-route'

// Keep saved remote gateways connected so their sessions don't need a new dial on selection.
// This device belongs to an explicit open or the local primary, not to background maintenance.
const HOME_PROFILE = 'default'
const REDIAL_INTERVAL_MS = 30_000

/** The registry connections that need their own kept socket. */
function persistentGatewayIds(registry: DesktopConnectionsRegistry | null, primary: PrimaryGatewayRoute): string[] {
  // A synced Hermes Cloud machine is kept only once the roster found it awake: a kept socket to a
  // sleeping one redials it every tick and wakes it. Opening it from the UI still dials it.
  return (registry?.connections ?? [])
    .filter(c =>
      c.id !== LOCAL_CONNECTION_ID && c.id !== primary.connectionId &&
      !isAgentToolsOnlyConnection(c) && !cloudMachineAsleep(c.id)
    )
    .map(c => c.id)
}

/** A published route names the gateway the primary socket serves. Until one is
 *  published (boot, or a primary teardown), the primary's own gateway looks
 *  unserved and would get a duplicate socket. */
function primaryPublished(primary: PrimaryGatewayRoute): boolean {
  return Boolean(primary.connectionId || primary.mode)
}

/** Start keeping the other remote gateways connected. Returns the teardown. */
export function startPersistentGateways(): () => void {
  const pins = new Map<string, () => void>()

  const reconcile = () => {
    const primary = $primaryGatewayRoute.get()

    if (!primaryPublished(primary)) {
      return
    }

    const registry = $connectionsRegistry.get()
    const rows = registry?.connections ?? []
    const wanted = new Set(persistentGatewayIds(registry, primary))

    for (const [connectionId, release] of pins) {
      if (!wanted.has(connectionId)) {
        pins.delete(connectionId)
        release()

        // Dialed before it was known to have no Hermes: its socket would retry for good.
        if (isAgentToolsOnlyConnection(rows.find(row => row.id === connectionId))) {
          disposeSecondariesForConnection(connectionId)
        }
      }
    }

    for (const connectionId of wanted) {
      if (!pins.has(connectionId)) {
        pins.set(connectionId, keepRoute(connectionId, HOME_PROFILE))
      }

      // The kept route itself: another profile's open socket on the same
      // gateway does not carry this one.
      if (!gatewayRouteState(connectionId, HOME_PROFILE).open) {
        // The gateway owns backoff and parking; maintenance is not a user retry.
        void openGatewayForAgent(connectionId, HOME_PROFILE, { automaticReconnect: true }).catch(() => undefined)
      }
    }
  }

  const offRegistry = $connectionsRegistry.subscribe(reconcile)
  const offPrimary = $primaryGatewayRoute.listen(reconcile)
  const offRoster = $fleetRoster.listen(reconcile)
  const timer = setInterval(reconcile, REDIAL_INTERVAL_MS)

  return () => {
    clearInterval(timer)
    offRegistry()
    offPrimary()
    offRoster()

    for (const release of pins.values()) {
      release()
    }

    pins.clear()
  }
}

let stopKeeping: (() => void) | null = null

/** The window-lifetime keeper: starts once, later calls are no-ops. */
export function keepGatewaysConnected(): void {
  stopKeeping ??= startPersistentGateways()
}

import.meta.hot?.dispose(() => {
  stopKeeping?.()
  stopKeeping = null
})
