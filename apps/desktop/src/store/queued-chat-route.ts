import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { useStoresSelector } from '@/lib/use-session-slice'
import { cloudMachineAsleep } from '@/store/cloud-machine-sleep'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $openConnectionSockets } from '@/store/connection-sockets'
import { $fleetRoster } from '@/store/fleet-roster'
import { $activeGatewayRoute, $gateway, gatewayRouteState } from '@/store/gateway'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { gatewayState } from '@/store/gateway-registry-state'
import { $gatewaySocketStates } from '@/store/gateway-socket-states'
import { knownOwnerForSession } from '@/store/session-states'
import { isAuxiliaryWindow, isPeerInstanceWindow } from '@/store/windows'

/** `open`: the chat's own socket is up. `reachable`: its machine is connected, this agent's socket opens on demand.
 *  `offline`: no connection to the machine, or a sleeping Cloud machine. */
type QueuedChatRoute = 'offline' | 'open' | 'reachable'

const ROUTE_STORES = [
  $gatewaySocketStates,
  $openConnectionSockets,
  $primaryGatewayRoute,
  $gateway,
  $activeGatewayRoute,
  $connectionsRegistry,
  $fleetRoster
]

/** Only the main window keeps every saved machine connected (`keepGatewaysConnected`). In another one a machine
 *  without a socket may be up and idle, and nothing would ever connect it, so there the send dials. */
const keepsMachinesConnected = (): boolean => !isAuxiliaryWindow() && !isPeerInstanceWindow()

/** Whether any socket of this window to the machine is open. */
function machineConnected(connectionId: null | string): boolean {
  const { connectionId: primaryId, mode } = $primaryGatewayRoute.get()
  const onPrimary = !connectionId || connectionId === (primaryId ?? (mode === 'remote' ? null : LOCAL_CONNECTION_ID))

  return (
    (onPrimary && gatewayState().primaryGateway?.connectionState === 'open') ||
    Boolean(connectionId && $openConnectionSockets.get().has(connectionId))
  )
}

function queuedChatRoute(queueKey: null | string | undefined): QueuedChatRoute {
  const owner = knownOwnerForSession(queueKey)

  // An unknown owner is not "offline": the send looks it up.
  if (!owner) {
    return 'reachable'
  }

  const { connectionId, profile } = typeof owner === 'string' ? { connectionId: null, profile: owner } : owner
  const route = gatewayRouteState(connectionId, profile)

  if (route.open) {
    return 'open'
  }

  // A dropped socket comes back on its own reconnect; a send now would only race it.
  const socket = gatewayState().secondaries.get(route.key)
  const redialing = socket?.wantOpen && (socket.reconnecting || socket.reconnectTimer !== null)

  if (redialing || cloudMachineAsleep(connectionId)) {
    return 'offline'
  }

  return machineConnected(connectionId) || !keepsMachinesConnected() ? 'reachable' : 'offline'
}

/** Whether a queued chat has to wait for its machine: only the user's own Send may dial or wake it. */
export const queuedChatOffline = (queueKey: null | string | undefined): boolean =>
  queuedChatRoute(queueKey) === 'offline'

/** `queuedChatOffline`, following every socket's state reports. */
export function useQueuedChatOffline(queueKey: null | string | undefined): boolean {
  return useStoresSelector(ROUTE_STORES, () => queuedChatOffline(queueKey))
}

/** Every queue's route as one comparable value: it changes when one of their machines drops or comes back. */
export function useQueuedChatRoutes(queueKeys: string[]): string {
  return useStoresSelector(ROUTE_STORES, () => queueKeys.map(queuedChatRoute).join())
}
