import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId } from '@/store/connections'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { reconnectGateway } from '@/store/gateway-reconnect'
import { machineOrderKey } from '@/store/portal-agent-order'
import { $gatewayState } from '@/store/session'

/**
 * The user's own open of an agent on the window's machine (a row click, Open chat) while that
 * machine's socket is down: a Cloud primary parked on its Sign in again prompt is the case. Every
 * automatic path leaves a parked primary alone; the user's click is what lifts the park, so it
 * redials the primary as the manual Reconnect does before the open asks the machine anything.
 * Agents on another machine dial their own route and need nothing here.
 */
export async function redialWindowMachineForUserOpen(connectionId: null | string | undefined): Promise<void> {
  const state = $gatewayState.get()

  if (state === 'open' || state === 'connecting') {
    return
  }

  const windowRow =
    $activeConnectionId.get() ?? $primaryGatewayRoute.get().connectionId ?? $connectionsRegistry.get()?.primary ?? null

  if (machineOrderKey(connectionId ?? null) !== machineOrderKey(windowRow)) {
    return
  }

  await reconnectGateway()
}
