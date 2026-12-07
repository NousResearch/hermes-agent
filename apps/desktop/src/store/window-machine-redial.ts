import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId } from '@/store/connections'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { reconnectGateway } from '@/store/gateway-reconnect'
import { machineOrderKey } from '@/store/portal-agent-order'
import { $gatewayState } from '@/store/session'

/**
 * The window's own machine, redialed only on the user's word. Every automatic path leaves a Cloud
 * primary parked on its Sign in again prompt alone (INTENT: background never wakes); these are the
 * two user acts that lift the park, each redialing it as the manual Reconnect does.
 */

/** The user's own open of an agent (a row click, Open chat) on the window's machine while its
 *  socket is down. Agents on another machine dial their own route and need nothing here. */
export async function redialWindowMachineForUserOpen(connectionId: null | string | undefined): Promise<void> {
  if (windowMachineUp() || machineOrderKey(connectionId ?? null) !== machineOrderKey(windowMachineRow())) {
    return
  }

  await reconnectGateway()
}

/** The user just finished the Nous sign-in a refused Cloud machine asked for: their request to reach
 *  it. A window whose own machine is a Cloud row still down redials it once; a pop-out parked at its
 *  open has no row to click, so without this it would wait forever after the sign-in. */
export async function redialParkedCloudWindowMachine(): Promise<void> {
  const row = windowMachineRow()

  if (windowMachineUp() || !$connectionsRegistry.get()?.connections.find(entry => entry.id === row)?.cloudMachineId) {
    return
  }

  await reconnectGateway()
}

/** Its live connection, else its primary ROW (a parked Cloud primary has no live connection yet). */
function windowMachineRow(): null | string {
  return (
    $activeConnectionId.get() ?? $primaryGatewayRoute.get().connectionId ?? $connectionsRegistry.get()?.primary ?? null
  )
}

function windowMachineUp(): boolean {
  const state = $gatewayState.get()

  return state === 'open' || state === 'connecting'
}
