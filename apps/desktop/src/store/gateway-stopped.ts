/**
 * Machines whose Hermes gateway was stopped there on purpose. Reconnects leave it stopped, so the app
 * says so and offers to start it; it connects by itself once somebody starts it on that machine.
 */

import { atom } from 'nanostores'

import { translateNow } from '@/i18n'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { reconnectGateway } from '@/store/gateway-reconnect'
import { dismissNotification, notify } from '@/store/notifications'
import { $gatewayState } from '@/store/session'

import { sshGatewayAttachErrorKind } from '../../../shared/src/ssh-gateway-attach-errors'

const NOTICE_ID = 'gateway-stopped'

/** Saved connections whose last dial found the gateway stopped. */
export const $stoppedGateways = atom<readonly string[]>([])

const primaryMachine = () => $primaryGatewayRoute.get().connectionId ?? $connectionsRegistry.get()?.primary ?? ''

/** Whether the window's own machine is one of them. */
export const windowGatewayStopped = () => $stoppedGateways.get().includes(primaryMachine())

const machineLabel = (id: string) =>
  $connectionsRegistry
    .get()
    ?.connections.find(row => row.id === id)
    ?.label.trim() || id

/** Start the gateway the user asked for (null: the window's own machine), then reconnect with *redial*. */
export async function startStoppedGateway(connectionId: null | string, redial: () => unknown): Promise<void> {
  await window.hermesDesktop?.startSshGateway?.(connectionId ?? primaryMachine())
  await redial()
}

/** A dial of *connectionId* (null: the window's own machine) settled; a null *error* means it connected.
 *  The machine the window shows also gets a notice. */
export function noteGatewayStopped(connectionId: null | string, error: unknown, shown = false): void {
  const id = connectionId ?? primaryMachine()
  const stopped = sshGatewayAttachErrorKind(error) === 'gateway-stopped'

  if (stopped !== $stoppedGateways.get().includes(id)) {
    $stoppedGateways.set(stopped ? [...$stoppedGateways.get(), id] : $stoppedGateways.get().filter(row => row !== id))

    if (stopped && shown) {
      showNotice(id)
    }
  }
}

function showNotice(id: string): void {
  notify({
    action: {
      label: translateNow('boot.errors.startStoppedGateway'),
      onClick: () => void startStoppedGateway(id, reconnectGateway).catch(() => undefined)
    },
    durationMs: 0,
    id: NOTICE_ID,
    kind: 'warning',
    message: translateNow('boot.errors.gatewayStoppedDetail'),
    title: translateNow('boot.errors.gatewayStopped', machineLabel(id))
  })

  const off = $gatewayState.listen(state => {
    if (state === 'open') {
      off()
      dismissNotification(NOTICE_ID)
      noteGatewayStopped(id, null)
    }
  })
}
