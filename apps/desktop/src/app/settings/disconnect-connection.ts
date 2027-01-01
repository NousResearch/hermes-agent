import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { closeMachineTerminals } from '@/app/right-sidebar/terminal/terminals'
import type { DesktopConnectionsRegistry } from '@/global'
import { selectConnection, setConnectionsRegistry } from '@/store/connections'
import { refreshFleetRoster } from '@/store/fleet-roster'
import { $newChatConnectionId, $newChatProfile, $newChatRoute, captureNewChatSource } from '@/store/profile'

export interface DisconnectConnectionOptions {
  activeConnectionId: null | string
  onRegistry?: (registry: DesktopConnectionsRegistry) => void
}

export function clearRemovedDraftBinding(connectionId: string): void {
  const route = $newChatRoute.get()
  const source = $newChatConnectionId.get()

  if (route?.connectionId !== connectionId && source !== connectionId) {
    return
  }

  if (route?.connectionId === connectionId) {
    $newChatRoute.set(null)
  }

  if (source === connectionId) {
    captureNewChatSource(null)
  }

  $newChatProfile.set(null)
}

/**
 * Remove one saved connection and cleanly re-home the current window back to `local`
 * when the removed connection was active, keeping the current Settings route open.
 */
export async function disconnectSavedConnection(
  connectionId: string,
  options: DisconnectConnectionOptions
): Promise<DesktopConnectionsRegistry> {
  const bridge = window.hermesDesktop?.connections

  if (!bridge?.remove) {
    throw new Error('Connection removal is unavailable.')
  }

  const wasActive = options.activeConnectionId === connectionId
  // Its terminals end their shells there first: removal discards the credential they dial with.
  await closeMachineTerminals(connectionId)
  const result = await bridge.remove(connectionId)

  setConnectionsRegistry(result.registry)
  options.onRegistry?.(result.registry)

  // Light has no agent of its own to come back to: followSavedGateways restarts its windows elsewhere.
  if (wasActive && connectionId !== LOCAL_CONNECTION_ID && !window.hermesDesktop.remoteOnlyBackend) {
    await selectConnection(LOCAL_CONNECTION_ID, { preserveRoute: true })
  }

  clearRemovedDraftBinding(connectionId)
  void refreshFleetRoster({ force: true }).catch(() => undefined)

  return result.registry
}
