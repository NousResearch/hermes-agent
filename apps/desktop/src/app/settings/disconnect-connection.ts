import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import type { DesktopConnectionsRegistry } from '@/global'
import { selectConnection, setConnectionsRegistry } from '@/store/connections'
import { refreshFleetRoster } from '@/store/fleet-roster'
import {
  $newChatConnectionId,
  $newChatProfile,
  $newChatRoute,
  captureNewChatSource,
  requestFreshSession
} from '@/store/profile'
import { exitProjectScope } from '@/store/project-scope'
import { setActiveSessionId, setSelectedStoredSessionId } from '@/store/session'

export interface DisconnectConnectionOptions {
  activeConnectionId: null | string
  onRegistry?: (registry: DesktopConnectionsRegistry) => void
}

function clearRemovedDraftBinding(connectionId: string): void {
  if ($newChatConnectionId.get() !== connectionId && $newChatRoute.get()?.connectionId !== connectionId) {
    return
  }

  setActiveSessionId(null)
  setSelectedStoredSessionId(null)
  exitProjectScope()
  $newChatRoute.set(null)
  $newChatProfile.set('default')
  captureNewChatSource(LOCAL_CONNECTION_ID)
  requestFreshSession({ preserveRoute: true })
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
  const result = await bridge.remove(connectionId)

  setConnectionsRegistry(result.registry)
  options.onRegistry?.(result.registry)

  if (wasActive && connectionId !== LOCAL_CONNECTION_ID) {
    await selectConnection(LOCAL_CONNECTION_ID, { preserveRoute: true })
  }

  clearRemovedDraftBinding(connectionId)
  void refreshFleetRoster({ force: true }).catch(() => undefined)

  return result.registry
}
