import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { closeMachineTerminals } from '@/app/right-sidebar/terminal/terminals'
import type { DesktopConnectionsRegistry } from '@/global'
import { triggerInPlaceBootRetry } from '@/store/boot'
import { selectConnection, setConnectionsRegistry } from '@/store/connections'
import { refreshFleetRoster } from '@/store/fleet-roster'
import { $newChatConnectionId, $newChatProfile, $newChatRoute, captureNewChatSource } from '@/store/profile'
import { reloadWithoutLaunchRoute, windowConnectionOverride } from '@/store/windows'

export interface DisconnectConnectionOptions {
  activeConnectionId: null | string
  onRegistry?: (registry: DesktopConnectionsRegistry) => void
}

function clearRemovedDraftBinding(connectionId: string): void {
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

async function resumeAfterRemoval(registry: DesktopConnectionsRegistry): Promise<void> {
  if (!window.hermesDesktop.remoteOnlyBackend) {
    return selectConnection(LOCAL_CONNECTION_ID, { preserveRoute: true })
  }

  if (registry.primary && registry.connections.some(row => row.id === registry.primary && row.kind !== 'local')) {
    return selectConnection(registry.primary, { preserveRoute: true })
  }

  // No primary to dial. Drop the old descriptor before asking startup to
  // present the same choice as a fresh install, not a non-existent local agent.
  const { ok } = await window.hermesDesktop.resetBootstrap()
  if (windowConnectionOverride()) {
    return reloadWithoutLaunchRoute()
  }
  if (!ok || !triggerInPlaceBootRetry()) {
    window.location.reload()
  }
}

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

  clearRemovedDraftBinding(connectionId)
  if (wasActive && connectionId !== LOCAL_CONNECTION_ID) {
    await resumeAfterRemoval(result.registry)
  }

  void refreshFleetRoster({ force: true }).catch(() => undefined)

  return result.registry
}
