import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { closeMachineTerminals } from '@/app/right-sidebar/terminal/terminals'
import type { DesktopConnectionsRegistry } from '@/global'
import { triggerInPlaceBootRetry } from '@/store/boot'
import {
  $activeConnectionId,
  refreshConnectionsRegistry,
  selectConnection,
  setConnectionsRegistry
} from '@/store/connections'
import { refreshFleetRoster } from '@/store/fleet-roster'
import { $newChatConnectionId, $newChatProfile, $newChatRoute, captureNewChatSource } from '@/store/profile'
import { isMainWindow, isPeerInstanceWindow, reloadWithoutLaunchRoute } from '@/store/windows'

export interface DisconnectConnectionOptions {
  activeConnectionId: null | string
  onRegistry?: (registry: DesktopConnectionsRegistry) => void
}

/** Removals this window asked for. It moves itself once they are done. */
const removing = new Set<string>()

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

async function resumeAfterRemoval(registry: DesktopConnectionsRegistry, preserveRoute: boolean): Promise<void> {
  if (!window.hermesDesktop.remoteOnlyBackend) {
    return selectConnection(LOCAL_CONNECTION_ID, { preserveRoute: true })
  }

  // Full Desktop shares this list and can leave it without a primary that Light can use.
  const remote = registry.connections.filter(row => row.kind !== 'local')
  const next = remote.find(row => row.id === registry.primary) ?? remote[0]
  if (next) {
    return selectConnection(next.id, { preserveRoute })
  }

  // Nothing left to dial. Electron dropped the old descriptor before it announced the removal, so startup
  // presents the same choice as a fresh install, not a non-existent local agent.
  if (!isMainWindow()) {
    return reloadWithoutLaunchRoute()
  }
  if (!triggerInPlaceBootRetry()) {
    window.location.reload()
  }
}

/** Light: another window, or another app sharing the list, removed the gateway this window is on. */
export async function leaveRemovedConnection(connectionId: string): Promise<void> {
  const movable = isMainWindow() || isPeerInstanceWindow()
  if (!window.hermesDesktop?.remoteOnlyBackend || !movable || removing.has(connectionId)) {
    return
  }
  if ($activeConnectionId.get() !== connectionId) {
    return
  }
  const registry = await refreshConnectionsRegistry()
  if (registry) {
    clearRemovedDraftBinding(connectionId)
    await resumeAfterRemoval(registry, false)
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
  removing.add(connectionId)
  let registry: DesktopConnectionsRegistry
  try {
    registry = (await bridge.remove(connectionId)).registry
  } finally {
    removing.delete(connectionId)
  }

  setConnectionsRegistry(registry)
  options.onRegistry?.(registry)

  clearRemovedDraftBinding(connectionId)
  if (wasActive && connectionId !== LOCAL_CONNECTION_ID) {
    await resumeAfterRemoval(registry, true)
  }

  void refreshFleetRoster({ force: true }).catch(() => undefined)

  return registry
}
