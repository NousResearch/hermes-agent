import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { closeMachineTerminals } from '@/app/right-sidebar/terminal/terminals'
import type { DesktopConnectionsRegistry } from '@/global'
import { withTimeout } from '@/lib/with-timeout'
import { triggerInPlaceBootRetry } from '@/store/boot'
import {
  $activeConnectionId,
  $pendingConnectionId,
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

/** Saved gateways are normally connected already, so a switch to one lands at once. */
const SWITCH_TIMEOUT_MS = 5_000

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

/** A gateway the user is switching to wins over any move made here. */
async function switchSettled(): Promise<void> {
  while ($pendingConnectionId.get()) {
    await new Promise<void>(resolve => {
      const off = $pendingConnectionId.listen(() => {
        off()
        resolve()
      })
    })
  }
}

async function resumeAfterRemoval(
  removedId: string,
  registry: DesktopConnectionsRegistry,
  preserveRoute: boolean
): Promise<void> {
  if (!window.hermesDesktop.remoteOnlyBackend) {
    return selectConnection(LOCAL_CONNECTION_ID, { preserveRoute: true })
  }

  // Full Desktop shares this list and can leave it without a primary that Light can use.
  const remote = registry.connections.filter(row => row.kind !== 'local')
  const next = remote.find(row => row.id === registry.primary) ?? remote[0]
  if (next) {
    await withTimeout(selectConnection(next.id, { preserveRoute }), SWITCH_TIMEOUT_MS, 'No answer').catch(() => undefined)
    // Still dialing that one is no reason to wait. Anything else in progress is the user's own pick.
    if ($pendingConnectionId.get() !== next.id) {
      await switchSettled()
    }
    if ($activeConnectionId.get() === removedId) {
      // A switch keeps the old gateway in front until the new one answers, and this one is gone.
      // Start over on what is saved: startup shows that it is connecting, and offers another gateway.
      await window.hermesDesktop.resetBootstrap()
      reloadWithoutLaunchRoute()
    }
    return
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
  const registry = await refreshConnectionsRegistry()
  await switchSettled()
  if (registry && $activeConnectionId.get() === connectionId) {
    clearRemovedDraftBinding(connectionId)
    await resumeAfterRemoval(connectionId, registry, false)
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
    await resumeAfterRemoval(connectionId, registry, true)
  }

  void refreshFleetRoster({ force: true }).catch(() => undefined)

  return registry
}
