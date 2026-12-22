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
import {
  isMainWindow,
  isPeerInstanceWindow,
  reloadWithoutLaunchRoute,
  restartOnConnection
} from '@/store/windows'

export interface DisconnectConnectionOptions {
  activeConnectionId: null | string
  onRegistry?: (registry: DesktopConnectionsRegistry) => void
}

/** How long a removed gateway may stay in front. Saved ones are normally connected already, so a move lands at once. */
const LEAVE_TIMEOUT_MS = 5_000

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

/** Resolves once no gateway switch is under way. */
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

/** Light: take this window off a gateway that is no longer saved, wherever it is by now. */
async function leaveGateway(
  removedId: string,
  registry: DesktopConnectionsRegistry,
  preserveRoute: boolean
): Promise<void> {
  const inFront = () => $activeConnectionId.get() === removedId
  // Full Desktop shares this list and can leave it without a primary that Light can use.
  const saved = registry.connections.filter(row => row.kind !== 'local')
  const next = saved.find(row => row.id === registry.primary) ?? saved[0]

  const move = async () => {
    // A gateway the user is switching to, before or during this, wins.
    if (inFront()) {
      await switchSettled()
    }
    clearRemovedDraftBinding(removedId)
    if (inFront() && next) {
      await selectConnection(next.id, { preserveRoute })
      await switchSettled()
    }
  }
  await withTimeout(move(), LEAVE_TIMEOUT_MS, 'Still connecting').catch(() => undefined)

  if (!inFront()) {
    return
  }

  if (next) {
    // A switch keeps the old gateway in front until the new one answers, and this one is gone. Start
    // over on the one being dialed: startup shows that it is connecting, and offers another gateway.
    const { id } = saved.find(row => row.id === $pendingConnectionId.get()) ?? next
    await window.hermesDesktop.resetBootstrap().catch(() => undefined)

    return id === registry.primary ? reloadWithoutLaunchRoute() : restartOnConnection(id)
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

  if (registry && $activeConnectionId.get() === connectionId) {
    await leaveGateway(connectionId, registry, false)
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

  if (window.hermesDesktop.remoteOnlyBackend) {
    await leaveGateway(connectionId, registry, true)
  } else {
    clearRemovedDraftBinding(connectionId)

    if (wasActive && connectionId !== LOCAL_CONNECTION_ID) {
      await selectConnection(LOCAL_CONNECTION_ID, { preserveRoute: true })
    }
  }

  void refreshFleetRoster({ force: true }).catch(() => undefined)

  return registry
}
