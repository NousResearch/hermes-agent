import { routeSessionId } from '@/app/routes'
import type { DesktopConnectionsRegistry } from '@/global'
import {
  $activeConnectionId,
  $connectionsRegistry,
  $pendingConnectionId,
  refreshConnectionsRegistry
} from '@/store/connections'
import { isMainWindow, isPeerInstanceWindow, reloadWithoutLaunchRoute, restartOnConnection } from '@/store/windows'

/** This window shows a gateway that is not in the list. One that was never saved (an env address) has no id. */
function showsUnsaved(registry: DesktopConnectionsRegistry | null): boolean {
  const id = $activeConnectionId.get()

  return Boolean(id && registry && !registry.connections.some(row => row.id === id))
}

function restartOnSaved(registry: DesktopConnectionsRegistry): void {
  // The open chat went with its gateway. Any other page can stay.
  if (routeSessionId(window.location.hash.slice(1))) {
    window.history.replaceState(null, '', '#/')
  }

  const saved = registry.connections.filter(row => row.kind !== 'local')
  const find = (id: null | string) => saved.find(row => row.id === id)
  // Where the user is already heading comes first. Full Desktop shares the list and can leave it without a
  // primary that Light can use.
  const next = find($pendingConnectionId.get()) ?? find(registry.primary) ?? saved[0]

  if (next) {
    restartOnConnection(next.id)
  } else {
    // Startup offers setup, as on a fresh install.
    reloadWithoutLaunchRoute()
  }
}

/** Light: a window never stays on a gateway that is no longer saved, whoever removed it and however the
 *  window came to show it. It restarts on a saved one. A switch in place would leave the removed gateway
 *  usable until the next one answers. Full Desktop falls back to its own agent instead, and a pop-out
 *  keeps its chat. */
export function followSavedGateways(): () => void {
  if (!window.hermesDesktop?.remoteOnlyBackend || !(isMainWindow() || isPeerInstanceWindow())) {
    return () => undefined
  }

  let checking = false

  const check = async () => {
    if (checking || !showsUnsaved($connectionsRegistry.get())) {
      return
    }

    checking = true

    try {
      // A gateway that was just added can be in front before this window has read the new list.
      const registry = await refreshConnectionsRegistry()

      if (registry && showsUnsaved(registry)) {
        restartOnSaved(registry)
      }
    } catch (error) {
      console.warn('[connections] Could not leave a removed gateway', error)
    } finally {
      checking = false
    }
  }

  const offActive = $activeConnectionId.listen(() => void check())
  const offRegistry = $connectionsRegistry.listen(() => void check())

  return () => {
    offActive()
    offRegistry()
  }
}
