import { routeSessionId } from '@/app/routes'
import type { DesktopConnectionsRegistry } from '@/global'
import {
  $activeConnectionId,
  $connectionsRegistry,
  $pendingConnectionId,
  refreshConnectionsRegistry
} from '@/store/connections'
import { $gateway, activeGatewayConnectionId } from '@/store/gateway'
import { $connection } from '@/store/session'
import {
  isMainWindow,
  isPeerInstanceWindow,
  reloadWithoutLaunchRoute,
  restartedConnection,
  restartOnConnection,
  windowConnectionOverride
} from '@/store/windows'

function restartOnSaved(registry: DesktopConnectionsRegistry, launching: boolean): void {
  // The open chat went with its gateway. Any other page can stay.
  if (routeSessionId(window.location.hash.slice(1))) {
    window.history.replaceState(null, '', '#/')
  }

  const saved = registry.connections.filter(row => row.kind !== 'local')
  const find = (id: null | string) => saved.find(row => row.id === id)
  // Where the user is already heading comes first. Full Desktop shares the list and can leave it without a
  // primary that Light can use.
  const next = find($pendingConnectionId.get()) ?? (launching ? undefined : (find(registry.primary) ?? saved[0]))

  if (next) {
    restartOnConnection(next.id)
  } else {
    // Startup opens what a launch would, or offers setup when no gateway is left.
    reloadWithoutLaunchRoute()
  }
}

/** What a window with no gateway in its address opens: the launch default, else the primary. */
async function launchGateway(): Promise<null | string> {
  const { connections, profile } = window.hermesDesktop
  const route = await profile?.getDefault?.()

  return route?.connectionId ?? (await connections?.list())?.primary ?? null
}

/** Light: a window never stays on a gateway that is no longer saved, whoever removed it and however the
 *  window came to it. It restarts on a saved one. A switch in place would leave the removed gateway
 *  usable until the next one answers. Full Desktop falls back to its own agent instead, and a pop-out
 *  keeps its chat. */
export function followSavedGateways(): () => void {
  if (!window.hermesDesktop?.remoteOnlyBackend || !(isMainWindow() || isPeerInstanceWindow())) {
    return () => undefined
  }

  const addressed = restartedConnection() ?? windowConnectionOverride()
  let opening = addressed
  let checking = false

  // Where the live connection goes, which for a moment after a removal is not what the window names. Until
  // there is one, what the window is opening. An address that was never saved has no id.
  const current = () => activeGatewayConnectionId() ?? ($connection.get() ? null : opening)

  const isGone = (registry: DesktopConnectionsRegistry | null) => {
    const id = current()

    return Boolean(id && registry && !registry.connections.some(row => row.id === id))
  }

  const check = async () => {
    if (checking || !isGone($connectionsRegistry.get())) {
      return
    }

    checking = true

    try {
      // A gateway that was just added can be in front before this window has read the new list.
      const registry = await refreshConnectionsRegistry()

      if (registry && isGone(registry)) {
        // The page is on its way out. A second navigation on top of this one can crash it.
        stop()
        restartOnSaved(registry, !addressed && !activeGatewayConnectionId())
      }
    } catch (error) {
      console.warn('[connections] Could not leave a removed gateway', error)
    } finally {
      checking = false
    }
  }

  if (!addressed) {
    // Unread, the window stays as it is and startup's own Retry remains.
    void launchGateway().then(
      id => (opening = id),
      () => undefined
    )
  }

  const stops = [$gateway, $activeConnectionId, $connectionsRegistry].map(store => store.listen(() => void check()))
  const stop = () => stops.forEach(off => off())

  return stop
}
