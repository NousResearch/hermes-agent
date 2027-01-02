import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { atom } from 'nanostores'

import { routeSessionId } from '@/app/routes'
import type { DesktopConnectionsRegistry } from '@/global'
import {
  $activeConnectionId,
  $connectionsRegistry,
  $pendingConnectionId,
  refreshConnectionsRegistry
} from '@/store/connections'
import {
  $gateway,
  activeGatewayConnectionId,
  activeGatewayRoute,
  dialedGatewayModeFor,
  primaryGatewayProfile
} from '@/store/gateway'
import { $dirtyPreviewUrls } from '@/store/preview-edit'
import {
  isMainWindow,
  isPeerInstanceWindow,
  reloadWithoutLaunchRoute,
  restartInPlace,
  restartOnConnection
} from '@/store/windows'

function restartOnSaved(registry: DesktopConnectionsRegistry, stays?: string): void {
  // The open chat went with its gateway. Any other page can stay.
  if (!stays && routeSessionId(window.location.hash.slice(1))) {
    window.history.replaceState(null, '', '#/')
  }

  const remotes = registry.connections.filter(row => row.kind !== 'local')
  // With an agent that can be added, Electron lists the local row only while it is usable.
  const saved = window.hermesDesktop?.localAgent
    ? [...remotes, ...registry.connections.filter(row => row.kind === 'local')]
    : remotes
  const find = (id: null | string) => saved.find(row => row.id === id)
  // Where the user is already heading comes first. Full Desktop shares the list and can leave it without a
  // primary that Light can use.
  const next =
    find($pendingConnectionId.get()) ??
    ($opening.get() ? undefined : (find(stays ?? null) ?? find(registry.primary) ?? saved[0]))

  if (next && next.id === stays) {
    restartInPlace(next.id, activeGatewayRoute().profile)
  } else if (next) {
    restartOnConnection(next.id)
  } else {
    // It was still starting up: open what a launch would. With no gateway left, that is setup.
    reloadWithoutLaunchRoute()
  }
}

/** What this window's own dial leads to, until it shows a connection. */
export const $opening = atom<null | string>(null)
let openings = 0
/** The profile that dial names. */
export const $openingProfile = atom<null | string>(null)

/** The window is about to dial its own gateway: *route*, or without a connection what Electron makes of it. */
export function noteOpening(route: null | undefined | { connectionId: null | string; profile?: null | string }): void {
  if (!window.hermesDesktop?.remoteOnlyBackend) {
    return
  }

  const turn = ++openings
  const id = route?.connectionId || null
  $opening.set(id)
  // A later dial that names none follows the same one.
  $openingProfile.set(route?.profile || $openingProfile.get())

  if (!id) {
    void window.hermesDesktop.getConnectionTarget?.(route?.profile).then(
      target => {
        if (turn === openings) {
          $opening.set(target)
        }
      },
      () => undefined
    )
  }
}

/** The gateway this window is opening, or else is on, is not in the list. The live connection says which it is on:
 *  for a moment after a removal the window can name another. An address that was never saved has no id. */
function isGone(registry: DesktopConnectionsRegistry | null): boolean {
  const id = $opening.get() ?? activeGatewayConnectionId()

  return Boolean(id && registry && !registry.connections.some(row => row.id === id))
}

/** The window is on a remote that was never saved: one named in the environment or for a single profile. */
function onUnsavedRemote(): boolean {
  const { connectionId, profile } = activeGatewayRoute()

  return (
    !connectionId &&
    !$opening.get() &&
    !$pendingConnectionId.get() &&
    (dialedGatewayModeFor(null, profile) ?? dialedGatewayModeFor(null, primaryGatewayProfile())) === 'remote'
  )
}

/** Light: a window never stays on a gateway that is no longer saved, whoever removed it and however the
 *  window came to it. It restarts on a saved one. A switch in place would leave the removed gateway
 *  usable until the next one answers. Full Desktop falls back to its own agent instead, and a pop-out
 *  keeps its chat. Unsaved file edits hold the restart until they are saved or discarded. */
export function followSavedGateways(): () => void {
  if (!window.hermesDesktop?.remoteOnlyBackend || !(isMainWindow() || isPeerInstanceWindow())) {
    return () => undefined
  }

  let checking = false
  const hasUnsavedEdits = () => Object.keys($dirtyPreviewUrls.get()).length > 0
  const listsLocal = (registry: DesktopConnectionsRegistry | null) =>
    Boolean(registry?.connections.some(row => row.id === LOCAL_CONNECTION_ID))
  let heldLocal = Boolean(window.hermesDesktop.localAgent) && listsLocal($connectionsRegistry.get())
  // Much of a window assumes This device is always there, and its socket closes before the list says it is gone.
  const lostLocal = (registry: DesktopConnectionsRegistry | null) =>
    heldLocal && Boolean(registry) && !listsLocal(registry)
  const mustLeave = (registry: DesktopConnectionsRegistry | null) => lostLocal(registry) || isGone(registry)

  const check = async () => {
    heldLocal ||= Boolean(window.hermesDesktop.localAgent) && listsLocal($connectionsRegistry.get())

    // The restart asks about unsaved edits, and staying would leave this window split between two gateways.
    if (checking || !mustLeave($connectionsRegistry.get()) || hasUnsavedEdits()) {
      return
    }

    checking = true

    try {
      // A gateway that was just added can be in front before this window has read the new list.
      const registry = await refreshConnectionsRegistry()

      // An edit may have begun during that read; saving or discarding it checks again.
      if (registry && mustLeave(registry) && !hasUnsavedEdits()) {
        // The page is on its way out. A second navigation on top of this one can crash it.
        stop()

        if (onUnsavedRemote()) {
          // Only the local agent can have gone.
          restartInPlace(null, activeGatewayRoute().profile)
        } else {
          restartOnSaved(registry, isGone(registry) ? undefined : (activeGatewayConnectionId() ?? undefined))
        }
      }
    } catch (error) {
      console.warn('[connections] Could not leave a removed gateway', error)
    } finally {
      checking = false
    }
  }

  const offShown = $activeConnectionId.listen(() => {
    openings += 1
    $opening.set(null)
  })

  const stops = [$gateway, $activeConnectionId, $connectionsRegistry, $opening, $dirtyPreviewUrls].map(store =>
    store.listen(() => void check())
  )
  const stop = () => [offShown, ...stops].forEach(off => off())

  if ($opening.get()) {
    void check()
  }

  return stop
}
