import { isGatewayReauthRequired, LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'

import type { DesktopConnectionsRegistry } from '@/global'
import { cloudSignInRefusalOf } from '@/lib/browser-transport'
import { wakingWhile } from '@/lib/cloud-waking'
import { CLOUD_WAKE_TIMEOUT_MS, RECONNECT_ATTEMPT_TIMEOUT_MS } from '@/lib/with-timeout'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { setPrimaryGatewayConnectionId } from '@/store/gateway'
import { $primaryGatewayRoute, type PrimaryGatewayRoute } from '@/store/gateway-primary-route'
import { windowProfileOverride } from '@/store/windows'

import type { ReconnectAttemptSource } from './wake-recovery'

/**
 * The window's primary when it is a Hermes Cloud machine (a row linked to a Cloud machine). A
 * Cloud machine is always available: asleep, waking or waiting on a sign-in, it is never a broken
 * install. So the app start never blocks on its dial, and the user's own reconnect waits out its
 * cold start inside the one budget both shells share (CLOUD_WAKE_TIMEOUT_MS), saying so.
 */
export function cloudPrimaryRow() {
  return cloudPrimaryRowOf($connectionsRegistry.get(), $primaryGatewayRoute.get())
}

function cloudPrimaryRowOf(registry: DesktopConnectionsRegistry | null, route: PrimaryGatewayRoute) {
  const id = windowPrimaryRowId(registry, route)

  return registry?.connections.find(row => row.id === id && row.cloudMachineId)
}

/** Whether the window's primary is a Cloud machine, for the app start's connecting screen: it never
 *  covers the shell for one (the machine is available; the user's open is its wake). The answer is
 *  derived from the subscribed values, so the React Compiler cannot memoize the first (empty) one. */
export function useIsCloudPrimary(): boolean {
  return Boolean(cloudPrimaryRowOf(useStore($connectionsRegistry), useStore($primaryGatewayRoute)))
}

/** The budget of one primary attempt: the user's own reconnect of a Cloud primary waits out its
 *  cold start; every other attempt keeps the reconnect-class budget. */
export function primaryAttemptBudget(source: ReconnectAttemptSource): number {
  return source === 'manual' && cloudPrimaryRow() ? CLOUD_WAKE_TIMEOUT_MS : RECONNECT_ATTEMPT_TIMEOUT_MS
}

/** *work* (one primary attempt) under the "Waking <name>…" notice when it is the user's own
 *  reconnect of a Cloud primary. */
export function wakingPrimary<T>(source: ReconnectAttemptSource, work: Promise<T>): Promise<T> {
  const row = source === 'manual' ? cloudPrimaryRow() : undefined

  return row ? wakingWhile(row.id, row.label || row.id, work) : work
}

/**
 * The app start's failed dial of a Cloud primary, parked instead of failing the start: a refused
 * Nous login (*recordRefusal* offers its one prompt) or an unreachable machine (asleep, still
 * cold-starting). The window records the primary as that remote machine and renders the normal
 * shell; the user's first open of it is the wake. Returns false for anything else (a gateway
 * re-auth, a non-Cloud primary), which keeps the app start's own retry and recovery.
 */
export function parkCloudPrimaryBoot(err: unknown, recordRefusal: (err: unknown) => unknown): boolean {
  const refused = cloudSignInRefusalOf(err)

  if (refused) {
    if (!recordRefusal(err)) {
      return false
    }

    setPrimaryGatewayConnectionId(refused.connectionId, 'remote')

    return true
  }

  const id = cloudPrimaryRow()?.id

  if (!id || isGatewayReauthRequired(err)) {
    return false
  }

  setPrimaryGatewayConnectionId(id, 'remote')

  return true
}

/** The saved row this window's primary is: its live route, else the machine the window was opened
 *  onto (a pop-out's own, before its first dial answers), else the app's primary. A pop-out never
 *  takes the app's primary for its own: that is another window's machine. */
export function windowPrimaryRowId(
  registry: DesktopConnectionsRegistry | null,
  route: PrimaryGatewayRoute
): null | string {
  return route.connectionId ?? openedOnMachine() ?? registry?.primary ?? null
}

/** The remote machine a window the user opened onto it (a session pop-out pinned to that machine)
 *  boots on, by its saved row id: that window's first dial is their open, so it may wake the
 *  machine. Read from the window's own URL: the registry may not be published yet at app start. */
export function openedOnMachine(): null | string {
  const connectionId = windowProfileOverride() ? new URLSearchParams(window.location.search).get('connectionId') : null

  return connectionId && connectionId !== LOCAL_CONNECTION_ID ? connectionId : null
}

/** *route* as this window's first dial asks for it: with `wake` when the user opened the window
 *  onto a remote machine (`startup`). */
export function startupRoute<T extends object>(route: T, startup: boolean): T & { wake?: true } {
  return startup && openedOnMachine() ? { ...route, wake: true } : route
}

/** The app start's first dial of this window: a window the user opened onto a remote (Cloud)
 *  machine waits out its cold start inside the wake budget, saying "Waking <name>…"; every other
 *  start keeps *budgetMs*. */
export function startupDial<T>(dial: Promise<T>, budgetMs: number): { budgetMs: number; dial: Promise<T> } {
  const id = openedOnMachine()
  const row = id ? $connectionsRegistry.get()?.connections.find(entry => entry.id === id) : undefined

  // A row the registry already knows is not a Cloud machine keeps the ordinary start.
  if (!id || (row && !row.cloudMachineId)) {
    return { budgetMs, dial }
  }

  return { budgetMs: Math.max(budgetMs, CLOUD_WAKE_TIMEOUT_MS), dial: wakingWhile(id, row?.label || id, dial) }
}
