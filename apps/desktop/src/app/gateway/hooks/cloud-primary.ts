import { isGatewayReauthRequired, LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'

import type { DesktopConnectionsRegistry } from '@/global'
import { cloudSignInRefusalOf } from '@/lib/browser-transport'
import { isCloudColdStart } from '@/lib/cloud-cold-start'
import { clearCloudSignInRefused } from '@/lib/cloud-signin-refusal'
import { wakingWhile } from '@/lib/cloud-waking'
import { CLOUD_WAKE_TIMEOUT_MS, RECONNECT_ATTEMPT_TIMEOUT_MS, withTimeout } from '@/lib/with-timeout'
import { cloudDialFailure, noteCloudDialFailure } from '@/store/cloud-dial-failure'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId, refreshConnectionsRegistry } from '@/store/connections'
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
 *  cold start; every other attempt keeps the reconnect-class budget. ONE budget for the whole
 *  attempt (descriptor, then ticket): the clock answers what is left of it for each step. */
export function primaryAttemptClock(source: ReconnectAttemptSource): () => number {
  const deadline =
    Date.now() + (source === 'manual' && cloudPrimaryRow() ? CLOUD_WAKE_TIMEOUT_MS : RECONNECT_ATTEMPT_TIMEOUT_MS)

  return () => Math.max(1, deadline - Date.now())
}

/** The Cloud row the window's socket dials: its live connection (a Cloud machine the user switched
 *  to), else its primary row. */
function dialedCloudRow() {
  const registry = $connectionsRegistry.get()
  const id = $activeConnectionId.get() ?? windowPrimaryRowId(registry, $primaryGatewayRoute.get())

  return registry?.connections.find(row => row.id === id && row.cloudMachineId)
}

/** One window attempt settled (*err* null = connected) for the route it was made on (*current*:
 *  false once the user moved to another machine, whose state an old answer must not write). A Cloud
 *  machine's real failure (not its cold start, not a refused login, which has its own prompt) is
 *  kept with its reason: it then reads as what it is, and nothing redials it on its own until the
 *  user asks again. A good answer also lifts this window's refusal mark for it. */
export function notePrimaryDialOutcome(err: unknown, current = true): void {
  const row = current ? dialedCloudRow() : undefined

  if (!row) {
    return
  }

  noteCloudDialFailure(row.id, err && !cloudSignInRefusalOf(err) && !isCloudColdStart(err) ? err : null)

  if (!err) {
    clearCloudSignInRefused(row.id)
  }
}

/** *retry* (what a failed primary attempt asks for next), or none while the window's Cloud primary
 *  waits on the user after a real failure: nothing redials it in the background. */
export function retryUnlessWaitingOnUser<T extends string>(retry: T): 'none' | T {
  return cloudDialFailure(dialedCloudRow()?.id) ? 'none' : retry
}

/** *work* (one primary attempt) under the "Waking <name>…" notice when it is the user's own
 *  reconnect of a Cloud primary. */
export function wakingPrimary<T>(source: ReconnectAttemptSource, work: Promise<T>): Promise<T> {
  const row = source === 'manual' ? cloudPrimaryRow() : undefined

  return row ? wakingWhile(row.id, row.label || row.id, work) : work
}

/**
 * The app start's failed dial of a Cloud primary, parked instead of failing the start: a refused
 * Nous login (*recordRefusal* offers its one prompt) or its cold start (asleep, still starting:
 * `isCloudColdStart`). The window records the primary as that remote machine and renders the normal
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

  // Only its cold start (asleep, still starting) is "available"; a stopped machine, lost access, an
  // update it needs or a local gateway that will not start keep the start's failure, with its reason.
  const id = cloudPrimaryRow()?.id

  if (!id || isGatewayReauthRequired(err) || !isCloudColdStart(err)) {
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

/** The Cloud machine this window was opened onto, once the registry confirms the row is one (an
 *  SSH box or a hand-added OAuth row is not woken, nor said to be). */
function openedOnCloudRow() {
  const id = openedOnMachine()

  return id ? $connectionsRegistry.get()?.connections.find(entry => entry.id === id && entry.cloudMachineId) : undefined
}

/** *route* as this window's first dial asks for it: with `wake` when the user opened the window
 *  onto a confirmed Cloud machine (`startup`). */
export function startupRoute<T extends object>(route: T, startup: boolean): T & { wake?: true } {
  return startup && openedOnCloudRow() ? { ...route, wake: true } : route
}

/** How long a window opened onto a machine waits for the saved rows before its first dial, so it
 *  knows whether that machine is a Cloud one (the registry read answers in well under a second). */
const REGISTRY_WAIT_MS = 3_000

/** The app start's first dial of this window (*dial* starts it): a window the user opened onto a
 *  confirmed Cloud machine waits out its cold start inside the wake budget, saying "Waking
 *  <name>…"; every other start keeps *budgetMs*. A window opened onto a machine waits for the saved
 *  rows first (bounded), and without them starts as an ordinary one. */
export async function startupDial<T>(
  dial: () => Promise<T>,
  budgetMs: number
): Promise<{ budgetMs: number; dial: Promise<T> }> {
  if (openedOnMachine() && !$connectionsRegistry.get()) {
    await withTimeout(refreshConnectionsRegistry(), REGISTRY_WAIT_MS, 'Timed out reading the saved rows').catch(
      () => undefined
    )
  }

  const row = openedOnCloudRow()

  return row
    ? { budgetMs: Math.max(budgetMs, CLOUD_WAKE_TIMEOUT_MS), dial: wakingWhile(row.id, row.label || row.id, dial()) }
    : { budgetMs, dial: dial() }
}
