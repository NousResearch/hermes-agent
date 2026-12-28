import { LOCAL_CONNECTION_ID, registryBackendScopeKey } from '@hermes/shared'

import { USER_STOP } from '@/api/pending-stops'
import type { HermesConnection } from '@/global'
import { RECONNECT_ATTEMPT_TIMEOUT_MS, SOURCE_SWITCH_DIAL_TIMEOUT_MS, withTimeout } from '@/lib/with-timeout'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { gatewayState } from '@/store/gateway-registry-state'
import { normKey } from '@/store/gateway-socket-entry'
import { noteGatewaySocketState } from '@/store/gateway-socket-states'

// True when `profile`'s backend route resolves to the SHARED primary backend
// (global-remote case 3 in resolveProfileBackendRoute). Both shared-primary and
// pooled descriptors carry `profile` so WebSocket URL minting targets the right
// profile. `sharedPrimary` is the explicit discriminator; treating every tagged
// descriptor as shared strands local/own-remote pooled profiles on the default
// socket. Dialing a second socket at the shared descriptor is wrong — over SSH
// the second dial fails (tunnel/token are per-backend) and the closed socket
// poisons the active gateway with "not connected" even though the primary is
// open right next to it.
//
// A failed or timed-out lookup REJECTS; it never answers "not shared". On main
// every local profile rides the primary's one multiplexing gateway, and the
// lookup is slow exactly when that gateway is still booting — reading the
// timeout as "not shared" dialed a secondary whose own getConnection joined the
// same boot for another 20 s, then opened a second socket at the shared process
// (#120005). Callers surface the rejection as the switch/request failure.
export async function sharedPrimaryRoute(profile: string): Promise<boolean> {
  return (await sharedPrimaryConnection(profile)) !== null
}

/** `profile`'s descriptor when it rides the shared primary backend, else null. */
export async function sharedPrimaryConnection(profile: string): Promise<HermesConnection | null> {
  const desktop = window.hermesDesktop

  if (!desktop) {
    return null
  }

  // Unbounded IPC round-trip into main (#93454): bound it so a wedge rejects.
  const conn = await withTimeout(
    desktop.getConnection(profile),
    RECONNECT_ATTEMPT_TIMEOUT_MS,
    `Timed out resolving the shared-primary route for profile "${profile}"`
  )

  return conn?.sharedPrimary === true ? conn : null
}

// Scopes whose last route resolution rode the primary socket (shared primary /
// shared remote). A HINT for passive readers only (gateway.ts gatewayRouteState);
// requests still resolve the route per call. Each hint is bound to the primary
// socket + connection it was learned on: after a soft re-home the same profile
// may live on another backend, so a hint from the old primary must not key it
// as `primary:<profile>` under the new one.
export interface PrimaryIdentity {
  connectionId: null | string
  gateway: unknown
  generation?: number
}

const primaryRiders = new Map<string, PrimaryIdentity>()
const routeGenerations = new Map<string, number>()
const COMPOSITE_SCOPE_PREFIX = 'conn:'

// Keep bare profile names (from legacy `gatewayForProfile`) and explicit composite scopes (from
// `probePrimaryRider` / `gatewayRouteState`) in the same key space when the primary connection id
// is known, without collapsing another connection's composite scope onto the primary.
function canonicalRiderScope(scope: string, connectionId: null | string): string {
  const normalized = scope.trim()

  if (!connectionId || normalized.startsWith(COMPOSITE_SCOPE_PREFIX)) {
    return normalized
  }

  return registryBackendScopeKey(connectionId, normalized)
}

// A profile can move without replacing the primary. Capture both before IPC.
export const primaryIdentity = (scope: string): PrimaryIdentity => {
  const connectionId = $primaryGatewayRoute.get().connectionId
  const key = canonicalRiderScope(scope, connectionId)

  return {
    connectionId,
    gateway: gatewayState().primaryGateway,
    generation: routeGenerations.get(key)
  }
}

export function forgetPrimaryRiders(scopes: string[]): void {
  const connectionId = $primaryGatewayRoute.get().connectionId
  const gateway = gatewayState().primaryGateway
  const keys = new Set<string>()

  for (const scope of scopes) {
    const trimmed = scope.trim()
    keys.add(trimmed)

    // Only expand a bare local profile name onto the composite key when the primary itself is
    // local; a remote primary's same-named profile (e.g. `conn:remote-1::work`) is distinct.
    if (connectionId === LOCAL_CONNECTION_ID) {
      keys.add(canonicalRiderScope(trimmed, connectionId))
    }
  }

  // Check exact literal keys so a bare local scope never inspects or notifies for a remote rider.
  const changed = [...keys].some(scope => {
    const owner = primaryRiders.get(scope)

    return Boolean(owner && owner.gateway === gateway && owner.connectionId === connectionId)
  })

  for (const scope of keys) {
    primaryRiders.delete(scope)
    routeGenerations.set(scope, (routeGenerations.get(scope) ?? 0) + 1)
  }

  if (changed) {
    noteGatewaySocketState()
  }
}

export function notePrimaryRider(owner: PrimaryIdentity, scope: string, rides: boolean): boolean {
  const current = primaryIdentity(scope)
  const key = canonicalRiderScope(scope, current.connectionId)
  // A late answer still belongs to its request, but cannot update passive readers.
  const samePrimary = owner.gateway === current.gateway && owner.connectionId === current.connectionId
  if (!samePrimary || owner.generation !== current.generation) {
    return rides
  }

  const changed = rides !== isPrimaryRider(key, current)

  if (rides) {
    primaryRiders.set(key, owner)
  } else {
    primaryRiders.delete(key)
  }

  if (changed) {
    noteGatewaySocketState()
  }

  return rides
}

export function isPrimaryRider(scope: string, current = primaryIdentity(scope)): boolean {
  const owner = primaryRiders.get(canonicalRiderScope(scope, current.connectionId))

  return Boolean(owner && owner.gateway === current.gateway && owner.connectionId === current.connectionId)
}

/**
 * Binds a person's Stop on the client that already owns `scope` before the route lookup awaits:
 * a snapshot that client receives meanwhile must not move the Stop to a newer run. The window's
 * own profile goes straight to the primary, so it needs no pin.
 */
export function pinStopBeforeLookup(
  method: string,
  params: Record<string, unknown>,
  key: string,
  scope = key
): Record<string, unknown> {
  if (method !== 'session.interrupt' || !(USER_STOP in params)) {
    return params
  }

  const registry = gatewayState()

  if (scope === key && key === registry.primaryProfile) {
    return params
  }

  if (isPrimaryRider(scope)) {
    return registry.primaryGateway?.pinRoutedStop(params, key) ?? params
  }

  return registry.secondaries.get(scope)?.gateway.pinRoutedStop(params) ?? params
}

/** A bare profile routes directly to the primary only for its own profile.
 *  Other profiles may have a dedicated backend, even on the same machine. */
export function primaryConnectionForProfile(profile: string): null | string {
  return normKey(profile) === gatewayState().primaryProfile ? $primaryGatewayRoute.get().connectionId : null
}

export function isPrimaryRegistryRoute(connectionId: null | string, profile: string): boolean {
  const id = String(connectionId ?? '').trim()

  return Boolean(id) && id === primaryConnectionForProfile(profile)
}

/** True when `connectionId` is the window's already-attached source AND main
 *  says `profile` rides the backend that source's primary socket is already
 *  connected to — a one-host-many-profiles remote (`sharedRemote`, #96493) or
 *  the one local host backend that serves every local profile under
 *  multiplex-only (`sharedPrimary`, #118246). Either way a registry secondary
 *  would be a SECOND WebSocket to the SAME process: on a remote it accept/closes
 *  in ~30ms and never runs `session.create`; on the local host backend it joins
 *  the chat's transport fan-out and the renderer receives every event twice
 *  (garbled streaming text + a duplicate interim bubble, #120005). Isolated
 *  SSH/pooled backends (neither flag) still get their own secondary. */
export async function ridesPrimaryBackend(connectionId: null | string, profile: string): Promise<boolean> {
  return (await primaryBackendRoute(connectionId, profile)).rides
}

export interface PrimaryBackendRoute {
  /** The descriptor main returned for the route; null when the probe failed open. */
  connection: HermesConnection | null
  rides: boolean
}

/** `ridesPrimaryBackend`, plus the agent's own descriptor main answered with. */
export async function primaryBackendRoute(connectionId: null | string, profile: string): Promise<PrimaryBackendRoute> {
  const id = String(connectionId ?? '').trim()
  const key = normKey(profile)
  const offPrimary = { connection: null, rides: false }

  if (!id || id !== $primaryGatewayRoute.get().connectionId) {
    return offPrimary
  }

  if (isPrimaryRegistryRoute(id, key)) {
    return offPrimary
  }

  const desktop = window.hermesDesktop

  if (!desktop?.getConnectionFor) {
    return offPrimary
  }

  // Local owner routes need the pooled registry dial's budget: keep one probe alive rather than
  // timing out and repeating the same dial. Remote probe failures still ride the primary.
  try {
    const conn = await withTimeout(
      desktop.getConnectionFor({ connectionId: id, profile: key }),
      $primaryGatewayRoute.get().mode === 'local' ? SOURCE_SWITCH_DIAL_TIMEOUT_MS : RECONNECT_ATTEMPT_TIMEOUT_MS,
      `Timed out resolving the backend route for "${key}"`
    )

    const rides = conn?.sharedRemote === true || conn?.sharedPrimary === true

    return { connection: rides ? conn : null, rides }
  } catch (error) {
    // A failed remote probe rides primary to avoid a ghost socket (#96493).
    // A local probe must fail closed: guessing primary can mint a session on the
    // wrong owner (#101416), while a second dial can duplicate the host socket (#120005).
    if ($primaryGatewayRoute.get().mode === 'local') {
      throw error
    }

    return { connection: null, rides: true }
  }
}
