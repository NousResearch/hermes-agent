import type { HermesGateway } from '@/hermes'
import { translateNow } from '@/i18n'
import { $gatewayActivationEpoch } from '@/store/gateway-activation-epoch'

export type GatewayReconnectSource = 'manual' | 'restart-followthrough'

export interface PrimaryGatewayRecoveryResult {
  gateway: HermesGateway | null
  reauthError: unknown
}

type PrimaryGatewayRecoveryHandler = () => Promise<PrimaryGatewayRecoveryResult>

const primaryRecoveryHandlers = new WeakMap<HermesGateway, PrimaryGatewayRecoveryHandler>()

export function registerPrimaryGatewayRecovery(
  gateway: HermesGateway,
  handler: PrimaryGatewayRecoveryHandler
): () => void {
  primaryRecoveryHandlers.set(gateway, handler)

  return () => {
    if (primaryRecoveryHandlers.get(gateway) === handler) {
      primaryRecoveryHandlers.delete(gateway)
    }
  }
}

export function recoverRegisteredPrimaryGateway(
  gateway: HermesGateway
): Promise<PrimaryGatewayRecoveryResult> | null {
  const handler = primaryRecoveryHandlers.get(gateway)

  return handler ? handler() : null
}

export interface GatewayReconnectOptions {
  /**
   * Drop any cached remote backend descriptor before re-dialing instead of
   * trusting the public `/api/status` liveness probe (used by explicit 401/403
   * auth-failure recovery).
   */
  forceRevalidate?: boolean
  /**
   * Why the reconnect is running. `'manual'` (default) is an explicit user
   * recovery — the handler may unconditionally re-dial, including retrying a
   * credential that requires sign-in. `'restart-followthrough'` is the
   * automatic hand-off after a gateway restart: the socket often SURVIVED
   * (the restart targets the messaging gateway, not this client's backend),
   * so the handler probes first instead of force-closing a healthy socket.
   */
  source?: GatewayReconnectSource
}

type GatewayReconnectHandler = (options?: GatewayReconnectOptions) => Promise<void> | void

/** What a pending dial belongs to: the route the handler will actually serve.
 *  Read synchronously when a reconnect is requested and compared by identity. */
type GatewayReconnectRouteIdentity = () => unknown

let activeHandler: GatewayReconnectHandler | null = null
// Default fence until a registration names its own route: the activation epoch
// still separates one selection from the next.
let activeRouteIdentity: GatewayReconnectRouteIdentity = () => $gatewayActivationEpoch.get()
let inFlight: Promise<void> | null = null
let inFlightOwner: GatewayReconnectHandler | null = null
let inFlightRoute: unknown
let inFlightForceRevalidate = false

/**
 * @param routeIdentity what the handler's dial serves (default: the activation
 *   epoch). Pass one when the epoch moves for reasons that do not change the
 *   socket — a switch is REQUESTED before it is applied, and re-selecting the
 *   route already serving bumps it too.
 */
export function registerGatewayReconnect(
  handler: GatewayReconnectHandler,
  routeIdentity?: GatewayReconnectRouteIdentity
): () => void {
  activeHandler = handler
  activeRouteIdentity = routeIdentity ?? (() => $gatewayActivationEpoch.get())

  return () => {
    if (activeHandler === handler) {
      activeHandler = null
    }
  }
}

export function reconnectGateway(options?: GatewayReconnectOptions): Promise<void> {
  const handler = activeHandler
  const route = activeRouteIdentity()

  // Only the route that started a dial may join it. A request made after a
  // selection or handler swap used to share the previous route's dial, so it
  // never called the handler now in force and could even reject with the old
  // route's error.
  const routeDial = inFlight !== null && inFlightOwner === handler && Object.is(inFlightRoute, route) ? inFlight : null

  if (routeDial) {
    if (!options?.forceRevalidate || inFlightForceRevalidate) {
      return routeDial
    }

    // Fence the queued forced retry to the route it was requested for: a route
    // change while waiting must not re-dial the socket that replaced it.
    return routeDial
      .catch(() => undefined)
      .then(() =>
        activeHandler === handler && Object.is(activeRouteIdentity(), route) ? reconnectGateway(options) : undefined
      )
  }

  if (!handler) {
    return Promise.reject(new Error('Gateway reconnect is unavailable'))
  }

  const dial = Promise.resolve().then(() => handler(options))
  const owned = dial.finally(() => {
    // A superseded route's dial settling late must not clear the dial in force.
    if (inFlight === owned) {
      inFlight = null
      inFlightOwner = null
      inFlightForceRevalidate = false
    }
  })

  inFlight = owned
  inFlightOwner = handler
  inFlightRoute = route
  inFlightForceRevalidate = options?.forceRevalidate === true

  return owned
}

/** Toast button that re-dials the active connection — attached wherever a
 *  send fails because Hermes is offline (sudo/secret/approval prompts …). */
export function reconnectAction(): { label: string; onClick: () => void } {
  return {
    label: translateNow('prompts.reconnect'),
    onClick: () => void reconnectGateway().catch(() => undefined)
  }
}
