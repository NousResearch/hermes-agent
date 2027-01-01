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

let activeHandler: GatewayReconnectHandler | null = null
let inFlight: Promise<void> | null = null
let inFlightOwner: GatewayReconnectHandler | null = null
let inFlightEpoch = 0
let inFlightForceRevalidate = false

export function registerGatewayReconnect(handler: GatewayReconnectHandler): () => void {
  activeHandler = handler

  return () => {
    if (activeHandler === handler) {
      activeHandler = null
    }
  }
}

export function reconnectGateway(options?: GatewayReconnectOptions): Promise<void> {
  const handler = activeHandler
  const epoch = $gatewayActivationEpoch.get()

  // Only the route that started a dial may join it. A request made after a
  // selection or handler swap used to share the previous route's dial, so it
  // never called the handler now in force and could even reject with the old
  // route's error.
  const routeDial = inFlight !== null && inFlightOwner === handler && inFlightEpoch === epoch ? inFlight : null

  if (routeDial) {
    if (!options?.forceRevalidate || inFlightForceRevalidate) {
      return routeDial
    }

    // Fence the queued forced retry to the selection it was requested for: a
    // switch while waiting must not re-dial the route that replaced it.
    return routeDial
      .catch(() => undefined)
      .then(() => (activeHandler === handler && $gatewayActivationEpoch.get() === epoch ? reconnectGateway(options) : undefined))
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
  inFlightEpoch = epoch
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
