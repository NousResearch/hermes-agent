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

export function recoverRegisteredPrimaryGateway(gateway: HermesGateway): Promise<PrimaryGatewayRecoveryResult> | null {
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
  if (inFlight) {
    if (!options?.forceRevalidate || inFlightForceRevalidate) {
      return inFlight
    }

    // Fence the queued forced retry to the selection it was requested for: a
    // machine switch while waiting must not redirect it onto the new route.
    const epoch = $gatewayActivationEpoch.get()
    const owner = activeHandler

    return inFlight
      .catch(() => undefined)
      .then(() =>
        activeHandler === owner && $gatewayActivationEpoch.get() === epoch ? reconnectGateway(options) : undefined
      )
  }

  const handler = activeHandler

  if (!handler) {
    return Promise.reject(new Error('Gateway reconnect is unavailable'))
  }

  inFlightForceRevalidate = options?.forceRevalidate === true
  inFlight = Promise.resolve()
    .then(() => handler(options))
    .finally(() => {
      inFlight = null
      inFlightForceRevalidate = false
    })

  return inFlight
}

/** Toast button that re-dials the active connection — attached wherever a
 *  send fails because Hermes is offline (sudo/secret/approval prompts …). */
export function reconnectAction(): { label: string; onClick: () => void } {
  return {
    label: translateNow('prompts.reconnect'),
    onClick: () => void reconnectGateway().catch(() => undefined)
  }
}
