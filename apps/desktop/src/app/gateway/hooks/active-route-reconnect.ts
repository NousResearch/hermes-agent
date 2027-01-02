import { RECONNECT_ATTEMPT_TIMEOUT_MS, withTimeout } from '@/lib/with-timeout'
import { $gateway, activeGateway, activeGatewayConnectionId, ensureActiveGatewayOpen } from '@/store/gateway'
import { $gatewaySwitching } from '@/store/gateway-switch'

import { revalidateGatewayDescriptor } from './wake-recovery'

/**
 * Manual recovery of the route serving now, when that route is not the primary:
 * revalidate its descriptor (forced recovery only), then close and reopen its
 * socket. Does nothing when the route moved while the revalidation was pending.
 */
export async function redialActiveSecondaryRoute(options: {
  forceRevalidate: boolean
  isCancelled: () => boolean
  revalidate:
    | ((options?: { connectionId?: string | null; force?: boolean; primary?: boolean }) => Promise<unknown>)
    | undefined
}): Promise<void> {
  const { forceRevalidate, isCancelled, revalidate } = options

  if (forceRevalidate) {
    // Re-picking the serving secondary does not cancel recovery. Switching away
    // does, even if the same client is back before revalidation finishes.
    const serving = $gateway.get()
    let moved = false
    const stop = $gateway.listen(active => {
      if (active !== serving) {
        moved = true
      }
    })

    try {
      await withTimeout(
        revalidateGatewayDescriptor(revalidate, {
          connectionId: activeGatewayConnectionId(),
          force: true,
          primary: false
        }),
        RECONNECT_ATTEMPT_TIMEOUT_MS,
        'Timed out revalidating the gateway connection'
      ).catch(() => undefined)
    } finally {
      stop()
    }

    // The user switched machines while we waited: never close the socket that
    // replaced this route.
    if (isCancelled() || $gatewaySwitching.get() || moved || $gateway.get() !== serving) {
      return
    }
  }

  activeGateway()?.close('manual reconnect: active route revalidated')

  if (!(await ensureActiveGatewayOpen({ explicit: true }))) {
    throw new Error('Hermes gateway is not connected')
  }
}
