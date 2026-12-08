import { atom } from 'nanostores'

import type { GatewayServiceBridge, GatewayServiceStatus } from '@/global'
import { shouldOfferGatewayAutostart } from '@/lib/gateway-autostart'
import { notifyError } from '@/store/notifications'

/** Onboarding's one pending startup choice. It outlives any single panel, so switching provider flows
 *  (guide -> provider -> confirm, free tier -> other providers -> confirm) keeps what the user picked. */
export const $gatewayAutostartOffer = atom<{ keepRunning: boolean; status: GatewayServiceStatus | null }>({
  keepRunning: true,
  status: null
})

// Every status write takes a revision, so a slow get() never overwrites a newer onChanged result.
let revision = 0
let pendingRead: Promise<void> | null = null
let applying = false
let attached = 0
let detachBridge: (() => void) | null = null

function writeStatus(status: GatewayServiceStatus | null) {
  revision += 1
  $gatewayAutostartOffer.set({ ...$gatewayAutostartOffer.get(), status })
}

function readStatus(bridge: GatewayServiceBridge): Promise<void> {
  // A second panel or a remount while the first read is in flight shares it instead of spawning another CLI.
  if (pendingRead) {
    return pendingRead
  }

  const version = ++revision

  const read = bridge
    .get()
    .then(
      status => status,
      () => null
    )
    .then(status => {
      if (revision === version) {
        writeStatus(status)
      }
    })
    .finally(() => {
      if (pendingRead === read) {
        pendingRead = null
      }
    })

  pendingRead = read

  return read
}

export function attachGatewayAutostartBridge(bridge: GatewayServiceBridge) {
  attached += 1

  if (attached === 1) {
    detachBridge = bridge.onChanged(writeStatus)
  }

  void readStatus(bridge)

  return () => {
    attached -= 1

    if (attached === 0) {
      detachBridge?.()
      detachBridge = null
    }
  }
}

export function setGatewayAutostartKeepRunning(keepRunning: boolean) {
  $gatewayAutostartOffer.set({ ...$gatewayAutostartOffer.get(), keepRunning })
}

/** Back to a fresh, pre-checked offer (a new onboarding run, or tests). */
export function resetGatewayAutostartOffer() {
  revision += 1
  pendingRead = null
  applying = false
  $gatewayAutostartOffer.set({ keepRunning: true, status: null })
}

/** What the onboarding switch showed when the user clicked: whether it was rendered at all, and its value. */
export interface GatewayAutostartSeen {
  keepRunning: boolean
  offered: boolean
}

function seenNow(): GatewayAutostartSeen {
  const { keepRunning, status } = $gatewayAutostartOffer.get()

  return { keepRunning, offered: shouldOfferGatewayAutostart(status) }
}

/** Applies the choice the user could see when they clicked, once. Callers pass that click-time snapshot
 *  (the panel may apply after an exit animation). A completion before the offer rendered (first status read
 *  still pending, or nothing to offer) changes nothing and never waits on the read: the switch was never
 *  shown, so there is no choice to apply; Settings stays the way back. Best-effort: never throws. */
export async function applyGatewayAutostart(
  bridge: GatewayServiceBridge,
  failedCopy: string,
  seen: GatewayAutostartSeen = seenNow()
) {
  const { keepRunning, offered } = seen

  // A peer window may have settled the choice since the click; its answer stands.
  if (applying || !offered || !shouldOfferGatewayAutostart($gatewayAutostartOffer.get().status)) {
    return
  }

  applying = true

  try {
    writeStatus(await bridge.set(keepRunning))
    // The choice is settled; the next onboarding run starts from a fresh, pre-checked offer.
    setGatewayAutostartKeepRunning(true)
  } catch (error) {
    notifyError(error, failedCopy)
  } finally {
    applying = false
  }
}
