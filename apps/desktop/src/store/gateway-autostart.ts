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

// apply() is never awaited by navigation; this only bounds how long a finished onboarding waits on a read.
const PENDING_READ_LIMIT_MS = 30_000

function writeStatus(status: GatewayServiceStatus | null) {
  revision += 1
  $gatewayAutostartOffer.set({ ...$gatewayAutostartOffer.get(), status })
}

function readStatus(bridge: GatewayServiceBridge): Promise<void> {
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

/** Applies the pending choice once. A completion that beats the first status read waits (bounded) for
 *  it, then applies only if the offer stands. Best-effort: it never throws. */
export async function applyGatewayAutostart(bridge: GatewayServiceBridge, failedCopy: string) {
  if (applying) {
    return
  }

  applying = true

  try {
    if (pendingRead) {
      await Promise.race([pendingRead, new Promise(resolve => setTimeout(resolve, PENDING_READ_LIMIT_MS))])
    }

    const { keepRunning, status } = $gatewayAutostartOffer.get()

    if (!shouldOfferGatewayAutostart(status)) {
      return
    }

    writeStatus(await bridge.set(keepRunning))
    // The choice is settled; the next onboarding run starts from a fresh, pre-checked offer.
    setGatewayAutostartKeepRunning(true)
  } catch (error) {
    notifyError(error, failedCopy)
  } finally {
    applying = false
  }
}
