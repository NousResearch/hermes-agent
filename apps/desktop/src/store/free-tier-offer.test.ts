// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $freeTierStatus, type FreeTierRequester } from '@/store/free-tier'
import {
  $freeTierSignIn,
  $openAppWindows,
  closeFreeTierSignIn,
  stopFreeTierOffer,
  syncFreeTierOffer
} from '@/store/free-tier-sign-in'
import { activeGatewayProfileKey, ensureGatewayForProfile } from '@/store/gateway'
import { $localModelOfferPending } from '@/store/local-model-offer'
import { $onboardingDecided, markOnboardingDecided, setOnboardingSurfaceActive } from '@/store/onboarding-presence'
import type { FreeTierStatus } from '@/types/hermes'

const status = (nudge_due_in: null | number, available = true): FreeTierStatus => ({
  available,
  enabled: true,
  has_guest: available,
  label: 'Nous · free tier',
  model: 'nous/welcome',
  notice_pending: false,
  nudge_due_in
})

// The backend's two answers: what `free_tier.status` reads now, and whether this caller won the claim.
function gateway({
  claim,
  claimed = true,
  statuses
}: {
  claim?: Promise<{ claimed: boolean }>
  claimed?: boolean
  statuses: FreeTierStatus[]
}) {
  const queue = [...statuses]

  const requestGateway = vi.fn(async (method: string) => {
    if (method === 'free_tier.claim_nudge') {
      return claim ?? { claimed }
    }

    return queue.length > 1 ? queue.shift() : queue[0]
  })

  // SAFETY: the code under test asks only these two methods and reads exactly these shapes back.
  return requestGateway as typeof requestGateway & FreeTierRequester
}

const claims = (requestGateway: ReturnType<typeof gateway>) =>
  requestGateway.mock.calls.filter(([method]) => method === 'free_tier.claim_nudge').length

let stop: () => void = () => undefined

// What the dialog owner does: every status read goes through the offer sync.
function own(requestGateway: FreeTierRequester) {
  stop = $freeTierStatus.listen(next => syncFreeTierOffer(next, requestGateway))
}

beforeEach(() => {
  vi.useFakeTimers()
  // Onboarding's due check answered "not due": nothing first-run owns the screen.
  markOnboardingDecided()
})

afterEach(() => {
  stop()
  stop = () => undefined
  stopFreeTierOffer()
  $openAppWindows.set(0)
  closeFreeTierSignIn()
  $freeTierStatus.set(null)
  setOnboardingSurfaceActive('onboarding', false)
  vi.useRealTimers()
})

describe('sign-in offer after a finished task', () => {
  it('waits for the local-model offer to be answered, then claims', async () => {
    const requestGateway = gateway({ statuses: [status(null)] })
    $localModelOfferPending.set(true)

    syncFreeTierOffer(status(0), requestGateway)
    await vi.advanceTimersByTimeAsync(0)
    expect(claims(requestGateway)).toBe(0)

    $localModelOfferPending.set(false)
    syncFreeTierOffer(status(0), requestGateway)
    await vi.advanceTimersByTimeAsync(0)
    expect(claims(requestGateway)).toBe(1)
    expect($freeTierSignIn.get().status).toBe('offer')
  })

  it('waits while an app window is open, so it never covers it', async () => {
    const requestGateway = gateway({ statuses: [status(null)] })
    $openAppWindows.set(1)

    syncFreeTierOffer(status(0), requestGateway)
    await vi.advanceTimersByTimeAsync(0)
    expect(claims(requestGateway)).toBe(0)

    $openAppWindows.set(0)
    syncFreeTierOffer(status(0), requestGateway)
    await vi.advanceTimersByTimeAsync(0)
    expect($freeTierSignIn.get().status).toBe('offer')
  })

  it('holds a late claim until the last app window closes without claiming twice', async () => {
    const requestGateway = gateway({ statuses: [status(null)] })
    own(requestGateway)
    syncFreeTierOffer(status(0), requestGateway)
    $openAppWindows.set(1)
    await vi.advanceTimersByTimeAsync(0)
    expect($freeTierSignIn.get().status).toBe('closed')

    $openAppWindows.set(0)
    syncFreeTierOffer($freeTierStatus.get(), requestGateway)
    expect($freeTierSignIn.get()).toEqual({ kind: 'trial', status: 'offer' })
    expect(claims(requestGateway)).toBe(1)
  })

  it('drops a held offer when a fresh status says the identity is gone', async () => {
    const requestGateway = gateway({ statuses: [status(null)] })
    own(requestGateway)
    syncFreeTierOffer(status(0), requestGateway)
    $openAppWindows.set(1)
    await vi.advanceTimersByTimeAsync(0)
    $freeTierStatus.set(status(null, false))

    $openAppWindows.set(0)
    syncFreeTierOffer($freeTierStatus.get(), requestGateway)
    expect($freeTierSignIn.get().status).toBe('closed')
    expect(claims(requestGateway)).toBe(1)
  })

  it('due now: claims once and opens the offer', async () => {
    const requestGateway = gateway({ statuses: [status(null)] })

    syncFreeTierOffer(status(0), requestGateway)
    await vi.advanceTimersByTimeAsync(0)

    expect(claims(requestGateway)).toBe(1)
    expect($freeTierSignIn.get()).toEqual({ kind: 'trial', status: 'offer' })
  })

  it('due later: waits out nudge_due_in, re-reads the status, then claims', async () => {
    const requestGateway = gateway({ statuses: [status(0), status(null)] })
    own(requestGateway)

    syncFreeTierOffer(status(180), requestGateway)
    await vi.advanceTimersByTimeAsync(179_000)

    expect(requestGateway).not.toHaveBeenCalled()
    expect($freeTierSignIn.get()).toEqual({ status: 'closed' })

    await vi.advanceTimersByTimeAsync(1_000)

    expect(requestGateway).toHaveBeenCalledWith('free_tier.status')
    expect(claims(requestGateway)).toBe(1)
    expect($freeTierSignIn.get()).toEqual({ kind: 'trial', status: 'offer' })
  })

  it('an older backend that rejects unknown params still serves the trial offer', async () => {
    const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (params !== undefined) {
        throw new Error('unknown param')
      }

      return method === 'free_tier.claim_nudge' ? { claimed: true } : status(null)
      // SAFETY: the code under test asks only these two methods and reads exactly these shapes back.
    }) as ReturnType<typeof vi.fn> & FreeTierRequester

    syncFreeTierOffer(status(0), requestGateway)
    await vi.advanceTimersByTimeAsync(0)

    expect($freeTierSignIn.get()).toEqual({ kind: 'trial', status: 'offer' })
  })

  it('a claim another window won leaves the dialog closed', async () => {
    const requestGateway = gateway({ claimed: false, statuses: [status(null)] })

    syncFreeTierOffer(status(0), requestGateway)
    await vi.advanceTimersByTimeAsync(0)

    expect(claims(requestGateway)).toBe(1)
    expect($freeTierSignIn.get()).toEqual({ status: 'closed' })
  })

  it('does not claim before the due check answers', async () => {
    const requestGateway = gateway({ statuses: [status(0)] })

    $onboardingDecided.set(false)
    syncFreeTierOffer(status(0), requestGateway)
    await vi.advanceTimersByTimeAsync(0)

    expect(claims(requestGateway)).toBe(0)
  })

  it('does not claim while onboarding is on screen, the dialog is open, or off the free tier', async () => {
    const requestGateway = gateway({ statuses: [status(0)] })

    setOnboardingSurfaceActive('onboarding', true)
    syncFreeTierOffer(status(0), requestGateway)
    await vi.advanceTimersByTimeAsync(0)
    setOnboardingSurfaceActive('onboarding', false)

    $freeTierSignIn.set({ status: 'requested' })
    syncFreeTierOffer(status(0), requestGateway)
    await vi.advanceTimersByTimeAsync(0)
    $freeTierSignIn.set({ status: 'closed' })

    syncFreeTierOffer(status(0, false), requestGateway)
    await vi.advanceTimersByTimeAsync(0)

    expect(claims(requestGateway)).toBe(0)
    expect($freeTierSignIn.get()).toEqual({ status: 'closed' })
  })

  it('a claim answered after the gateway route changed does not open the offer', async () => {
    let answer: (value: { claimed: boolean }) => void = () => undefined
    const claim = new Promise<{ claimed: boolean }>(resolve => (answer = resolve))
    const requestGateway = gateway({ claim, statuses: [status(null)] })

    syncFreeTierOffer(status(0), requestGateway)
    await vi.advanceTimersByTimeAsync(0)
    // Re-selecting the active route is a route change: it starts a new activation.
    await ensureGatewayForProfile(activeGatewayProfileKey())
    answer({ claimed: true })
    await vi.advanceTimersByTimeAsync(0)

    expect(claims(requestGateway)).toBe(1)
    expect($freeTierSignIn.get()).toEqual({ status: 'closed' })
  })
})
