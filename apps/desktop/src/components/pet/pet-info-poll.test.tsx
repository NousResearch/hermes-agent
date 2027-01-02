// @vitest-environment jsdom
import { act, cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $changeEventsAvailable, $petChange } from '@/store/live-sync'
import { setPetInfo } from '@/store/pet'
import { $petOverlayActive } from '@/store/pet-overlay'
import { $onBattery, BATTERY_POLL_MULTIPLIER } from '@/store/power'
import { $gatewayState } from '@/store/session'

import { FloatingPet } from './floating-pet'
import {
  PET_ACTIVE_REFRESH_MS,
  PET_BACKSTOP_MS,
  PET_FOCUS_MIN_GAP_MS,
  PET_POLL_MS,
  petInfoPollIntervalMs
} from './pet-info-poll'

const requestGateway = vi.fn(
  async (_method: string, _params?: Record<string, unknown>) => ({ enabled: false }) as never
)

vi.mock('@/app/gateway/hooks/use-gateway-request', () => ({
  useGatewayRequest: () => ({ requestGateway })
}))
vi.mock('@/themes/context', () => ({ useTheme: () => ({ resolvedMode: 'dark' }) }))
vi.mock('@/components/pet/pet-sprite', () => ({
  PetSprite: () => <canvas aria-label="Boba pet" />,
  roamWalkRow: () => ({ mirror: false, row: undefined })
}))

const petCalls = () => requestGateway.mock.calls.filter(([method]) => method === 'pet.info').length

describe('petInfoPollIntervalMs and FloatingPet polling', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.setSystemTime(100_000)
    vi.spyOn(window.document, 'visibilityState', 'get').mockReturnValue('visible')
    vi.spyOn(window.document, 'hasFocus').mockReturnValue(true)
    requestGateway.mockReset().mockResolvedValue({ enabled: false } as never)
    $petOverlayActive.set(false)
    setPetInfo({ enabled: false })
    $changeEventsAvailable.set(true)
    $onBattery.set(false)
    $petChange.set({ tick: 0 })
    $gatewayState.set('open')
  })

  afterEach(() => {
    cleanup()
    $gatewayState.set('idle')
    $changeEventsAvailable.set(false)
    $onBattery.set(false)
    setPetInfo({ enabled: false })
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  it('uses PET_BACKSTOP_MS (stretched on battery) with change_events and keeps legacy cadences without it', () => {
    expect(petInfoPollIntervalMs(true, false, false)).toBe(PET_BACKSTOP_MS)
    expect(petInfoPollIntervalMs(true, true, false)).toBe(PET_BACKSTOP_MS)
    expect(petInfoPollIntervalMs(true, false, true)).toBe(PET_BACKSTOP_MS * BATTERY_POLL_MULTIPLIER)
    expect(petInfoPollIntervalMs(false, false, true)).toBe(PET_POLL_MS)
    expect(petInfoPollIntervalMs(false, true, true)).toBe(PET_ACTIVE_REFRESH_MS)
  })

  it('polls once per 5 min backstop when pet.changed is active (not 20), reacts immediately to pet.changed, pauses when blurred, and throttles focus bursts', async () => {
    render(
      <MemoryRouter>
        <FloatingPet />
      </MemoryRouter>
    )
    // Drain initial pull + 1s/3s/8s cold-start retries.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(10_000)
    })
    requestGateway.mockClear()

    // 5 steady idle minutes -> 1 backstop call (was 20 at 15s).
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5 * 60_000)
    })
    expect(petCalls()).toBe(1)

    // Blur pauses timer completely.
    requestGateway.mockClear()
    vi.spyOn(window.document, 'hasFocus').mockReturnValue(false)
    act(() => {
      window.dispatchEvent(new Event('blur'))
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(10 * 60_000)
    })
    expect(petCalls()).toBe(0)

    // Focus pulls once, and a second focus inside PET_FOCUS_MIN_GAP_MS is coalesced.
    vi.spyOn(window.document, 'hasFocus').mockReturnValue(true)
    act(() => {
      window.dispatchEvent(new Event('focus'))
    })
    act(() => {
      window.document.dispatchEvent(new Event('visibilitychange'))
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(PET_FOCUS_MIN_GAP_MS / 2)
    })
    expect(petCalls()).toBe(1)

    // pet.changed still triggers an immediate pull.
    requestGateway.mockClear()
    act(() => $petChange.set({ tick: $petChange.get().tick + 1 }))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(petCalls()).toBe(1)
  })

  it('refreshes pet.info immediately on power resume even inside the 5 s focus cooldown', async () => {
    let wake: (() => void) | undefined
    const prevDesktop = window.hermesDesktop
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { onPowerResume: (cb: () => void) => ((wake = cb), () => (wake = undefined)) }
    })
    try {
      render(
        <MemoryRouter>
          <FloatingPet />
        </MemoryRouter>
      )
      await act(async () => {
        await vi.advanceTimersByTimeAsync(10_000)
      })
      requestGateway.mockClear()

      await act(async () => {
        await vi.advanceTimersByTimeAsync(500)
      })
      act(() => wake?.())
      await act(async () => {
        await vi.advanceTimersByTimeAsync(0)
      })
      expect(petCalls()).toBe(1)
    } finally {
      Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: prevDesktop })
    }
  })
})
