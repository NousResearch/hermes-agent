import { afterEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { requestGatewayForAgent } from '@/store/gateway'
import {
  $mailAvailable,
  _resetMailAvailabilityForTests,
  mailNavShown,
  refreshMailAvailability,
  watchMailAvailability
} from '@/store/mail'
import { $gatewayState } from '@/store/session'

vi.mock('@/store/gateway', () => ({
  requestGatewayForAgent: vi.fn()
}))

const mockedRequest = vi.mocked(requestGatewayForAgent)

afterEach(() => {
  mockedRequest.mockReset()
  _resetMailAvailabilityForTests()
  $gatewayState.set('closed')
  $apiRequestScope.set({ connectionId: null, profile: 'default' })
})

describe('desktop mail sidebar availability gate', () => {
  it('defaults to hidden and filters the mail nav item until confirmed enabled', () => {
    expect($mailAvailable.get()).toBe(false)
    expect([{ id: 'chat' }, { id: 'mail' }, { id: 'cron' }].filter(mailNavShown(false))).toEqual([
      { id: 'chat' },
      { id: 'cron' }
    ])
    expect([{ id: 'chat' }, { id: 'mail' }, { id: 'cron' }].filter(mailNavShown(true))).toEqual([
      { id: 'chat' },
      { id: 'mail' },
      { id: 'cron' }
    ])
  })

  it('shows Mail only when hermes_mail.status returns available=true with a confirmed view', async () => {
    mockedRequest.mockResolvedValueOnce({ available: true, view: { inboxes: [] } })
    expect(await refreshMailAvailability()).toBe(true)
    expect($mailAvailable.get()).toBe(true)

    mockedRequest.mockResolvedValueOnce({ available: false, error_code: 'not_enabled' })
    expect(await refreshMailAvailability()).toBe(false)
    expect($mailAvailable.get()).toBe(false)
  })

  it('fails closed on initial timeout/unavailable, and does not flicker once confirmed for the same scope', async () => {
    mockedRequest.mockResolvedValueOnce({ available: true, error_code: 'timeout' })
    expect(await refreshMailAvailability()).toBe(false)
    expect($mailAvailable.get()).toBe(false)

    mockedRequest.mockResolvedValueOnce({ available: true, view: { inboxes: [] } })
    expect(await refreshMailAvailability()).toBe(true)

    mockedRequest.mockResolvedValueOnce({ available: true, error_code: 'unavailable' })
    expect(await refreshMailAvailability()).toBe(true)
    expect($mailAvailable.get()).toBe(true)
  })

  it('resets immediately on profile switch and ignores stale replies from the previous scope', async () => {
    let resolveStaff!: (value: unknown) => void
    const staffPromise = new Promise(resolve => {
      resolveStaff = resolve
    })

    mockedRequest.mockReturnValueOnce(staffPromise as Promise<unknown>)
    const first = refreshMailAvailability()

    // Switch to a non-staff profile before the first probe resolves.
    $apiRequestScope.set({ connectionId: null, profile: 'non-staff' })
    mockedRequest.mockResolvedValueOnce({ available: false, error_code: 'not_enabled' })
    expect(await refreshMailAvailability()).toBe(false)

    // The stale staff reply lands late and must NOT flip the non-staff profile to true.
    resolveStaff({ available: true, view: { inboxes: [] } })
    await first
    expect($mailAvailable.get()).toBe(false)
  })

  it('watches gateway open and profile switches', async () => {
    mockedRequest.mockResolvedValueOnce({ available: true, view: { inboxes: [] } })
    const stop = watchMailAvailability()

    try {
      $gatewayState.set('open')
      await vi.waitFor(() => expect($mailAvailable.get()).toBe(true))

      mockedRequest.mockResolvedValueOnce({ available: false, error_code: 'needs_nous_auth' })
      $apiRequestScope.set({ connectionId: null, profile: 'other' })
      expect($mailAvailable.get()).toBe(false)
      await vi.waitFor(() => expect(mockedRequest).toHaveBeenCalledTimes(2))
      expect($mailAvailable.get()).toBe(false)
    } finally {
      stop()
    }
  })

  it('retries transiently failed initial probes with bounded backoff, but never retries confirmed denials', async () => {
    vi.useFakeTimers()

    try {
      mockedRequest
        .mockResolvedValueOnce({ available: true, error_code: 'timeout' })
        .mockResolvedValueOnce({ available: true, view: { inboxes: [] } })
      $gatewayState.set('open')
      const stop = watchMailAvailability()

      try {
        await vi.advanceTimersByTimeAsync(0)
        expect($mailAvailable.get()).toBe(false)
        expect(mockedRequest).toHaveBeenCalledTimes(1)

        // Bounded backoff retry fires after 15s and recovers once service is back.
        await vi.advanceTimersByTimeAsync(15_000)
        expect(mockedRequest).toHaveBeenCalledTimes(2)
        expect($mailAvailable.get()).toBe(true)

        // Confirmed denial (`not_enabled`) on a new scope stays hidden with zero retries.
        mockedRequest.mockResolvedValueOnce({ available: false, error_code: 'not_enabled' })
        $apiRequestScope.set({ connectionId: null, profile: 'non-staff' })
        await vi.advanceTimersByTimeAsync(0)
        expect($mailAvailable.get()).toBe(false)
        expect(mockedRequest).toHaveBeenCalledTimes(3)

        await vi.advanceTimersByTimeAsync(120_000)
        expect(mockedRequest).toHaveBeenCalledTimes(3)
        expect($mailAvailable.get()).toBe(false)
      } finally {
        stop()
      }
    } finally {
      vi.useRealTimers()
    }
  })
})
