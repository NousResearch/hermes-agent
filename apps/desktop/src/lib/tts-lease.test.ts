import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

type Owner = { connectionId: null | string; profile: null | string }

const setTtsLease = vi.fn(async (_lease: string, _active: boolean, _owner?: Owner) => ({ ok: true }))

// An ambient (ownerless) lease call is recorded as [lease, active]; an owned one adds its agent's profile.
vi.mock('@/hermes', () => ({
  setTtsLease: (lease: string, active: boolean, owner?: Owner) =>
    owner ? setTtsLease(lease, active, owner) : setTtsLease(lease, active)
}))

const BOT: Owner = { connectionId: 'c-b', profile: 'bot' }
const ALPHA: Owner = { connectionId: 'c-a', profile: 'alpha' }

import {
  anyTtsLeaseActive,
  CONVERSATION_LEASE,
  READ_ALOUD_LEASE,
  resetTtsLeasesForTests,
  syncTtsLease
} from './tts-lease'

describe('syncTtsLease', () => {
  beforeEach(() => {
    resetTtsLeasesForTests()
    setTtsLease.mockReset()
    setTtsLease.mockImplementation(async () => ({ ok: true }))
  })

  afterEach(() => {
    resetTtsLeasesForTests()
  })

  it('acquires on the first on and releases on off', async () => {
    await syncTtsLease(READ_ALOUD_LEASE, true)
    await syncTtsLease(READ_ALOUD_LEASE, false)

    expect(setTtsLease.mock.calls).toEqual([
      [READ_ALOUD_LEASE, true],
      [READ_ALOUD_LEASE, false]
    ])
  })

  it('skips an initial off — never releases a lease it did not hold', async () => {
    await syncTtsLease(CONVERSATION_LEASE, false)

    expect(setTtsLease).not.toHaveBeenCalled()
  })

  it('dedupes a repeat of the last state and owner, and moves a held lease to a new owner', async () => {
    await syncTtsLease(READ_ALOUD_LEASE, true)
    await syncTtsLease(READ_ALOUD_LEASE, true)
    await syncTtsLease(READ_ALOUD_LEASE, true)

    expect(setTtsLease).toHaveBeenCalledTimes(1)

    // A call handed from one agent's composer to another's in the same window: the new agent is
    // warmed (the old one released first), and the final release goes to the new holder.
    setTtsLease.mockClear()
    await syncTtsLease(CONVERSATION_LEASE, true, BOT)
    await syncTtsLease(CONVERSATION_LEASE, true, { ...BOT })
    await syncTtsLease(CONVERSATION_LEASE, true, ALPHA)
    await syncTtsLease(CONVERSATION_LEASE, false)

    expect(setTtsLease.mock.calls).toEqual([
      [CONVERSATION_LEASE, true, BOT],
      [CONVERSATION_LEASE, false, BOT],
      [CONVERSATION_LEASE, true, ALPHA],
      [CONVERSATION_LEASE, false, ALPHA]
    ])

    // The new owner's call ends while the old one's release is still out: nothing is acquired for
    // it (and so nothing released either).
    setTtsLease.mockClear()
    await syncTtsLease(CONVERSATION_LEASE, true, BOT)
    let finishRelease: () => void = () => undefined
    setTtsLease.mockImplementationOnce(
      () =>
        new Promise(resolve => {
          finishRelease = () => resolve({ ok: true })
        })
    )
    const toAlpha = syncTtsLease(CONVERSATION_LEASE, true, ALPHA)
    await Promise.resolve()
    const ended = syncTtsLease(CONVERSATION_LEASE, false)
    finishRelease()
    await Promise.all([toAlpha, ended])

    expect(setTtsLease.mock.calls).toEqual([
      [CONVERSATION_LEASE, true, BOT],
      [CONVERSATION_LEASE, false, BOT]
    ])
  })

  it('queues an off behind an in-flight on so the wire never sees them reordered', async () => {
    let finishAcquire: () => void = () => undefined
    setTtsLease.mockImplementationOnce(
      () =>
        new Promise(resolve => {
          finishAcquire = () => resolve({ ok: true })
        })
    )

    const on = syncTtsLease(CONVERSATION_LEASE, true)
    // Let the acquire actually go out (it runs on a microtask).
    await Promise.resolve()
    expect(setTtsLease.mock.calls).toEqual([[CONVERSATION_LEASE, true]])

    const off = syncTtsLease(CONVERSATION_LEASE, false)
    await Promise.resolve()
    // Still only the acquire — the release waits for it to finish.
    expect(setTtsLease).toHaveBeenCalledTimes(1)

    finishAcquire()
    await Promise.all([on, off])

    expect(setTtsLease.mock.calls).toEqual([
      [CONVERSATION_LEASE, true],
      [CONVERSATION_LEASE, false]
    ])

    // Agent A's acquire is still out when its call ends and B's starts: A is released (never left
    // loaded), B acquired, and B's end releases B.
    setTtsLease.mockClear()
    resetTtsLeasesForTests()
    let finishA: () => void = () => undefined
    setTtsLease.mockImplementationOnce(
      () =>
        new Promise(resolve => {
          finishA = () => resolve({ ok: true })
        })
    )
    const onA = syncTtsLease(CONVERSATION_LEASE, true, ALPHA)
    await Promise.resolve()
    const offA = syncTtsLease(CONVERSATION_LEASE, false)
    const onB = syncTtsLease(CONVERSATION_LEASE, true, BOT)
    finishA()
    await Promise.all([onA, offA, onB])
    await syncTtsLease(CONVERSATION_LEASE, false)

    expect(setTtsLease.mock.calls).toEqual([
      [CONVERSATION_LEASE, true, ALPHA],
      [CONVERSATION_LEASE, false, ALPHA],
      [CONVERSATION_LEASE, true, BOT],
      [CONVERSATION_LEASE, false, BOT]
    ])
  })

  it('coalesces a flip that reverses before its call went out — latest intent wins', async () => {
    const on = syncTtsLease(CONVERSATION_LEASE, true, BOT)
    const off = syncTtsLease(CONVERSATION_LEASE, false)
    await Promise.all([on, off])

    // The acquire never went out, so nothing is held and nothing is released.
    expect(setTtsLease.mock.calls).toEqual([])

    // The same behind A's in-flight release: B's skipped acquire is never released.
    await syncTtsLease(CONVERSATION_LEASE, true, ALPHA)
    let finishRelease: () => void = () => undefined
    setTtsLease.mockImplementationOnce(
      () =>
        new Promise(resolve => {
          finishRelease = () => resolve({ ok: true })
        })
    )
    const offA = syncTtsLease(CONVERSATION_LEASE, false)
    await Promise.resolve()
    const onB = syncTtsLease(CONVERSATION_LEASE, true, BOT)
    const offB = syncTtsLease(CONVERSATION_LEASE, false)
    finishRelease()
    await Promise.all([offA, onB, offB])

    expect(setTtsLease.mock.calls).toEqual([
      [CONVERSATION_LEASE, true, ALPHA],
      [CONVERSATION_LEASE, false, ALPHA]
    ])
  })

  it('forgets the sent state on failure so the next flip retries', async () => {
    setTtsLease.mockImplementationOnce(async () => {
      throw new Error('backend not ready')
    })

    await expect(syncTtsLease(READ_ALOUD_LEASE, true)).resolves.toBeUndefined()
    await syncTtsLease(READ_ALOUD_LEASE, true)

    expect(setTtsLease).toHaveBeenCalledTimes(2)

    // A release that fails while a newer start and end are queued behind it: the failure never
    // erases the newer (identical) intent, so the holder is still released.
    setTtsLease.mockClear()
    await syncTtsLease(CONVERSATION_LEASE, true, ALPHA)
    let failRelease: () => void = () => undefined
    setTtsLease.mockImplementationOnce(
      () =>
        new Promise((_resolve, reject) => {
          failRelease = () => reject(new Error('transient'))
        })
    )
    const off = syncTtsLease(CONVERSATION_LEASE, false)
    await Promise.resolve()
    const onB = syncTtsLease(CONVERSATION_LEASE, true, BOT)
    const offB = syncTtsLease(CONVERSATION_LEASE, false)
    failRelease()
    await Promise.all([off, onB, offB])

    expect(setTtsLease.mock.calls).toEqual([
      [CONVERSATION_LEASE, true, ALPHA],
      [CONVERSATION_LEASE, false, ALPHA],
      [CONVERSATION_LEASE, false, ALPHA]
    ])
  })

  it('conversation lease is per renderer, read-aloud lease is shared', () => {
    expect(CONVERSATION_LEASE).toMatch(/^desktop:conversation:[a-z0-9]+$/)
    expect(READ_ALOUD_LEASE).toBe('desktop:read-aloud')
  })
})

describe('anyTtsLeaseActive', () => {
  beforeEach(() => resetTtsLeasesForTests())
  afterEach(() => resetTtsLeasesForTests())

  it('tracks held speech-output leases', async () => {
    expect(anyTtsLeaseActive()).toBe(false)
    await syncTtsLease(READ_ALOUD_LEASE, true)
    expect(anyTtsLeaseActive()).toBe(true)
    await syncTtsLease(READ_ALOUD_LEASE, false)
    expect(anyTtsLeaseActive()).toBe(false)
  })
})

describe('anyTtsLeaseActive after a failed acquire', () => {
  beforeEach(() => resetTtsLeasesForTests())
  afterEach(() => resetTtsLeasesForTests())

  it('reports no active lease once the rejected send settles', async () => {
    setTtsLease.mockRejectedValueOnce(new Error('gateway down'))

    await syncTtsLease(READ_ALOUD_LEASE, true)

    expect(anyTtsLeaseActive()).toBe(false)

    // Nor once a final release failed: the holder is kept for a retry, but voice is off.
    await syncTtsLease(READ_ALOUD_LEASE, true)
    setTtsLease.mockRejectedValueOnce(new Error('gateway down'))
    await syncTtsLease(READ_ALOUD_LEASE, false)
    expect(anyTtsLeaseActive()).toBe(false)
  })
})
