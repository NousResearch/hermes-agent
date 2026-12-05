import { describe, expect, it } from 'vitest'

import { activatedBusy, resolveResumedBusy, turnSettledWhileInFlight } from './resume-verdicts'

describe('resolveResumedBusy', () => {
  it('keeps a live busy turn when the resume snapshot stalely reports idle (#70449)', () => {
    expect(resolveResumedBusy(false, true)).toBe(true)
    expect(resolveResumedBusy(undefined, true)).toBe(true)
    expect(resolveResumedBusy(null, true)).toBe(true)
  })

  it('clears busy when both the snapshot and the live cache agree the turn ended', () => {
    expect(resolveResumedBusy(false, false)).toBe(false)
    expect(resolveResumedBusy(undefined, false)).toBe(false)
  })

  it('adopts a running turn reported by the snapshot even without live state', () => {
    expect(resolveResumedBusy(true, false)).toBe(true)
    expect(resolveResumedBusy(true, true)).toBe(true)
  })

  it('drops a running snapshot whose turn settled while the request was in flight (#158118)', () => {
    expect(resolveResumedBusy(true, false, true)).toBe(false)
    // a newer turn started meanwhile: live busy still wins
    expect(resolveResumedBusy(true, true, true)).toBe(true)
  })
})

describe('turnSettledWhileInFlight', () => {
  it('is true only when a busy baseline ended before the response landed', () => {
    expect(turnSettledWhileInFlight({ busy: true }, { busy: false })).toBe(true)
    expect(turnSettledWhileInFlight({ busy: true }, { busy: true })).toBe(false)
    expect(turnSettledWhileInFlight({ busy: false }, { busy: false })).toBe(false)
    expect(turnSettledWhileInFlight(undefined, undefined)).toBe(false)
  })
})

describe('activatedBusy', () => {
  const live = { busy: true, turnLive: true, turnStartedAt: 1000 }
  const settled = { busy: false, turnLive: false, turnStartedAt: null }
  const base = { clarifyCleared: false, fallbackBusy: false }

  it('does not re-arm a turn that completed while session.activate was in flight (#158118)', () => {
    expect(activatedBusy({ ...base, baseline: live, latest: settled, snapshotRunning: true })).toBe(false)
  })

  it('adopts a running turn when nothing settled in flight', () => {
    expect(activatedBusy({ ...base, baseline: settled, latest: settled, snapshotRunning: true })).toBe(true)
  })

  it('ends the turn on a cleared clarify unless a newer turn went live meanwhile (#70449)', () => {
    const cleared = { ...base, clarifyCleared: true, snapshotRunning: false }
    expect(activatedBusy({ ...cleared, baseline: live, latest: live })).toBe(false)
    expect(activatedBusy({ ...cleared, baseline: live, latest: { ...live, turnStartedAt: 2000 } })).toBe(true)
  })
})
