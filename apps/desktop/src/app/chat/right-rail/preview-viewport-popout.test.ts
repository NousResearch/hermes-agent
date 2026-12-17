import { afterEach, describe, expect, it, vi } from 'vitest'

import { $sessionStates, checkLiveTurn, reconcileBusyStatesOnReconnect } from '@/store/session-states'

import { requestPopoutPreviewAct } from './preview-popout-bridge'
import { actInPopout, forgetPopoutViewport, notePopoutViewport, popoutLease } from './preview-viewport-popout'

vi.mock('./preview-popout-bridge', () => ({ requestPopoutPreviewAct: vi.fn(async () => ({ success: true })) }))
// No backend: an idle turn reads as not running unless a test says otherwise.
vi.mock('@/store/session-states', async importActual => ({
  ...(await importActual<Record<string, unknown>>()),
  checkLiveTurn: vi.fn(async () => 'unknown')
}))

const owner = { profile: 'default', runtimeId: 'rt-1', sessionId: 's-1' }
const RESET = { kind: 'viewport', reset: true } as const
const size = (width: number) => ({ height: 844, kind: 'viewport', width }) as const
const turn = (streamTurnId: string, busy: boolean, interrupted = false) =>
  $sessionStates.set({ 'rt-1': { busy, interrupted, streamTurnId } } as never)
const resets = () => vi.mocked(requestPopoutPreviewAct).mock.calls.filter(([action]) => action.reset).length

afterEach(() => {
  // End whatever a test left registered, then start clean.
  turn('t-end', false, true)
  $sessionStates.set({})
  vi.mocked(requestPopoutPreviewAct).mockClear()
  vi.mocked(checkLiveTurn).mockReset()
  vi.mocked(checkLiveTurn).mockResolvedValue('unknown')
})

describe('a popped-out Browser sized by a turn', () => {
  it('is reset once that turn ends (Stop), and only once', async () => {
    turn('t-1', true)
    await actInPopout(size(390), owner)
    expect(resets()).toBe(0)

    turn('t-1', false, true)
    turn('t-1', false, true)
    expect(resets()).toBe(1)
    expect(requestPopoutPreviewAct).toHaveBeenLastCalledWith(RESET, owner)
  })

  it('is reset at once when Stop landed before the pop-out answered', () => {
    turn('t-1', true)
    const lease = popoutLease(owner)
    turn('t-1', false, true)

    notePopoutViewport(lease)
    expect(resets()).toBe(1)
  })

  it('is reset at once when its turn was stopped and the same chat already started the next one', () => {
    turn('t-1', true)
    const lease = popoutLease(owner)
    turn('t-1', false, true)
    turn('t-2', true)

    notePopoutViewport(lease)
    expect(resets()).toBe(1)
    turn('t-2', false, true)
    expect(resets()).toBe(1)
  })

  it('keeps its size through reconnects while its turn still runs, a late reply included', async () => {
    vi.mocked(checkLiveTurn).mockResolvedValue('running')
    turn('t-1', true)
    const lease = popoutLease(owner)
    reconcileBusyStatesOnReconnect()
    turn('t-1', true)

    notePopoutViewport(lease)
    expect(resets()).toBe(0)

    reconcileBusyStatesOnReconnect()
    await vi.waitFor(() => expect(checkLiveTurn).toHaveBeenCalledWith('rt-1'))
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(resets()).toBe(0)

    // The turn really ends: the backend no longer runs it.
    vi.mocked(checkLiveTurn).mockResolvedValue('ended')
    turn('t-1', true)
    turn('t-1', false)
    await vi.waitFor(() => expect(resets()).toBe(1))
  })

  it("an older request's late answer never drops a newer size", () => {
    turn('t-1', true)
    const olderReset = popoutLease(owner)
    const newerSize = popoutLease(owner)

    notePopoutViewport(newerSize)
    forgetPopoutViewport(olderReset)

    turn('t-1', false, true)
    expect(resets()).toBe(1)
  })

  it('is left alone after the agent reset it itself', async () => {
    turn('t-1', true)
    await actInPopout(size(390), owner)
    await actInPopout(RESET, owner)
    vi.mocked(requestPopoutPreviewAct).mockClear()

    turn('t-1', false, true)
    expect(resets()).toBe(0)
  })
})
