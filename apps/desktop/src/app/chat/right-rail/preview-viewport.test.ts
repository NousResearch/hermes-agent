import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $sessionStates, checkLiveTurn, reconcileBusyStatesOnReconnect } from '@/store/session-states'

import { $previewViewports, actOnPreviewViewport, setPreviewViewport } from './preview-viewport'
import { viewportFit } from './preview-viewport-frame'

// The page the tool measures: whatever `pageSize` says, as the guest would.
let pageSize = { dpr: 1, height: 900, width: 1440 }

// No backend: an idle turn reads as not running unless a test says otherwise.
vi.mock('@/store/session-states', async importActual => ({
  ...(await importActual<Record<string, unknown>>()),
  checkLiveTurn: vi.fn(async () => 'unknown')
}))
vi.mock('./preview-active-tab', () => ({ activePreviewTabFor: () => ({ id: 'tab-1' }) }))
vi.mock('./preview-script-runner', () => ({
  activePreviewScriptRunner: () => async () => JSON.stringify({ ...pageSize, offenders: [], overflowX: 0 })
}))

afterEach(() => {
  $previewViewports.set({})
  $sessionStates.set({})
  vi.mocked(checkLiveTurn).mockReset()
  vi.mocked(checkLiveTurn).mockResolvedValue('unknown')
})

describe('drive_preview viewport answers only with what the page measured', () => {
  it('fails, and gives the pane back, when the page is not at the size asked for', async () => {
    pageSize = { dpr: 1, height: 900, width: 1440 }

    const result = await actOnPreviewViewport({ height: 844, kind: 'viewport', label: 'mobile', width: 390 })

    expect(result.success).toBe(false)
    expect(result.error).toContain('1440x900')
    expect($previewViewports.get()['tab-1']).toBeUndefined()
  }, 10_000)

  it('succeeds at the measured size and pixel ratio, and the pane shows that measurement', async () => {
    pageSize = { dpr: 3, height: 844, width: 390 }

    const result = await actOnPreviewViewport({ height: 844, kind: 'viewport', label: 'mobile', scale: 3, width: 390 })

    expect(result).toMatchObject({ success: true, viewport: { dpr: 3, height: 844, width: 390 } })
    expect($previewViewports.get()['tab-1']?.measured).toEqual({ dpr: 3, height: 844, width: 390 })
  })
})

describe('a viewport lease belongs to the check (and chat) that set it', () => {
  const chatA = { profile: 'default', runtimeId: 'rt-a', sessionId: 's-a' }
  const chatB = { profile: 'default', runtimeId: 'rt-b', sessionId: 's-b' }

  it('an older check failing on a shared tab leaves the newer check its size', async () => {
    $sessionStates.set({ 'rt-a': { busy: true }, 'rt-b': { busy: true } } as never)
    pageSize = { dpr: 1, height: 768, width: 1024 }

    const older = actOnPreviewViewport({ height: 844, kind: 'viewport', width: 390 }, chatA)
    const newer = await actOnPreviewViewport({ height: 768, kind: 'viewport', width: 1024 }, chatB)

    expect(newer.success).toBe(true)
    expect((await older).success).toBe(false)
    expect($previewViewports.get()['tab-1']).toMatchObject({ runtimeId: 'rt-b', width: 1024 })

    // Chat A's reset (or its turn-end cleanup) is not chat B's to undo either.
    await actOnPreviewViewport({ kind: 'viewport', reset: true }, chatA)
    expect($previewViewports.get()['tab-1']).toMatchObject({ runtimeId: 'rt-b' })
  }, 10_000)

  it('a check whose turn already ended (Stop first) never holds the pane', async () => {
    $sessionStates.set({ 'rt-a': { busy: false, interrupted: true } } as never)
    pageSize = { dpr: 1, height: 844, width: 390 }

    const result = await actOnPreviewViewport({ height: 844, kind: 'viewport', width: 390 }, chatA)

    expect(result.success).toBe(false)
    expect($previewViewports.get()['tab-1']).toBeUndefined()
  })
})

describe('temporary preview viewport', () => {
  // A fresh object per test: a lease is identified by reference.
  let lease = { height: 844, label: 'mobile', runtimeId: 'rt-1', turnId: 't-1', width: 390 }
  beforeEach(() => {
    lease = { ...lease }
  })

  it('ends when the turn that set it ends (Stop, a finished reply, or a newer turn), and only then', async () => {
    const other = { height: 768, label: '1024x768', runtimeId: 'rt-other-window', turnId: 't-9', width: 1024 }
    setPreviewViewport('tab-2', other)

    setPreviewViewport('tab-1', lease)
    $sessionStates.set({ 'rt-1': { busy: true, streamTurnId: 't-1' } } as never)
    expect($previewViewports.get()['tab-1']).toEqual(lease)
    $sessionStates.set({ 'rt-1': { busy: false, interrupted: true, streamTurnId: 't-1' } } as never)
    expect($previewViewports.get()['tab-1']).toBeUndefined()

    setPreviewViewport('tab-1', lease)
    $sessionStates.set({ 'rt-1': { busy: true, streamTurnId: 't-2' } } as never)
    expect($previewViewports.get()['tab-1']).toBeUndefined()

    // A finished reply: idle on the same turn, and the backend says it ended.
    vi.mocked(checkLiveTurn).mockResolvedValueOnce('ended')
    setPreviewViewport('tab-1', lease)
    $sessionStates.set({ 'rt-1': { busy: false, streamTurnId: 't-1' } } as never)
    await vi.waitFor(() => expect($previewViewports.get()['tab-1']).toBeUndefined())
    expect($previewViewports.get()['tab-2']).toEqual(other)
  })

  it('survives a reconnect that clears busy while its turn is still running', async () => {
    vi.mocked(checkLiveTurn).mockResolvedValueOnce('running')
    $sessionStates.set({ 'rt-1': { busy: true, streamTurnId: 't-1' } } as never)
    setPreviewViewport('tab-1', lease)
    reconcileBusyStatesOnReconnect()
    expect($sessionStates.get()['rt-1']).toMatchObject({ busy: false, streamTurnId: 't-1' })
    await vi.waitFor(() => expect(checkLiveTurn).toHaveBeenCalledWith('rt-1'))
    await new Promise(resolve => setTimeout(resolve, 0))
    expect($previewViewports.get()['tab-1']).toEqual(lease)

    // The turn re-asserts busy, then really ends: the backend no longer runs it.
    vi.mocked(checkLiveTurn).mockResolvedValue('ended')
    $sessionStates.set({ 'rt-1': { busy: true, streamTurnId: 't-1' } } as never)
    $sessionStates.set({ 'rt-1': { busy: false, streamTurnId: 't-1' } } as never)
    await vi.waitFor(() => expect($previewViewports.get()['tab-1']).toBeUndefined())
  })

  it('keeps a live check through a reconnect whose backend cannot answer yet', async () => {
    vi.useFakeTimers()

    try {
      vi.mocked(checkLiveTurn).mockResolvedValueOnce('unknown').mockResolvedValueOnce('running')
      $sessionStates.set({ 'rt-1': { busy: true, streamTurnId: 't-1' } } as never)
      setPreviewViewport('tab-1', lease)
      reconcileBusyStatesOnReconnect()
      await vi.advanceTimersByTimeAsync(0)
      expect($previewViewports.get()['tab-1']).toEqual(lease)

      // Asked again once the backend is back: still running, so the size stays.
      await vi.advanceTimersByTimeAsync(1_000)
      expect(checkLiveTurn).toHaveBeenCalledTimes(2)
      expect($previewViewports.get()['tab-1']).toEqual(lease)
    } finally {
      vi.useRealTimers()
    }
  })

  it('ignores a backend answer asked before a later reconnect', async () => {
    let answerFirst: (verdict: 'ended') => void = () => {}
    vi.mocked(checkLiveTurn)
      .mockReturnValueOnce(new Promise(resolve => (answerFirst = resolve)))
      .mockResolvedValueOnce('running')
    $sessionStates.set({ 'rt-1': { busy: true, streamTurnId: 't-1' } } as never)
    setPreviewViewport('tab-1', lease)
    reconcileBusyStatesOnReconnect()
    await vi.waitFor(() => expect(checkLiveTurn).toHaveBeenCalledTimes(1))

    // The turn resumes, then a second reconnect clears busy again; only now
    // does the first (pre-resume) answer land.
    $sessionStates.set({ 'rt-1': { busy: true, streamTurnId: 't-1' } } as never)
    reconcileBusyStatesOnReconnect()
    answerFirst('ended')
    await vi.waitFor(() => expect(checkLiveTurn).toHaveBeenCalledTimes(2))
    await new Promise(resolve => setTimeout(resolve, 0))
    expect($previewViewports.get()['tab-1']).toEqual(lease)
  })

  it('fits the page into the pane without enlarging it', () => {
    expect(viewportFit({ height: 900, width: 600 }, 390, 844)).toEqual({
      left: 105,
      scale: 1
    })

    const wide = viewportFit({ height: 700, width: 480 }, 1440, 900)
    expect(wide.scale).toBeCloseTo(1 / 3)
    expect(wide.left).toBe(0)
  })
})
