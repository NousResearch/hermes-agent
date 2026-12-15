// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { useNewerPagePin, useTranscriptEdgePaging } from './use-transcript-edge-paging'

interface PinProps {
  budgetCut: number
  groupKeys: string[]
  groups: { weight: number }[]
}

const pinWindow = (count: number, newestWeight = 10): PinProps => {
  const groups = Array.from({ length: count }, (_, index) => ({ weight: index === count - 1 ? newestWeight : 10 }))

  return { budgetCut: 2, groupKeys: groups.map((_, index) => `g${index}`), groups }
}

describe('useNewerPagePin', () => {
  it('grows a Show earlier page from the held rows, leaving out the newest group as a full-page cut does', () => {
    const grown = (newestWeight: number) => {
      const { rerender, result } = renderHook(
        (props: PinProps) => useNewerPagePin({ ...props, mode: 'hold', sessionKey: 's' }),
        { initialProps: pinWindow(6) }
      )

      // A newer page is requested with g2 first mounted, then lands heavy enough to move the budget's cut to g7.
      act(() => result.current.pinFirstMountedRow())
      rerender({ ...pinWindow(10, newestWeight), budgetCut: 7 })
      expect(result.current.hiddenCount).toBe(2)

      return result.current.growBudget(50, 100)
    }

    // g2..g8 hold 70 units; one page adds 100 to that, whatever the newest group weighs.
    expect(grown(10)).toBe(170)
    expect(grown(1000)).toBe(170)
  })

  it('releases the pin on hide but bounds regrowth to its old row in the same session', () => {
    const history = { ...pinWindow(10), budgetCut: 7 }

    const { rerender, result } = renderHook(
      ({ cut, mode, sessionKey }: { cut: number; mode: 'hold' | 'release'; sessionKey: string }) =>
        useNewerPagePin({
          ...history,
          budgetCut: cut,
          mode,
          sessionKey
        }),
      { initialProps: { cut: 2, mode: 'hold', sessionKey: 's' } }
    )

    act(() => result.current.pinFirstMountedRow())
    rerender({ cut: 7, mode: 'release', sessionKey: 's' })
    expect(result.current.hiddenCount).toBe(7)
    expect(result.current.releasedTargetBehindCut).toBe(false)

    rerender({ cut: 7, mode: 'hold', sessionKey: 's' })
    expect(result.current.hiddenCount).toBe(7)
    expect(result.current.releasedTargetBehindCut).toBe(true)

    rerender({ cut: 2, mode: 'hold', sessionKey: 's' })
    expect(result.current.releasedTargetBehindCut).toBe(false)

    rerender({ cut: 7, mode: 'hold', sessionKey: 'other' })
    expect(result.current.releasedTargetBehindCut).toBe(false)
  })

  it('grows a Show earlier page past mounted weight on live chats when MIN_VISIBLE_GROUPS outweighs renderBudget (HADESK-883)', () => {
    // 12 heavy turns of 400 weight each: MIN_VISIBLE_GROUPS=8 leaves budgetCut=4 (4 hidden, 7 budgeted mounted = 2800).
    const groups = Array.from({ length: 12 }, () => ({ weight: 400 }))
    const groupKeys = groups.map((_, index) => `g${index}`)
    const { result } = renderHook(() =>
      useNewerPagePin({ budgetCut: 4, groupKeys, groups, mode: 'clear', sessionKey: 'live' })
    )

    expect(result.current.hiddenCount).toBe(4)
    // Growing from budget=600 by one 600-unit page must clear the 2800 mounted weight so at least one hidden turn reveals.
    expect(result.current.growBudget(600, 600)).toBe(3400)
  })

  it('grows a Show earlier page past mounted weight even when hiddenCount is 0 so window/REST prepends paint immediately (HADESK-883)', () => {
    // 8 heavy turns of 250 weight each: hiddenCount=0, 7 budgeted mounted = 1750 > 600 + 600.
    const groups = Array.from({ length: 8 }, () => ({ weight: 250 }))
    const groupKeys = groups.map((_, index) => `g${index}`)
    const { result } = renderHook(() =>
      useNewerPagePin({ budgetCut: 0, groupKeys, groups, mode: 'clear', sessionKey: 'live-window' })
    )

    expect(result.current.hiddenCount).toBe(0)
    // Growing for a 'window' expand must clear the 1750 mounted weight so newly prepended turns paint immediately.
    expect(result.current.growBudget(600, 600)).toBe(2350)
  })
})

describe('useTranscriptEdgePaging', () => {
  it('pages newer when the first scroll after an effect re-run reaches the historical bottom', () => {
    const rafSpy = vi.spyOn(window, 'requestAnimationFrame').mockReturnValue(1)

    try {
      const el = globalThis.document.createElement('div')
      el.scrollTop = 200
      Object.defineProperty(el, 'scrollHeight', { value: 1000, configurable: true })
      Object.defineProperty(el, 'clientHeight', { value: 500, configurable: true })
      const expandNewerWindow = vi.fn().mockResolvedValue(true)
      const scrollRef = { current: el }
      const loadSettledRef = { current: true }
      const restoreFromBottomRef = { current: null as number | null }
      const cancelRestoreRef = { current: null as (() => void) | null }
      const { rerender } = renderHook(
        ({ hiddenCount }: { hiddenCount: number }) =>
          useTranscriptEdgePaging({
            cancelRestoreRef,
            expandNewerWindow,
            hiddenCount,
            isAtBottom: false,
            isHistorical: true,
            loadSettledRef,
            newerAvailable: true,
            olderAvailable: true,
            onNewerRequested: vi.fn(),
            paneVisible: true,
            restoreFromBottomRef,
            requestToLatest: vi.fn(),
            scrollRef,
            sessionKey: 's',
            showEarlier: vi.fn(),
            stopScroll: vi.fn()
          }),
        { initialProps: { hiddenCount: 5 } }
      )

      rerender({ hiddenCount: 4 })
      el.scrollTop = 500
      act(() => {
        el.dispatchEvent(new Event('scroll'))
      })
      expect(expandNewerWindow).toHaveBeenCalledTimes(1)
    } finally {
      rafSpy.mockRestore()
    }
  })

  it('still pages earlier on a jump to the top right after an effect re-run drops the baseline', () => {
    const rafs: FrameRequestCallback[] = []
    const rafSpy = vi.spyOn(window, 'requestAnimationFrame').mockImplementation(cb => {
      rafs.push(cb)

      return rafs.length
    })

    try {
      const el = document.createElement('div')
      let top = 500
      Object.defineProperty(el, 'scrollTop', {
        get: () => top,
        set: v => {
          top = v
        },
        configurable: true
      })
      Object.defineProperty(el, 'scrollHeight', { value: 1000, configurable: true })
      Object.defineProperty(el, 'clientHeight', { value: 500, configurable: true })

      const showEarlier = vi.fn()
      const scrollRef = { current: el }
      const loadSettledRef = { current: true }
      const restoreFromBottomRef = { current: null as number | null }
      const cancelRestoreRef = { current: null as (() => void) | null }

      const { rerender } = renderHook(
        ({ isAtBottom }: { isAtBottom: boolean }) =>
          useTranscriptEdgePaging({
            cancelRestoreRef,
            expandNewerWindow: vi.fn(),
            hiddenCount: 5,
            isAtBottom,
            isHistorical: false,
            loadSettledRef,
            newerAvailable: false,
            olderAvailable: true,
            onNewerRequested: vi.fn(),
            paneVisible: true,
            restoreFromBottomRef,
            requestToLatest: vi.fn(),
            scrollRef,
            sessionKey: 's',
            showEarlier,
            stopScroll: vi.fn()
          }),
        { initialProps: { isAtBottom: true } }
      )

      act(() => {
        while (rafs.length > 0) {
          rafs.shift()!(16)
        }
      })

      rerender({ isAtBottom: false })

      top = 0
      act(() => {
        el.dispatchEvent(new Event('scroll'))
      })

      expect(showEarlier).toHaveBeenCalledTimes(1)
    } finally {
      rafSpy.mockRestore()
    }
  })
})
