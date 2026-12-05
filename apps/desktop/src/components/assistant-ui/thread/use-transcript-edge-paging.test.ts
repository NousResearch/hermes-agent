// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { useNewerPagePin } from './use-transcript-edge-paging'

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
})
