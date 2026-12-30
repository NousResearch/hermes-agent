import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { CatalogFeaturedSlider } from './catalog-featured-slider'

/** Tells the slider whether the browser can see it. */
let scrollIntoSight: (seen: boolean) => void = () => undefined

beforeEach(() => {
  vi.useFakeTimers()
  vi.stubGlobal(
    'IntersectionObserver',
    class {
      constructor(report: (entries: { isIntersecting: boolean }[]) => void) {
        scrollIntoSight = seen => act(() => report([{ isIntersecting: seen }]))
      }

      disconnect() {}
      observe() {}
    }
  )
  Element.prototype.scrollTo = vi.fn<() => void>()
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

const wait = (ms: number) => act(() => void vi.advanceTimersByTime(ms))
/** The other slides are hidden from assistive technology. */
const shown = () => screen.getByRole('group').textContent

it('moves on by itself while in view, stands still while scrolled away, and goes on after', () => {
  render(<CatalogFeaturedSlider slides={['one', 'two', 'three']} />)

  scrollIntoSight(true)
  wait(7_000)
  expect(shown()).toBe('two')

  scrollIntoSight(false)
  vi.mocked(Element.prototype.scrollTo).mockClear()
  wait(60_000)
  expect(Element.prototype.scrollTo).not.toHaveBeenCalled()

  scrollIntoSight(true)
  wait(7_000)
  expect(shown()).toBe('three')
})
