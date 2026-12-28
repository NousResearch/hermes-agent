import { type RefCallback, useCallback, useState } from 'react'

/** A fractional zoom leaves a fully shown tab a pixel or so short of its own width. */
const EPSILON = 2
/** One report per 1% shown: finer than the slack above for any tab a strip draws. */
const STEPS = Array.from({ length: 101 }, (_, index) => index / 100)

/** Whether the strip cuts this tab off at an edge. A tab wider than the whole strip counts as shown
 *  once it fills it: it can never show more. */
export function isTabClipped(shown: number, tab: number, strip: number): boolean {
  return shown < Math.min(tab, strip) - EPSILON
}

/** Follows scrolling, resizes and neighbours coming and going, without reading layout itself.
 *  Give the returned ref to the tab. It follows the element, not the component: a chat's tab gets a
 *  menu around it with its first message, which replaces its DOM node without drawing the tab again. */
export function useTabClipped(enabled: boolean): [clipped: boolean, tabRef: RefCallback<HTMLElement>] {
  const [clipped, setClipped] = useState(false)

  const tabRef = useCallback(
    (tab: HTMLElement | null) => {
      const strip = tab?.closest("[role='tablist']")

      if (!enabled || !tab || !strip || typeof IntersectionObserver !== 'function') {
        return
      }

      const observer = new IntersectionObserver(
        entries => {
          const entry = entries.at(-1)

          if (entry?.rootBounds) {
            setClipped(
              isTabClipped(entry.intersectionRect.width, entry.boundingClientRect.width, entry.rootBounds.width)
            )
          }
        },
        { root: strip, threshold: STEPS }
      )

      observer.observe(tab)

      return () => {
        observer.disconnect()
        setClipped(false)
      }
    },
    [enabled]
  )

  return [clipped, tabRef]
}
