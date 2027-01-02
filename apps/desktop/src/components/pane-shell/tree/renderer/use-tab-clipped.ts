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

/** The longest pause inside a double-click. The pointer can leave between its presses: a finger lifts,
 *  and a press that may become a drag is captured. */
export const DOUBLE_CLICK_MS = 500

/** Follows scrolling, resizes and neighbours coming and going, without reading layout itself.
 *  Give the returned ref to the tab. It follows the element, not the component: a chat's tab gets a
 *  menu around it with its first message, which replaces its DOM node without drawing the tab again.
 *
 *  A tab pressed while cut off scrolls into view under the pointer. It counts as cut off until the
 *  pointer leaves, or the second press of a double-click would land on its close button. */
export function useTabClipped(enabled: boolean): [clipped: boolean, tabRef: RefCallback<HTMLElement>] {
  const [clipped, setClipped] = useState(false)

  const tabRef = useCallback(
    (tab: HTMLElement | null) => {
      const strip = tab?.closest("[role='tablist']")

      if (!enabled || !tab || !strip || typeof IntersectionObserver !== 'function') {
        return
      }

      let cut = false
      let held = false
      let release = 0

      const update = () => setClipped(cut || held)

      const stay = () => window.clearTimeout(release)

      const onPress = () => {
        stay()
        held ||= cut
      }

      const onLeave = () => {
        stay()

        if (held) {
          release = window.setTimeout(() => {
            held = false
            update()
          }, DOUBLE_CLICK_MS)
        }
      }

      const observer = new IntersectionObserver(
        entries => {
          const entry = entries.at(-1)

          if (entry?.rootBounds) {
            cut = isTabClipped(entry.intersectionRect.width, entry.boundingClientRect.width, entry.rootBounds.width)
            update()
          }
        },
        { root: strip, threshold: STEPS }
      )

      observer.observe(tab)
      tab.addEventListener('pointerdown', onPress, true)
      tab.addEventListener('pointerenter', stay)
      tab.addEventListener('pointerleave', onLeave)

      return () => {
        observer.disconnect()
        stay()
        tab.removeEventListener('pointerdown', onPress, true)
        tab.removeEventListener('pointerenter', stay)
        tab.removeEventListener('pointerleave', onLeave)
        setClipped(false)
      }
    },
    [enabled]
  )

  return [clipped, tabRef]
}
