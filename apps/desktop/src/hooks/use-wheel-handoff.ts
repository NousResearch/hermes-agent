import { useCallback } from 'react'

const LINE_HEIGHT_PX = 16

function verticalScrollParent(el: HTMLElement): HTMLElement | null {
  for (let node = el.parentElement; node; node = node.parentElement) {
    const { overflowY } = getComputedStyle(node)

    if ((overflowY === 'auto' || overflowY === 'scroll') && node.scrollHeight > node.clientHeight) {
      return node
    }
  }

  return null
}

function wheelPixels(event: WheelEvent, page: HTMLElement): number {
  if (event.deltaMode === WheelEvent.DOM_DELTA_LINE) {
    return event.deltaY * LINE_HEIGHT_PX
  }

  if (event.deltaMode === WheelEvent.DOM_DELTA_PAGE) {
    return event.deltaY * page.clientHeight
  }

  return event.deltaY
}

/**
 * Pass vertical wheel input a nested scroll box can no longer use on to the scroller around it.
 *
 * Browsers latch a wheel gesture (a trackpad swipe and its momentum, a fast wheel
 * spin) to the scroller it started in. A box that reaches its end mid-gesture then
 * swallows the rest, and the page only moves once the reader stops and starts again.
 * At the edge the delta goes to the page instead; a gesture that starts there is
 * taken over whole, so the page never scrolls twice for one event.
 */
export function handOffWheelAtEdge(box: HTMLElement, event: WheelEvent): void {
  if (event.ctrlKey || event.deltaY === 0 || Math.abs(event.deltaY) <= Math.abs(event.deltaX)) {
    return
  }

  const atEdge =
    event.deltaY > 0 ? box.scrollTop + box.clientHeight >= box.scrollHeight - 1 : box.scrollTop <= 0

  const page = atEdge ? verticalScrollParent(box) : null

  if (!page) {
    return
  }

  if (event.cancelable) {
    event.preventDefault()
  }

  page.scrollTop += wheelPixels(event, page)
}

/** A ref for a nested scroll box whose wheel input continues into the page at its edges. */
export function useWheelHandoff<T extends HTMLElement>(enabled = true) {
  return useCallback(
    (box: null | T) => {
      if (!box || !enabled) {
        return
      }

      const onWheel = (event: WheelEvent) => handOffWheelAtEdge(box, event)
      box.addEventListener('wheel', onWheel, { passive: false })

      return () => box.removeEventListener('wheel', onWheel)
    },
    [enabled]
  )
}
