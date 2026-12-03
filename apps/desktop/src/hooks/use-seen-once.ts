import { type RefObject, useEffect, useState } from 'react'

/** Called once, the first time the observed element intersects the viewport. */
type VisibilityCallback = () => void

interface ObservationGroup {
  callbacks: Map<Element, VisibilityCallback>
  observer: IntersectionObserver
}

/**
 * One IntersectionObserver per rootMargin, shared by every observer caller.
 * A transcript can mount hundreds of code blocks at once; creating an
 * observer per block would register hundreds of nodes against the same root
 * for a single bit of information. Groups drain as blocks are unobserved.
 */
const groups = new Map<string, ObservationGroup>()

function observeVisibility(element: Element, rootMargin: string, onVisible: VisibilityCallback): () => void {
  let group = groups.get(rootMargin)

  if (!group) {
    const callbacks = new Map<Element, VisibilityCallback>()
    group = {
      callbacks,
      observer: new IntersectionObserver(
        entries => {
          for (const entry of entries) {
            if (!entry.isIntersecting) {
              continue
            }

            const callback = entry.target ? callbacks.get(entry.target) : undefined

            if (callback) {
              callback()
            } else if (!entry.target) {
              // Browsers always attribute an entry to its target; a partial
              // test doubler may not. With nothing to match, notify every
              // observed element — the observer only reports intersections.
              callbacks.forEach(pending => pending())
            }
          }
        },
        { rootMargin }
      )
    }
    groups.set(rootMargin, group)
  }

  group.callbacks.set(element, onVisible)
  group.observer.observe(element)

  return () => {
    group.callbacks.delete(element)
    group.observer.unobserve(element)

    if (group.callbacks.size === 0) {
      group.observer.disconnect()
      groups.delete(rootMargin)
    }
  }
}

/**
 * Whether the element's box already overlaps the viewport, expanded by the
 * first `rootMargin` value (a vertical px inset — the only form our callers
 * use). Uses layout as it stands at mount so an element already on screen
 * never waits a frame for the observer's first delivery. Where layout has not
 * run (all boxes are zero-sized), this reports visible: there is nothing to
 * wait for.
 */
function isInViewport(node: Element, rootMargin: string): boolean {
  const margin = Number.parseFloat(rootMargin) || 0
  const viewportHeight = window.innerHeight || document.documentElement.clientHeight || 0
  const rect = node.getBoundingClientRect()

  return rect.bottom >= -margin && rect.top <= viewportHeight + margin
}

export interface UseSeenOnceOptions {
  /**
   * Extra distance around the viewport that still counts as seen, so
   * expensive work can finish before the element scrolls in. CSS shorthand is
   * parsed for its first (vertical) px value.
   */
  rootMargin?: string
  /**
   * Skip the observer's first delivery when the element is already on screen.
   * Costs one layout read on mount; callers that only care about scrolling
   * can leave it off.
   */
  checkInitialVisibility?: boolean
}

/**
 * Latches true the first time `ref`'s element intersects the viewport (through
 * every clipping scroll ancestor), and stays true. Expensive work that only
 * matters once seen (syntax highlighting) waits on it, so mounting a long
 * transcript does not pay for content the reader never scrolls to.
 * Without IntersectionObserver it reports true at once (nothing to wait on).
 */
export function useSeenOnce(
  ref: RefObject<Element | null>,
  enabled = true,
  { checkInitialVisibility = false, rootMargin = '0px' }: UseSeenOnceOptions = {}
): boolean {
  const [seen, setSeen] = useState(() => typeof IntersectionObserver !== 'function')

  useEffect(() => {
    const node = ref.current

    if (!enabled || seen || !node) {
      return
    }

    if (typeof IntersectionObserver !== 'function' || (checkInitialVisibility && isInViewport(node, rootMargin))) {
      setSeen(true)

      return
    }

    return observeVisibility(node, rootMargin, () => setSeen(true))
  }, [checkInitialVisibility, enabled, ref, rootMargin, seen])

  return seen
}
