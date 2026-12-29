import { type RefObject, useEffect, useState } from 'react'

/** Called once, the first time the observed element intersects the viewport. */
type VisibilityCallback = () => void

interface ObservationGroup {
  callbacks: Map<Element, VisibilityCallback>
  observer: IntersectionObserver
}

/**
 * One IntersectionObserver per (root, rootMargin), shared by every observer
 * caller. A transcript can mount hundreds of code blocks at once; creating an
 * observer per block would register hundreds of nodes against the same root
 * for a single bit of information. Groups drain as blocks are unobserved.
 *
 * Roots from the DOM are keyed through a WeakMap so a detached scroll
 * container (a closed tab's transcript) is collectable with its observer.
 * `root: null` (the viewport) has no element to key on, so it lives in a
 * plain Map.
 */
const groupsByRoot = new WeakMap<Element, Map<string, ObservationGroup>>()
const viewportGroups = new Map<string, ObservationGroup>()

function createGroup(root: Element | null, rootMargin: string): ObservationGroup {
  const callbacks = new Map<Element, VisibilityCallback>()

  return {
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
      { root, rootMargin }
    )
  }
}

function groupFor(root: Element | null, rootMargin: string): ObservationGroup {
  if (root === null) {
    let group = viewportGroups.get(rootMargin)

    if (!group) {
      group = createGroup(null, rootMargin)
      viewportGroups.set(rootMargin, group)
    }

    return group
  }

  let byMargin = groupsByRoot.get(root)

  if (!byMargin) {
    byMargin = new Map()
    groupsByRoot.set(root, byMargin)
  }

  let group = byMargin.get(rootMargin)

  if (!group) {
    group = createGroup(root, rootMargin)
    byMargin.set(rootMargin, group)
  }

  return group
}

function releaseGroup(root: Element | null, rootMargin: string, group: ObservationGroup): void {
  if (root === null) {
    if (viewportGroups.get(rootMargin) === group) {
      viewportGroups.delete(rootMargin)
    }

    return
  }

  const byMargin = groupsByRoot.get(root)

  // Only drop the slot if it still points at this group: a newer group for the
  // same root/margin may already have replaced it.
  if (byMargin?.get(rootMargin) === group) {
    byMargin.delete(rootMargin)

    if (byMargin.size === 0) {
      groupsByRoot.delete(root)
    }
  }
}

function observeVisibility(
  element: Element,
  root: Element | null,
  rootMargin: string,
  onVisible: VisibilityCallback
): () => void {
  const group = groupFor(root, rootMargin)

  group.callbacks.set(element, onVisible)
  group.observer.observe(element)

  return () => {
    group.callbacks.delete(element)
    group.observer.unobserve(element)

    if (group.callbacks.size === 0) {
      group.observer.disconnect()
      releaseGroup(root, rootMargin, group)
    }
  }
}

/** Scroll containers whose far-off content waits to be seen: the transcript, and anything marked. */
export const SEEN_ROOT_SELECTOR = '[data-slot="aui_thread-viewport"], [data-seen-root]'

export interface UseSeenOnceOptions {
  /**
   * Extra distance around the viewport that still counts as seen, so
   * expensive work can finish before the element scrolls in. CSS shorthand is
   * parsed for its first (vertical) px value.
   */
  rootMargin?: string
  /**
   * CSS selector for the element whose box is the intersection root. Resolved
   * against the observed node by `closest()`. Without an ancestor match the
   * viewport (`root: null`) is used. Pass the enclosing scroll container so
   * `rootMargin` expands that container's box instead of being clipped away by
   * its own overflow.
   */
  rootSelector?: string
}

/**
 * Latches true the first time `ref`'s element intersects the root (the
 * enclosing scroll container when `rootSelector` resolves, otherwise the
 * viewport), and stays true. Expensive work that only matters once seen
 * (syntax highlighting) waits on it, so mounting a long transcript does not
 * pay for content the reader never scrolls to.
 *
 * There is deliberately no synchronous layout read on mount: `getBoundingClientRect`
 * reports a zero rect for an element in a hidden or `content-visibility:
 * hidden` pane, and reading it would force layout through every
 * `[content-visibility:auto]` row of the transcript. IntersectionObserver
 * delivers the element's initial intersection before the next paint, which is
 * the same seam `FileDiffPanel` relies on.
 * Without IntersectionObserver it reports true at once (nothing to wait on).
 */
export function useSeenOnce(
  ref: RefObject<Element | null>,
  enabled = true,
  { rootMargin = '0px', rootSelector }: UseSeenOnceOptions = {}
): boolean {
  const [seen, setSeen] = useState(() => typeof IntersectionObserver !== 'function')

  useEffect(() => {
    const node = ref.current

    if (!enabled || seen || !node) {
      return
    }

    if (typeof IntersectionObserver !== 'function') {
      setSeen(true)

      return
    }

    const root = rootSelector ? node.closest(rootSelector) : null

    return observeVisibility(node, root, rootMargin, () => setSeen(true))
  }, [enabled, ref, rootMargin, rootSelector, seen])

  return seen
}
