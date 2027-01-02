/**
 * One animation frame per scroll viewport, in two phases: every subscriber reads
 * geometry first (from the one box measured here), then every subscriber writes.
 *
 * The transcript's per-frame work is split across hooks that each used to own a
 * `requestAnimationFrame`: the sticky-prompt clip writes `--sticky-prompt-clip`
 * onto covered turns, while the messages-below count and the timeline tick binary
 * search transcript boxes. In registration order the clip's style writes landed
 * between those reads, and the next read had to lay the whole transcript out
 * again — the forced synchronous layout this shares away. With one frame and
 * reads ahead of writes, a frame lays out once: the styles written at the end
 * cannot dirty the geometry any other subscriber reads in the same pass.
 *
 * Subscribers are per viewport: split panes each own a frame, and the last
 * unsubscribe cancels the pending one.
 */

/** The single geometry read of a frame, taken before any subscriber writes. */
export interface ScrollFrameGeometry {
  /** The viewport's box, read before any subscriber writes. */
  rect: DOMRect
  scrollTop: number
  /** Read an element's box once per frame, shared by every subscriber. */
  readRect: (element: HTMLElement) => DOMRect
}

/** One participant in a viewport's frame. Omit a phase to skip it. */
export interface ScrollFrameSubscriber {
  /** Measure and stash this frame's work. Runs before every `write`. */
  read?: (geometry: ScrollFrameGeometry) => void
  /** Apply what `read` stashed. Runs after every subscriber's `read`. */
  write?: () => void
}

interface ViewportFrame {
  frame: number
  subscribers: Set<ScrollFrameSubscriber>
}

const viewportFrames = new WeakMap<HTMLElement, ViewportFrame>()

/** Register *subscriber* on *viewport*'s frame. Returns the unsubscribe. */
export function subscribeScrollFrame(viewport: HTMLElement, subscriber: ScrollFrameSubscriber): () => void {
  let entry = viewportFrames.get(viewport)

  if (!entry) {
    entry = { frame: 0, subscribers: new Set<ScrollFrameSubscriber>() }
    viewportFrames.set(viewport, entry)
  }

  const owned = entry
  owned.subscribers.add(subscriber)

  return () => {
    owned.subscribers.delete(subscriber)

    if (owned.subscribers.size > 0) {
      return
    }

    if (owned.frame) {
      cancelAnimationFrame(owned.frame)
    }

    if (viewportFrames.get(viewport) === owned) {
      viewportFrames.delete(viewport)
    }
  }
}

/** Ask for *viewport*'s next frame. Coalesces every request in one frame into one callback. */
export function requestScrollFrame(viewport: HTMLElement): void {
  const entry = viewportFrames.get(viewport)

  // A request from inside the frame (a write that needs another pass) queues the
  // next one: `frame` is cleared before subscribers run.
  if (!entry || entry.frame) {
    return
  }

  entry.frame = requestAnimationFrame(() => {
    entry.frame = 0

    const rect = viewport.getBoundingClientRect()
    const rects = new Map<HTMLElement, DOMRect>([[viewport, rect]])
    const geometry = {
      rect,
      scrollTop: viewport.scrollTop,
      readRect: (element: HTMLElement) => {
        const cached = rects.get(element)

        if (cached) {
          return cached
        }

        const measured = element.getBoundingClientRect()
        rects.set(element, measured)

        return measured
      }
    }

    for (const subscriber of entry.subscribers) {
      subscriber.read?.(geometry)
    }

    for (const subscriber of entry.subscribers) {
      subscriber.write?.()
    }
  })
}
