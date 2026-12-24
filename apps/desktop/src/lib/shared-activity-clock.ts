import { createRendererLoopPauseController, RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE } from '@/lib/renderer-loop-pause'

const REDUCED_MOTION_QUERY = '(prefers-reduced-motion: reduce)'

export interface CompositorStepAnimationOptions {
  /** Cycle duration in milliseconds (matches the original CSS animation duration). */
  durationMs: number
  /** Compositor-only keyframes (typically `transform`). */
  keyframes: Keyframe[]
  /** Element observed for viewport/ancestor-clip visibility (defaults to `target`). */
  observe?: Element | null
  /** Discrete step count for `steps(N)` (jump-end). */
  steps: number
  /** HTML element promoted and animated on the compositor thread. */
  target: HTMLElement
}

interface CompositorSubscriber {
  animation: Animation | null
  intersecting: boolean
  options: CompositorStepAnimationOptions
}

const compositorSubscribers = new Set<CompositorSubscriber>()
const compositorByElement = new Map<Element, Set<CompositorSubscriber>>()

let pauseController: ReturnType<typeof createRendererLoopPauseController> | null = null
let pausedAttrObserver: MutationObserver | null = null
let reducedMotionQuery: MediaQueryList | null = null
let intersectionObserver: IntersectionObserver | null = null

function isGloballyPaused(): boolean {
  return (
    Boolean(pauseController?.isPaused()) ||
    document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE) ||
    Boolean(reducedMotionQuery?.matches)
  )
}

function startCompositorSubscriber(sub: CompositorSubscriber): void {
  const { durationMs, keyframes, steps, target } = sub.options
  target.dataset.animating = 'true'

  if (sub.animation || typeof target.animate !== 'function') {
    return
  }

  const animation = target.animate(keyframes, {
    duration: durationMs,
    easing: `steps(${steps})`,
    iterations: Number.POSITIVE_INFINITY
  })

  // Anchor every animation of the same cadence to the shared document timeline
  // origin so concurrent spinners step on the exact same compositor frame.
  if (document.timeline?.currentTime != null) {
    try {
      animation.startTime = 0
    } catch {
      // Ignore timelines that disallow setting startTime directly.
    }
  }

  sub.animation = animation
}

function stopCompositorSubscriber(sub: CompositorSubscriber): void {
  if (sub.animation) {
    sub.animation.cancel()
    sub.animation = null
  }

  delete sub.options.target.dataset.animating
}

function syncCompositorSubscribers(): void {
  if (compositorSubscribers.size === 0) {
    return
  }

  const paused = isGloballyPaused()

  for (const sub of compositorSubscribers) {
    if (paused || !sub.intersecting) {
      stopCompositorSubscriber(sub)
    } else {
      startCompositorSubscriber(sub)
    }
  }
}

function handleIntersections(entries: IntersectionObserverEntry[]): void {
  const paused = isGloballyPaused()

  for (const entry of entries) {
    const group = compositorByElement.get(entry.target)

    if (!group) {
      continue
    }

    for (const sub of group) {
      if (sub.intersecting === entry.isIntersecting) {
        continue
      }

      sub.intersecting = entry.isIntersecting

      if (paused || !entry.isIntersecting) {
        stopCompositorSubscriber(sub)
      } else {
        startCompositorSubscriber(sub)
      }
    }
  }
}

function attachVisibilityListeners(): void {
  if (pauseController) {
    return
  }

  pauseController = createRendererLoopPauseController(syncCompositorSubscribers)

  if (typeof MutationObserver !== 'undefined') {
    pausedAttrObserver = new MutationObserver(syncCompositorSubscribers)
    pausedAttrObserver.observe(document.documentElement, {
      attributeFilter: [RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE],
      attributes: true
    })
  }

  if (typeof window.matchMedia === 'function') {
    reducedMotionQuery = window.matchMedia(REDUCED_MOTION_QUERY)
    reducedMotionQuery?.addEventListener?.('change', syncCompositorSubscribers)
  }

  if (typeof IntersectionObserver === 'function') {
    intersectionObserver = new IntersectionObserver(handleIntersections, { root: null })
  }
}

function detachVisibilityListeners(): void {
  if (compositorSubscribers.size > 0) {
    return
  }

  pauseController?.dispose()
  pauseController = null
  pausedAttrObserver?.disconnect()
  pausedAttrObserver = null
  reducedMotionQuery?.removeEventListener?.('change', syncCompositorSubscribers)
  reducedMotionQuery = null
  intersectionObserver?.disconnect()
  intersectionObserver = null
  compositorByElement.clear()
}

function observeElement(element: Element, subscriber: CompositorSubscriber): void {
  let group = compositorByElement.get(element)

  if (!group) {
    group = new Set()
    compositorByElement.set(element, group)
    intersectionObserver?.observe(element)
  }

  group.add(subscriber)
}

function unobserveElement(element: Element, subscriber: CompositorSubscriber): void {
  const group = compositorByElement.get(element)

  if (!group) {
    return
  }

  group.delete(subscriber)

  if (group.size === 0) {
    compositorByElement.delete(element)
    intersectionObserver?.unobserve(element)
  }
}

/**
 * Run a discrete `steps(N)` Web Animation on an element's compositor layer at
 * its full cadence with zero JS timers and zero per-frame main-thread commits.
 *
 * Unlike CSS `@keyframes`, Web Animations dispatch no `animationiteration`
 * events, so Chromium keeps them completely off the main thread across cycle
 * boundaries while still skipping `DrawFrame` on vsyncs where `steps(N)` holds
 * the same frame. Anchoring `startTime = 0` keeps every spinner of the same
 * cadence stepping together.
 *
 * Shares the renderer's single `IntersectionObserver`, `MutationObserver`,
 * reduced-motion query, and window-visibility controller: hidden, minimized,
 * paused, reduced-motion, and off-screen animations are cancelled and drop
 * `data-animating` (releasing `will-change: transform` layers). Visible unfocused
 * windows stay smooth by default.
 */
export function subscribeCompositorStepAnimation(options: CompositorStepAnimationOptions): () => void {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return () => undefined
  }

  const sub: CompositorSubscriber = {
    animation: null,
    intersecting: true,
    options
  }

  compositorSubscribers.add(sub)
  attachVisibilityListeners()

  const observed = options.observe ?? options.target
  observeElement(observed, sub)

  if (isGloballyPaused()) {
    stopCompositorSubscriber(sub)
  } else {
    startCompositorSubscriber(sub)
  }

  return () => {
    if (!compositorSubscribers.delete(sub)) {
      return
    }

    stopCompositorSubscriber(sub)
    unobserveElement(observed, sub)
    detachVisibilityListeners()
  }
}

export function __resetActivityClockForTests(): void {
  for (const sub of compositorSubscribers) {
    stopCompositorSubscriber(sub)
  }

  compositorSubscribers.clear()
  detachVisibilityListeners()
}
