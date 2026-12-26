import { createRendererLoopPauseController, RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE } from '@/lib/renderer-loop-pause'

const REDUCED_MOTION_QUERY = '(prefers-reduced-motion: reduce)'

export interface CompositorStepAnimationOptions {
  /** Cycle duration in milliseconds (matches the original CSS animation duration). */
  durationMs: number
  /** Start caller-paused (no running animation created until resumed). */
  initialPaused?: boolean
  /** Compositor-only keyframes (typically `transform`). */
  keyframes: Keyframe[]
  /** Element observed for viewport/ancestor-clip visibility (defaults to `target`). */
  observe?: Element | null
  /** Discrete step count for `steps(N)` (jump-end). */
  steps: number
  /** HTML element promoted and animated on the compositor thread. */
  target: HTMLElement
}

export interface CompositorStepAnimationHandle {
  dispose: () => void
  /** Freeze or resume in place via `animation.pause()` without cancelling the
   *  current frame; resuming re-anchors `startTime = 0` to rejoin shared phase. */
  setPaused: (paused: boolean) => void
}

interface CompositorSubscriber {
  animation: Animation | null
  callerPaused: boolean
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

function anchorStartTime(animation: Animation): void {
  // Anchor every animation of the same cadence to the shared document timeline
  // origin so concurrent spinners step on the exact same compositor frame.
  if (document.timeline?.currentTime != null) {
    try {
      animation.startTime = 0
    } catch {
      // Ignore timelines that disallow setting startTime directly.
    }
  }
}

function startCompositorSubscriber(sub: CompositorSubscriber): void {
  if (sub.callerPaused) {
    return
  }

  const { durationMs, keyframes, steps, target } = sub.options
  target.dataset.animating = 'true'

  if (sub.animation) {
    anchorStartTime(sub.animation)
    sub.animation.play?.()

    return
  }

  if (typeof target.animate !== 'function') {
    return
  }

  const animation = target.animate(keyframes, {
    duration: durationMs,
    easing: `steps(${steps})`,
    iterations: Number.POSITIVE_INFINITY
  })

  anchorStartTime(animation)
  sub.animation = animation
}

function pauseCompositorSubscriber(sub: CompositorSubscriber): void {
  sub.animation?.pause?.()
  delete sub.options.target.dataset.animating
}

function stopCompositorSubscriber(sub: CompositorSubscriber): void {
  if (sub.animation) {
    sub.animation.cancel()
    sub.animation = null
  }

  delete sub.options.target.dataset.animating
}

function applySubscriberState(sub: CompositorSubscriber, globallyPaused: boolean): void {
  if (globallyPaused || !sub.intersecting) {
    stopCompositorSubscriber(sub)
  } else if (sub.callerPaused) {
    pauseCompositorSubscriber(sub)
  } else {
    startCompositorSubscriber(sub)
  }
}

function syncCompositorSubscribers(): void {
  if (compositorSubscribers.size === 0) {
    return
  }

  const paused = isGloballyPaused()

  for (const sub of compositorSubscribers) {
    applySubscriberState(sub, paused)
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
      applySubscriberState(sub, paused)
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
export function createCompositorStepAnimation(options: CompositorStepAnimationOptions): CompositorStepAnimationHandle {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return { dispose: () => undefined, setPaused: () => undefined }
  }

  const sub: CompositorSubscriber = {
    animation: null,
    callerPaused: Boolean(options.initialPaused),
    intersecting: true,
    options
  }

  compositorSubscribers.add(sub)
  attachVisibilityListeners()

  const observed = options.observe ?? options.target
  observeElement(observed, sub)
  applySubscriberState(sub, isGloballyPaused())

  return {
    dispose: () => {
      if (!compositorSubscribers.delete(sub)) {
        return
      }

      stopCompositorSubscriber(sub)
      unobserveElement(observed, sub)
      detachVisibilityListeners()
    },
    setPaused: (nextPaused: boolean) => {
      if (sub.callerPaused === nextPaused || !compositorSubscribers.has(sub)) {
        return
      }

      sub.callerPaused = nextPaused
      applySubscriberState(sub, isGloballyPaused())
    }
  }
}

export function subscribeCompositorStepAnimation(options: CompositorStepAnimationOptions): () => void {
  return createCompositorStepAnimation(options).dispose
}

export function __resetActivityClockForTests(): void {
  for (const sub of compositorSubscribers) {
    stopCompositorSubscriber(sub)
  }

  compositorSubscribers.clear()
  detachVisibilityListeners()
}
