import { type RefObject, useLayoutEffect, useRef, useState, useSyncExternalStore } from 'react'

/** HADESK-436's disclosure choreography. Scoped to the Portal sidebar; the Classic shell and the
 *  shared motion tokens stay untouched. */
export const PORTAL_DISCLOSURE_MOTION = {
  expandHeightMs: 400,
  expandRowMs: 210,
  expandStaggerMs: 150,
  collapseHeightMs: 190,
  collapseHoldRatio: 0.16,
  collapseRowMs: 100,
  collapseStaggerMs: 90,
  caretMs: 240,
  countInMs: 180,
  countOutMs: 120,
  chatCrossfadeMs: 180,
  outlineDrawMs: 360,
  outlineRedrawFadeMs: 90,
  outlineRedrawMs: 450,
  outlineDeviceHideMs: 140
} as const

export const DISCLOSURE_ROW_SELECTOR = [
  '[data-slot="agent-heading"]',
  '.portal-agent-header-slot',
  '.portal-agent-section > .portal-section-header',
  '.portal-project-empty-new',
  '.portal-project-import-banner',
  '.portal-project-loading',
  '.portal-project-item',
  '.portal-session-more-row',
  '.portal-session-row'
].join(', ')

const EXPAND_HEIGHT_EASE = 'cubic-bezier(.45,0,.55,1)'
const EXPAND_ROW_EASE = 'cubic-bezier(.42,0,.8,.55)'
const COLLAPSE_ROW_EASE = 'ease-in-out'
/** Decelerating, so the fold never reaches peak velocity on its last frame (which read as a snap). */
const COLLAPSE_EASE = 'cubic-bezier(0.2, 0.8, 0.2, 1)'
const OUTLINE_FADE_EASE = 'cubic-bezier(.42,0,.8,.55)'

/** A top-to-bottom arrival: the first row starts at once, the last at the 150ms cap. */
export function expansionDelay(index: number, count: number): number {
  if (count <= 1 || index <= 0) {
    return 0
  }

  const position = Math.min(index, count - 1) / (count - 1)

  return PORTAL_DISCLOSURE_MOTION.expandStaggerMs * (1 - Math.pow(1 - position, 1.8))
}

/** A bottom-to-top exit: the last row starts at once, the first at the 90ms cap. With a 100ms row
 *  fade every row, however many there are, is gone by the 190ms container collapse. */
export function collapseDelay(index: number, count: number): number {
  if (count <= 1) {
    return 0
  }

  const clamped = Math.min(Math.max(index, 0), count - 1)

  return PORTAL_DISCLOSURE_MOTION.collapseStaggerMs * (1 - clamped / (count - 1))
}

/** A clip that reveals `visibleHeight` of the wrapper's fixed `height`: the bottom inset is the
 *  hidden tail. Composited in Chromium, unlike a height animation. */
export function insetClip(visibleHeight: number, height: number): string {
  const tail = Math.max(0, Math.round(height - Math.max(0, Math.min(visibleHeight, height))))

  return `inset(0px 0px ${tail}px 0px)`
}

/** Unfold from the currently revealed slice to the whole body. */
export function expandClipKeyframes(fromVisible: number, height: number): Keyframe[] {
  return [{ clipPath: insetClip(fromVisible, height) }, { clipPath: 'inset(0px)' }]
}

/** The prototype's short hold before retracting: rows have faded by then, so no opaque text clips.
 *  The sibling FLIP holds on the same offsets, keeping the clip edge and the row above it locked. */
export function collapseClipKeyframes(fromVisible: number, height: number): Keyframe[] {
  const hold = insetClip(fromVisible, height)

  return [
    { clipPath: hold, offset: 0 },
    { clipPath: hold, offset: PORTAL_DISCLOSURE_MOTION.collapseHoldRatio },
    { clipPath: insetClip(0, height), offset: 1 }
  ]
}

/** The FLIP transport for every element below the disclosure: the same duration and easing as the
 *  clip, so the sibling's top edge stays on the clip's moving edge. */
export function siblingFlipKeyframes(fromY: number, toY: number, holdFrom = false): Keyframe[] {
  const start = { transform: `translateY(${fromY}px)` }

  if (!holdFrom) {
    return [start, { transform: `translateY(${toY}px)` }]
  }

  return [
    { ...start, offset: 0 },
    { ...start, offset: PORTAL_DISCLOSURE_MOTION.collapseHoldRatio },
    { transform: `translateY(${toY}px)`, offset: 1 }
  ]
}

/** Every element that must be FLIP-translated when the disclosure's layout height changes: the
 *  following element siblings at each ancestor level up to (not including) the scroller. Collecting
 *  per level keeps the sets disjoint, so nothing is transformed twice; inline transforms (dnd-kit
 *  writes `translate3d` on chat items) are left alone. */
export function collectFollowingSiblings(node: HTMLElement, boundary: Element | null): HTMLElement[] {
  const movers: HTMLElement[] = []
  let level: HTMLElement | null = node

  while (level?.parentElement) {
    if (level === boundary) {
      break
    }

    for (let sibling = level.nextElementSibling; sibling; sibling = sibling.nextElementSibling) {
      const element = sibling as HTMLElement

      if (element.hidden || element.hasAttribute('inert') || element.style.transform) {
        continue
      }

      movers.push(element)
    }

    level = level.parentElement

    if (level === boundary) {
      break
    }
  }

  return movers
}

/** `[data-portal-motion]` freezes the scroller mask, the agent texture blend and the sidebar's
 *  layout-budget resize loop while any disclosure moves. Refcounted so nested disclosures that
 *  settle independently never clear the flag early. */
const motionRoots = new Map<Element, number>()
const motionEndListeners = new Set<() => void>()

/** Notified when the last disclosure on a root settles: the sidebar flushes any resize it skipped. */
export function onPortalMotionEnd(listener: () => void): () => void {
  motionEndListeners.add(listener)

  return () => {
    motionEndListeners.delete(listener)
  }
}

export function beginPortalMotion(scope: Element | null): () => void {
  if (!scope) {
    return () => {}
  }

  const root =
    scope.closest('.portal-sidebar, .portal-sidebar-sections') ??
    (scope instanceof HTMLElement ? scope.parentElement : null) ??
    scope

  motionRoots.set(root, (motionRoots.get(root) ?? 0) + 1)
  root.setAttribute('data-portal-motion', '')
  let released = false

  return () => {
    if (released) {
      return
    }

    released = true
    const remaining = (motionRoots.get(root) ?? 1) - 1

    if (remaining > 0) {
      motionRoots.set(root, remaining)
      return
    }

    motionRoots.delete(root)
    root.removeAttribute('data-portal-motion')

    for (const listener of [...motionEndListeners]) {
      listener()
    }
  }
}

export function portalMotionActive(scope: Element | null): boolean {
  return Boolean(scope?.closest('[data-portal-motion]'))
}

export interface OutlineDrawPlan {
  duration: number
  keyframes: Keyframe[]
}

/** The same linear curve drives the stroke and its opacity. A redraw of an already-visible outline
 *  first fades it out over 90ms, resets the offset only at zero opacity, then draws for 360ms. */
export function outlineDrawPlan(opacity: number, strokeOffset: string, alreadyVisible: boolean): OutlineDrawPlan {
  if (!alreadyVisible) {
    return {
      duration: PORTAL_DISCLOSURE_MOTION.outlineDrawMs,
      keyframes: [
        { opacity: '0', strokeDashoffset: '1', offset: 0 },
        { opacity: '.30', strokeDashoffset: '.5', offset: 0.5 },
        { opacity: '.60', strokeDashoffset: '0', offset: 1 }
      ]
    }
  }

  return {
    duration: PORTAL_DISCLOSURE_MOTION.outlineRedrawMs,
    keyframes: [
      { opacity: String(Math.min(1, Math.max(0, opacity))), strokeDashoffset: strokeOffset, offset: 0 },
      {
        opacity: '0',
        strokeDashoffset: strokeOffset,
        offset: PORTAL_DISCLOSURE_MOTION.outlineRedrawFadeMs / PORTAL_DISCLOSURE_MOTION.outlineRedrawMs
      },
      {
        opacity: '0',
        strokeDashoffset: '1',
        offset: PORTAL_DISCLOSURE_MOTION.outlineRedrawFadeMs / PORTAL_DISCLOSURE_MOTION.outlineRedrawMs
      },
      { opacity: '.60', strokeDashoffset: '0', offset: 1 }
    ]
  }
}

export function outlineFadeKeyframes(opacity: string, strokeOffset: string): Keyframe[] {
  return [
    { opacity, strokeDashoffset: strokeOffset },
    { opacity: '0', strokeDashoffset: strokeOffset }
  ]
}

/** Both the OS preference and the renderer's paused flag settle every disclosure instantly. */
export function motionReduced(): boolean {
  if (typeof document !== 'undefined' && document.documentElement.hasAttribute('data-renderer-animations-paused')) {
    return true
  }

  return typeof window !== 'undefined' && typeof window.matchMedia === 'function'
    ? window.matchMedia('(prefers-reduced-motion: reduce)').matches
    : false
}

let detachMotion: (() => void) | null = null
const motionSubscribers = new Set<() => void>()

function subscribeMotion(notify: () => void): () => void {
  motionSubscribers.add(notify)

  if (!detachMotion && typeof window !== 'undefined' && typeof document !== 'undefined') {
    const notifyAll = () => {
      for (const listener of motionSubscribers) {
        listener()
      }
    }
    const media = typeof window.matchMedia === 'function' ? window.matchMedia('(prefers-reduced-motion: reduce)') : null
    media?.addEventListener?.('change', notifyAll)
    const observer =
      typeof MutationObserver === 'function'
        ? new MutationObserver(notifyAll)
        : null

    observer?.observe(document.documentElement, {
      attributeFilter: ['data-renderer-animations-paused'],
      attributes: true
    })

    detachMotion = () => {
      media?.removeEventListener?.('change', notifyAll)
      observer?.disconnect()
      detachMotion = null
    }
  }

  return () => {
    motionSubscribers.delete(notify)

    if (motionSubscribers.size === 0) {
      detachMotion?.()
    }
  }
}

export function useReducedMotion(): boolean {
  return useSyncExternalStore(subscribeMotion, motionReduced, () => false)
}

function computedOpacity(element: Element): number {
  const opacity = Number.parseFloat(getComputedStyle(element).opacity)

  return Number.isFinite(opacity) ? opacity : 1
}

/** A vertical flatten/flip: no rotation, no spin, no overshoot and no box movement. */
export function useCaretFlip(open: boolean): RefObject<HTMLSpanElement | null> {
  const ref = useRef<HTMLSpanElement>(null)
  const reduced = useReducedMotion()
  const animation = useRef<Animation | null>(null)
  const initialized = useRef(false)
  const previousOpen = useRef(open)

  useLayoutEffect(() => {
    const element = ref.current

    if (!element) {
      return
    }

    const target = open ? 'scaleY(-1)' : 'scaleY(1)'
    const openChanged = open !== previousOpen.current

    previousOpen.current = open

    if (reduced) {
      animation.current?.cancel()
      animation.current = null
      element.style.transform = target
      initialized.current = true
      return
    }

    if (initialized.current && !openChanged) {
      return
    }

    const from = getComputedStyle(element).transform
    const canAnimate = initialized.current && typeof element.animate === 'function'

    animation.current?.cancel()
    animation.current = null

    if (!canAnimate) {
      element.style.transform = target
      initialized.current = true
      return
    }

    const next = element.animate([{ transform: from }, { transform: target }], {
      duration: PORTAL_DISCLOSURE_MOTION.caretMs,
      easing: 'ease-in-out',
      fill: 'forwards'
    })

    animation.current = next
    next.finished
      .then(() => {
        if (animation.current !== next) {
          return
        }

        element.style.transform = target
        next.cancel()
        animation.current = null
      })
      .catch(() => {})
    initialized.current = true
  }, [open, reduced])

  useLayoutEffect(
    () => () => {
      animation.current?.cancel()
      animation.current = null
    },
    []
  )

  return ref
}

export interface CountFade {
  mounted: boolean
  ref: RefObject<HTMLSpanElement | null>
}

/** The folded machine's agent count: 180ms in on fold, 120ms out on unfold. The caller keeps the
 *  slot (and its box) mounted so the status, New agent and caret never move. */
export function useCountFade(open: boolean, enabled = true): CountFade {
  const [mounted, setMounted] = useState(!open)

  if (!open && !mounted) {
    setMounted(true)
  }

  const ref = useRef<HTMLSpanElement>(null)
  const reduced = useReducedMotion()
  const animation = useRef<Animation | null>(null)
  const initialized = useRef(false)
  const previousOpen = useRef(open)
  const previousEnabled = useRef(enabled)

  useLayoutEffect(() => {
    const element = ref.current
    const openChanged = open !== previousOpen.current
    const enabledChanged = enabled !== previousEnabled.current

    previousOpen.current = open
    previousEnabled.current = enabled

    if (!element || !enabled) {
      animation.current?.cancel()
      animation.current = null
      initialized.current = true

      if (open) {
        setMounted(false)
      }

      return
    }

    const target = open ? '0' : '1'

    if (reduced) {
      animation.current?.cancel()
      animation.current = null
      element.style.opacity = target
      initialized.current = true
      setMounted(!open)
      return
    }

    if (initialized.current && !openChanged && !enabledChanged) {
      return
    }

    const from = String(computedOpacity(element))
    const canAnimate = initialized.current && typeof element.animate === 'function'

    animation.current?.cancel()
    animation.current = null

    if (!canAnimate) {
      element.style.opacity = target
      initialized.current = true
      setMounted(!open)
      return
    }

    const next = element.animate([{ opacity: from }, { opacity: target }], {
      duration: open ? PORTAL_DISCLOSURE_MOTION.countOutMs : PORTAL_DISCLOSURE_MOTION.countInMs,
      easing: 'ease-in-out',
      fill: 'forwards'
    })

    animation.current = next
    next.finished
      .then(() => {
        if (animation.current !== next) {
          return
        }

        element.style.opacity = target
        next.cancel()
        animation.current = null

        if (open) {
          setMounted(false)
        }
      })
      .catch(() => {})
    initialized.current = true
  }, [enabled, open, reduced])

  useLayoutEffect(
    () => () => {
      animation.current?.cancel()
      animation.current = null
    },
    []
  )

  return { mounted, ref }
}

export function settleOutline(rect: SVGRectElement, visible: boolean) {
  rect.style.opacity = visible ? '.60' : '0'
  rect.style.strokeDashoffset = visible ? '0' : '1'
  rect.closest('[data-slot="agent-heading"]')?.toggleAttribute('data-outline-visible', visible)
}

/** Draw the agent's SVG outline while the device and the agent are open. Collapsing only the chats
 *  keeps the outline visible; hiding the device fades it out without tracing the stroke backwards. */
export function useAgentOutline(open: boolean, deviceOpen: boolean): RefObject<SVGRectElement | null> {
  const ref = useRef<SVGRectElement>(null)
  const reduced = useReducedMotion()
  const animation = useRef<Animation | null>(null)
  const shown = useRef(false)
  const initialized = useRef(false)
  const previousOpen = useRef(open)
  const previousDeviceOpen = useRef(deviceOpen)

  useLayoutEffect(() => {
    const rect = ref.current

    if (!rect) {
      return
    }

    const cancel = () => {
      animation.current?.cancel()
      animation.current = null
    }
    const openChanged = open !== previousOpen.current
    const deviceChanged = deviceOpen !== previousDeviceOpen.current

    previousOpen.current = open
    previousDeviceOpen.current = deviceOpen

    if (!initialized.current) {
      initialized.current = true
      cancel()
      settleOutline(rect, open && deviceOpen)
      shown.current = open && deviceOpen
      return
    }

    if (reduced) {
      cancel()
      const keep = deviceOpen && (open || shown.current)

      settleOutline(rect, keep)
      shown.current = keep
      return
    }

    if (!openChanged && !deviceChanged) {
      return
    }

    if (typeof rect.animate !== 'function') {
      cancel()
      const keep = deviceOpen && (open || shown.current)

      settleOutline(rect, keep)
      shown.current = keep
      return
    }

    if (!deviceOpen) {
      const opacity = getComputedStyle(rect).opacity
      const offset = getComputedStyle(rect).strokeDashoffset

      if (!shown.current && computedOpacity(rect) <= 0.001) {
        cancel()
        settleOutline(rect, false)
        shown.current = false
        return
      }

      cancel()
      shown.current = true
      const next = rect.animate(outlineFadeKeyframes(opacity, offset), {
        duration: PORTAL_DISCLOSURE_MOTION.outlineDeviceHideMs,
        easing: OUTLINE_FADE_EASE,
        fill: 'forwards'
      })

      animation.current = next
      next.finished
        .then(() => {
          if (animation.current !== next) {
            return
          }

          settleOutline(rect, false)
          shown.current = false
          next.cancel()
          animation.current = null
        })
        .catch(() => {})
      return
    }

    if (!open) {
      cancel()
      const keep = shown.current || computedOpacity(rect) > 0.001

      settleOutline(rect, keep)
      shown.current = keep
      return
    }

    const opacity = computedOpacity(rect)
    const offset = getComputedStyle(rect).strokeDashoffset || '1'
    const plan = outlineDrawPlan(opacity, offset, shown.current)

    cancel()
    shown.current = true
    rect.closest('[data-slot="agent-heading"]')?.toggleAttribute('data-outline-visible', true)
    const next = rect.animate(plan.keyframes, {
      duration: plan.duration,
      easing: 'linear',
      fill: 'forwards'
    })

    animation.current = next
    next.finished
      .then(() => {
        if (animation.current !== next) {
          return
        }

        settleOutline(rect, true)
        shown.current = true
        next.cancel()
        animation.current = null
      })
      .catch(() => {})
  }, [deviceOpen, open, reduced])

  useLayoutEffect(
    () => () => {
      animation.current?.cancel()
      animation.current = null
    },
    []
  )

  return ref
}

export function expandRowKeyframes(fromOpacity: string, fromTransform: string): Keyframe[] {
  return [
    { opacity: fromOpacity, transform: fromTransform },
    { opacity: '1', transform: 'translateY(0px)' }
  ]
}

export function collapseRowKeyframes(fromOpacity: string, fromTransform: string): Keyframe[] {
  return [
    { opacity: fromOpacity, transform: fromTransform },
    { opacity: '0', transform: 'translateY(-5px)' }
  ]
}

export { COLLAPSE_EASE, COLLAPSE_ROW_EASE, EXPAND_HEIGHT_EASE, EXPAND_ROW_EASE, OUTLINE_FADE_EASE }
