import { type ReactNode, type RefObject, useEffect, useRef } from 'react'

import { COMPOSER_HEIGHT_VAR } from '@/app/chat/surface-vars'
import { browserUiScale } from '@/lib/browser-zoom'
import { hasNativeIntersectionObserver } from '@/lib/native-observer'
import { usePromptPinActive } from '@/store/prompt-pin'

const GROUP = '[data-slot="aui_message-group"]'
const PROMPT = '[data-slot="aui_user-message-root"]'
// Registered as a non-inherited <number> (CSS px) in styles.css. That
// registration is load-bearing: this is written once per scroll frame onto
// elements that are whole turns, and an unregistered property forces Blink to
// restyle every descendant on each write; <number> avoids Gecko double-zooming
// a registered <length> under root CSS zoom. See the @property block there.
const CLIP = '--sticky-prompt-clip'
// Where a pinned prompt at rest ends, measured from the viewport's top, while it covers anything.
// It is written on `edgeRef`'s element, a still box beside the viewport, so a skin can soften the
// clip's edge there (thread/redesign.css) without touching what scrolls. Softening the covered
// turns themselves means a mask that changes on every scroll frame and redraws each one whole.
// Registered like CLIP, for the same reason.
const EDGE = '--sticky-prompt-edge'
// Below 9rem of unobscured transcript between the pinned prompt and the docked
// composer, suppress the fade curtain so it never blacks out the narrow live strip.
const MIN_EDGE_VISIBLE_PX = 144

function findActivePrompt(
  visible: ReadonlySet<HTMLElement>,
  viewportTop: number,
  scale: number,
  stickyTopCache: WeakMap<HTMLElement, number>,
  promptCache: WeakMap<HTMLElement, HTMLElement | null>,
  knownGroupRects?: ReadonlyMap<HTMLElement, DOMRectReadOnly>
) {
  let activePrompt: HTMLElement | null = null
  let exclusionBottom = viewportTop
  let atRest = false

  for (const group of visible) {
    // When IntersectionObserver already computed each group's rect, skip groups
    // whose top is well below the sticky band — a prompt inside them cannot be
    // stuck at viewportTop + stickyTop, avoiding per-prompt getBoundingClientRect().
    const groupRect = knownGroupRects?.get(group)

    if (groupRect && groupRect.top > viewportTop + 128 * scale) {
      continue
    }

    // Read only intersecting groups: measuring a skipped turn's descendants
    // would defeat content-visibility and wake the entire transcript.
    let prompt = promptCache.get(group)

    if (prompt === undefined || (prompt !== null && !prompt.isConnected)) {
      prompt = group.querySelector<HTMLElement>(PROMPT)
      promptCache.set(group, prompt)
    }

    if (!prompt) {
      continue
    }

    const promptRect = prompt.getBoundingClientRect()
    let rawTop = stickyTopCache.get(prompt)
    if (rawTop === undefined) {
      rawTop = prompt.style.top ? Number.parseFloat(prompt.style.top) || 0 : Number.parseFloat(getComputedStyle(prompt).top) || 0
      stickyTopCache.set(prompt, rawTop)
    }
    const stickyTop = rawTop * scale

    if (promptRect.top > viewportTop + stickyTop + 1 || promptRect.bottom <= viewportTop) {
      continue
    }

    // During the handoff, the later prompt supersedes the one being pushed
    // out. Its exclusion region also covers preceding turns in the top gap.
    if (!activePrompt || activePrompt.compareDocumentPosition(prompt) & Node.DOCUMENT_POSITION_FOLLOWING) {
      activePrompt = prompt
      exclusionBottom = promptRect.bottom
      atRest = promptRect.top >= viewportTop + stickyTop - 1
    }
  }

  return { activePrompt, atRest, exclusionBottom }
}

function collectClippedElements(
  visible: ReadonlySet<HTMLElement>,
  activePrompt: HTMLElement,
  exclusionBottom: number,
  scale: number
) {
  const next = new Map<HTMLElement, number>()
  let hasStraddlingClip = false
  const margin = 0.5 * scale

  // Follow only the ancestor path to the active prompt. Other groups can
  // be clipped whole, including old prompts and standalone assistant rows.
  const collect = (element: HTMLElement) => {
    if (element === activePrompt) {
      return
    }

    if (element.contains(activePrompt)) {
      for (const child of element.children) {
        if (child instanceof HTMLElement) {
          collect(child)
        }
      }

      return
    }

    const rect = element.getBoundingClientRect()

    if (rect.height > 0 && rect.top < exclusionBottom) {
      next.set(element, Math.min(rect.height, exclusionBottom - rect.top))

      // Activate the edge fade only when a clipped element genuinely straddles
      // exclusionBottom — never when earlier turns sit wholly hidden above it.
      if (exclusionBottom - rect.top > margin && rect.bottom > exclusionBottom + margin) {
        hasStraddlingClip = true
      }
    }
  }

  for (const group of visible) {
    // Keep the IO target itself unmasked; clipping it would change its
    // intersection and oscillate between hiding and revealing the group.
    for (const child of group.children) {
      if (child instanceof HTMLElement) {
        collect(child)
      }
    }
  }

  return { hasStraddlingClip, next }
}

function availableHeightBelowEdge(
  viewport: HTMLElement,
  viewportRect: DOMRectReadOnly,
  exclusionBottom: number,
  scale: number
): number {
  const surface = viewport.closest<HTMLElement>('[data-chat-surface]')
  const composerHeight = surface ? Number.parseFloat(surface.style.getPropertyValue(COMPOSER_HEIGHT_VAR)) || 0 : 0
  let visibleBottom = viewportRect.bottom

  if (surface && composerHeight > 0) {
    const surfaceRect = surface.getBoundingClientRect()
    const dockTop = (surfaceRect.height > 0 ? surfaceRect.bottom : viewportRect.bottom) - composerHeight * scale

    visibleBottom = Math.min(viewportRect.bottom, dockTop)
  }

  return (visibleBottom - exclusionBottom) / scale
}

interface StickyPromptClipOptions {
  contentRef: RefObject<HTMLElement | null>
  edgeRef?: RefObject<HTMLElement | null>
  scrollRef: RefObject<HTMLElement | null>
  paneVisible: boolean
  rows: ReactNode
}

/** Clip covered content instead of painting a solid rectangle over the glass. Unpinned prompts
 *  (store/prompt-pin.ts) sit in flow and cover nothing, so then the clip stands down and drops the
 *  clips and edge it wrote. */
export function useStickyPromptClip({ contentRef, edgeRef, scrollRef, paneVisible, rows }: StickyPromptClipOptions) {
  const controller = useRef<ReturnType<typeof observeStickyPromptClip> | null>(null)
  const active = usePromptPinActive() && paneVisible

  // Run in useEffect (post-paint, when Blink layout is already clean) instead
  // of useLayoutEffect so reconcile() never forces a synchronous full-transcript
  // reflow during a session or tab switch.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- DOM observer controller lifecycle, not an atom mirror
  useEffect(() => {
    const viewport = scrollRef.current
    const content = contentRef.current
    const previous = controller.current

    if (!active || previous?.viewport !== viewport || previous?.content !== content) {
      previous?.dispose()
      controller.current = null
    }

    if (active && viewport && content) {
      controller.current ??= observeStickyPromptClip(viewport, content, edgeRef?.current ?? null)
      // Reconcile without tearing down surviving clips when a stream appends
      // a message or the history window changes its rows.
      controller.current.reconcile()
    }
  }, [contentRef, edgeRef, scrollRef, active, rows])

  useEffect(
    () => () => {
      controller.current?.dispose()
      controller.current = null
    },
    []
  )
}

function observeStickyPromptClip(viewport: HTMLElement, content: HTMLElement, edge: HTMLElement | null) {
  const observed = new Set<HTMLElement>()
  const visible = new Set<HTMLElement>()
  const clipped = new Set<HTMLElement>()
  const stickyTopCache = new WeakMap<HTMLElement, number>()
  const promptCache = new WeakMap<HTMLElement, HTMLElement | null>()
  let frame = 0

  const measure = (knownViewportRect?: DOMRectReadOnly, knownGroupRects?: ReadonlyMap<HTMLElement, DOMRectReadOnly>) => {
    frame = 0

    if (visible.size === 0 && clipped.size === 0 && !edge?.hasAttribute('data-sticky-prompt-edge')) {
      return
    }
    // Boxes are measured in screen pixels; CSS lengths (a prompt's `top`, the clips written below)
    // are not, under the web app's own UI scale. One factor converts between them.
    const viewportRect =
      knownViewportRect && knownViewportRect.width > 0 && knownViewportRect.height > 0
        ? knownViewportRect
        : viewport.getBoundingClientRect()
    const scale = browserUiScale(viewport, viewportRect)
    const viewportTop = viewportRect.top
    const { activePrompt, atRest, exclusionBottom } = findActivePrompt(
      visible,
      viewportTop,
      scale,
      stickyTopCache,
      promptCache,
      knownGroupRects
    )
    const { hasStraddlingClip, next } = activePrompt
      ? collectClippedElements(visible, activePrompt, exclusionBottom, scale)
      : { hasStraddlingClip: false, next: new Map<HTMLElement, number>() }

    const showEdge =
      Boolean(edge) &&
      hasStraddlingClip &&
      atRest &&
      availableHeightBelowEdge(viewport, viewportRect, exclusionBottom, scale) >= MIN_EDGE_VISIBLE_PX

    // All geometry reads precede writes. Clipping changes no layout, scroll
    // position, or React state; only covered siblings get a style update.
    for (const element of clipped) {
      if (!next.has(element)) {
        element.style.removeProperty(CLIP)
        element.removeAttribute('data-sticky-prompt-clip')
      }
    }

    clipped.clear()

    for (const [element, inset] of next) {
      const value = String(inset / scale)

      if (element.style.getPropertyValue(CLIP) !== value) {
        element.style.setProperty(CLIP, value)
        element.setAttribute('data-sticky-prompt-clip', '')
      }

      clipped.add(element)
    }

    // Only a prompt at rest has an edge: one being pushed out by the next turn moves every frame.
    // The last position stays written when the edge goes, so the skin can fade it out in place.
    if (edge && showEdge) {
      const value = String(Math.round((exclusionBottom - viewportTop) / scale))

      if (edge.style.getPropertyValue(EDGE) !== value) {
        edge.style.setProperty(EDGE, value)
      }

      edge.setAttribute('data-sticky-prompt-edge', '')
    } else {
      edge?.removeAttribute('data-sticky-prompt-edge')
    }
  }

  const schedule = () => {
    if (!frame) {
      frame = requestAnimationFrame(() => measure())
    }
  }

  const sizes = new ResizeObserver(
    hasNativeIntersectionObserver()
      ? () => {
          if (frame) {
            cancelAnimationFrame(frame)
            frame = 0
          }

          measure()
        }
      : schedule
  )

  const intersections = new IntersectionObserver(
    entries => {
      let rootBounds: DOMRectReadOnly | undefined
      const groupRects = new Map<HTMLElement, DOMRectReadOnly>()

      for (const entry of entries) {
        const group = entry.target as HTMLElement

        if (!rootBounds && entry.rootBounds) {
          rootBounds = entry.rootBounds
        }

        if (entry.isIntersecting) {
          visible.add(group)
          sizes.observe(group)
          groupRects.set(group, entry.boundingClientRect)
        } else {
          visible.delete(group)
          sizes.unobserve(group)
        }
      }

      // Native IntersectionObserver callbacks run right after Blink's natural
      // layout pass (layout is clean and `rootBounds` is already computed), so
      // measuring inline avoids deferring into a dirty rAF frame before layout.
      if (hasNativeIntersectionObserver()) {
        if (frame) {
          cancelAnimationFrame(frame)
          frame = 0
        }

        measure(rootBounds, groupRects)
      } else {
        schedule()
      }
    },
    { root: viewport }
  )

  const reconcile = () => {
    const groups = new Set(content.querySelectorAll<HTMLElement>(GROUP))

    for (const group of observed) {
      if (!groups.has(group)) {
        intersections.unobserve(group)
        sizes.unobserve(group)
        observed.delete(group)
        visible.delete(group)
      }
    }

    // Native IntersectionObserver delivers initial intersecting entries right
    // after Blink's natural layout pass with zero forced synchronous reflow.
    // Only fall back to synchronous getBoundingClientRect() scanning under
    // non-native test stubs that never auto-deliver initial entries.
    if (hasNativeIntersectionObserver()) {
      let added = false

      for (const group of groups) {
        if (!observed.has(group)) {
          intersections.observe(group)
          observed.add(group)
          added = true
        }
      }

      if (!added && (visible.size > 0 || clipped.size > 0)) {
        schedule()
      }

      return
    }

    const viewportRect = viewport.getBoundingClientRect()
    const hasViewportBox = viewportRect.height > 0

    for (const group of groups) {
      if (!observed.has(group)) {
        intersections.observe(group)
        observed.add(group)
      }

      if (!hasViewportBox) {
        visible.delete(group)
        sizes.unobserve(group)
        continue
      }

      // A row commit can rehome a turn before IO delivers. Measure only outer
      // boxes here; never force layout inside content-visibility's skipped rows.
      const rect = group.getBoundingClientRect()

      if (rect.bottom > viewportRect.top && rect.top < viewportRect.bottom) {
        visible.add(group)
        sizes.observe(group)
      } else {
        visible.delete(group)
        sizes.unobserve(group)
      }
    }

    cancelAnimationFrame(frame)
    if (hasViewportBox) {
      measure(viewportRect)
    }
  }

  sizes.observe(viewport)
  sizes.observe(content)
  viewport.addEventListener('scroll', schedule, { passive: true })
  const unsubscribeZoom = window.hermesDesktop?.zoom?.onChanged?.(schedule)

  const dispose = () => {
    intersections.disconnect()
    sizes.disconnect()
    viewport.removeEventListener('scroll', schedule)
    unsubscribeZoom?.()
    cancelAnimationFrame(frame)

    for (const element of clipped) {
      element.style.removeProperty(CLIP)
      element.removeAttribute('data-sticky-prompt-clip')
    }

    edge?.style.removeProperty(EDGE)
    edge?.removeAttribute('data-sticky-prompt-edge')
  }

  return { viewport, content, reconcile, dispose }
}
