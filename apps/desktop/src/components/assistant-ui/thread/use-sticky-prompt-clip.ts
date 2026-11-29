import { type ReactNode, type RefObject, useLayoutEffect, useRef } from 'react'

import { browserUiScale } from '@/lib/browser-zoom'

const GROUP = '[data-slot="aui_message-group"]'
const PROMPT = '[data-slot="aui_user-message-root"]'
// Registered as a non-inherited <length> in styles.css. That registration is
// load-bearing: this is written once per scroll frame onto elements that are
// whole turns, and an unregistered property forces Blink to restyle every
// descendant on each write. See the @property block there before changing it.
const CLIP = '--sticky-prompt-clip'
// Where a pinned prompt at rest ends, measured from the viewport's top, while it covers anything.
// It is written on `edgeRef`'s element, a still box beside the viewport, so a skin can soften the
// clip's edge there (thread/redesign.css) without touching what scrolls. Softening the covered
// turns themselves means a mask that changes on every scroll frame and redraws each one whole.
// Registered like CLIP, for the same reason.
const EDGE = '--sticky-prompt-edge'

// For scrollTop writes after layout, whose scroll event re-clips only next frame.
export const STICKY_PROMPT_CLIP_REMEASURE_EVENT = 'hermes:sticky-prompt-clip-remeasure'

interface StickyPromptClipOptions {
  contentRef: RefObject<HTMLElement | null>
  edgeRef?: RefObject<HTMLElement | null>
  scrollRef: RefObject<HTMLElement | null>
  paneVisible: boolean
  rows: ReactNode
}

/** Clip covered content instead of painting a solid rectangle over the glass. */
export function useStickyPromptClip({ contentRef, edgeRef, scrollRef, paneVisible, rows }: StickyPromptClipOptions) {
  const controller = useRef<ReturnType<typeof observeStickyPromptClip> | null>(null)

  useLayoutEffect(() => {
    const viewport = scrollRef.current
    const content = contentRef.current
    const previous = controller.current

    if (!paneVisible || previous?.viewport !== viewport || previous?.content !== content) {
      previous?.dispose()
      controller.current = null
    }

    if (paneVisible && viewport && content) {
      controller.current ??= observeStickyPromptClip(viewport, content, edgeRef?.current ?? null)
      // Reconcile before paint without tearing down surviving clips when a
      // stream appends a message or the history window changes its rows.
      controller.current.reconcile()
    }
  }, [contentRef, edgeRef, scrollRef, paneVisible, rows])

  useLayoutEffect(
    () => () => {
      controller.current?.dispose()
      controller.current = null
    },
    []
  )
}

// Agent deliveries and process notes share the prompt's slot and top inset, but are not sticky.
function stickyPrompt(group: HTMLElement) {
  const prompt = group.querySelector<HTMLElement>(PROMPT)

  return prompt && getComputedStyle(prompt).position === 'sticky' ? prompt : null
}

function observeStickyPromptClip(viewport: HTMLElement, content: HTMLElement, edge: HTMLElement | null) {
  const observed = new Set<HTMLElement>()
  const visible = new Set<HTMLElement>()
  const clipped = new Set<HTMLElement>()
  let frame = 0

  const measure = () => {
    frame = 0
    // Boxes are measured in screen pixels; CSS lengths (a prompt's `top`, the clips written below)
    // are not, under the web app's own UI scale. One factor converts between them.
    const scale = browserUiScale()
    const viewportTop = viewport.getBoundingClientRect().top
    const next = new Map<HTMLElement, number>()
    let activePrompt: HTMLElement | null = null
    let exclusionBottom = viewportTop
    let atRest = false

    for (const group of visible) {
      // Read only intersecting groups: measuring a skipped turn's descendants
      // would defeat content-visibility and wake the entire transcript.
      const prompt = stickyPrompt(group)

      if (!prompt) {
        continue
      }

      const promptRect = prompt.getBoundingClientRect()
      const stickyTop = (Number.parseFloat(getComputedStyle(prompt).top) || 0) * scale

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

    if (activePrompt) {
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
    }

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
      const value = `${inset / scale}px`

      if (element.style.getPropertyValue(CLIP) !== value) {
        element.style.setProperty(CLIP, value)
        element.setAttribute('data-sticky-prompt-clip', '')
      }

      clipped.add(element)
    }

    // Only a prompt at rest has an edge: one being pushed out by the next turn moves every frame.
    // The last position stays written when the edge goes, so the skin can fade it out in place.
    if (edge && next.size && atRest) {
      const value = `${Math.round((exclusionBottom - viewportTop) / scale)}px`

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
      frame = requestAnimationFrame(measure)
    }
  }

  // Measure in the delivery, before paint: a resize can clamp scrollTop. Clip
  // writes change no observed size, so this cannot loop.
  const sizes = new ResizeObserver(measure)

  const intersections = new IntersectionObserver(
    entries => {
      for (const entry of entries) {
        const group = entry.target as HTMLElement

        if (entry.isIntersecting) {
          visible.add(group)
          sizes.observe(group)
        } else {
          visible.delete(group)
          sizes.unobserve(group)
        }
      }

      schedule()
    },
    { root: viewport }
  )

  const reconcile = () => {
    const groups = new Set(content.querySelectorAll<HTMLElement>(GROUP))
    const viewportRect = viewport.getBoundingClientRect()

    for (const group of observed) {
      if (!groups.has(group)) {
        intersections.unobserve(group)
        sizes.unobserve(group)
        observed.delete(group)
        visible.delete(group)
      }
    }

    for (const group of groups) {
      if (!observed.has(group)) {
        intersections.observe(group)
        observed.add(group)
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
    measure()
  }

  sizes.observe(viewport)
  sizes.observe(content)
  viewport.addEventListener('scroll', schedule, { passive: true })
  viewport.addEventListener(STICKY_PROMPT_CLIP_REMEASURE_EVENT, measure)

  const dispose = () => {
    intersections.disconnect()
    sizes.disconnect()
    viewport.removeEventListener('scroll', schedule)
    viewport.removeEventListener(STICKY_PROMPT_CLIP_REMEASURE_EVENT, measure)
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
