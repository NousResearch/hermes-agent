import { type ReactNode, type RefObject, useEffect, useRef } from 'react'

import { COMPOSER_HEIGHT_VAR } from '@/app/chat/surface-vars'
import { sashDragging, subscribePaneLayoutFrame } from '@/components/pane-shell/geometry'
import { browserUiScale, onBrowserZoomSettled } from '@/lib/browser-zoom'
import { usePromptPinActive } from '@/store/prompt-pin'

import { requestScrollFrame, subscribeScrollFrame } from './scroll-frame-scheduler'
import { SESSION_SWITCHING_ATTRIBUTE } from './session-switching'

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
      rawTop = prompt.style.top
        ? Number.parseFloat(prompt.style.top) || 0
        : Number.parseFloat(getComputedStyle(prompt).top) || 0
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
      // Reconcile before paint without tearing down surviving clips when a
      // stream appends a message or the history window changes its rows.
      // While a session-switch mask hides the viewport (set just above in
      // ThreadMessageList's restore layout effect), reading geometry here would
      // force a synchronous style/layout flush on the entire masked subtree;
      // defer to the next animation frame so clips land before reveal.
      if (viewport.closest(`[data-chat-surface][${SESSION_SWITCHING_ATTRIBUTE}]`)) {
        controller.current.scheduleReconcile()
      } else {
        controller.current.reconcile()
      }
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

interface ClipPlan {
  clips: Map<HTMLElement, number>
  edgeTop: number
  artworkX: number
  artworkY: number
  stageOffsetX: number
  stageOffsetY: number
  showEdge: boolean
}

function observeStickyPromptClip(viewport: HTMLElement, content: HTMLElement, edge: HTMLElement | null) {
  const observed = new Set<HTMLElement>()
  const visible = new Set<HTMLElement>()
  const pendingIntersectionTargets = new Set<HTMLElement>()
  const clipped = new Set<HTMLElement>()
  const stickyTopCache = new WeakMap<HTMLElement, number>()
  const promptCache = new WeakMap<HTMLElement, HTMLElement | null>()
  const knownGroupRects = new Map<HTMLElement, DOMRectReadOnly>()
  const shell = viewport.closest<HTMLElement>('[data-contrib-shell]')
  const group = viewport.closest<HTMLElement>('[data-tree-group]')
  let pending: ClipPlan | null = null
  let lastArtworkX: number | undefined
  let lastArtworkY: number | undefined
  let lastStageOffsetX: number | undefined
  let lastStageOffsetY: number | undefined
  let frozenGlassBaseX: number | undefined
  let frozenGlassBaseY: number | undefined
  let shellLeft = 0
  let shellTop = 0
  let groupLeft = 0
  let groupTop = 0
  let shellOriginDirty = true
  // Whether anything changed since the last measure. `reconcile` measures before
  // paint and clears it, so the queued frame cannot re-measure the same commit.
  let stale = true
  let needsReconcile = false
  const isSidebarGlass = () =>
    document.documentElement.matches("[data-hermes-glass][data-hermes-glass-scope='sidebar']")
  /** Read every box this frame clips, converting screen pixels to CSS lengths. */
  const readClipPlan = (viewportRect: DOMRect): ClipPlan => {
    // Boxes are measured in screen pixels; CSS lengths (a prompt's `top`, the clips written below)
    // are not, under the web app's own UI scale. One factor converts between them.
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

    const clips = new Map<HTMLElement, number>()

    for (const [element, inset] of next) {
      clips.set(element, inset / scale)
    }

    const edgeTop = Math.round((exclusionBottom - viewportTop) / scale)
    const offsets = readArtworkOffsets(viewportRect, viewportTop, edgeTop, scale)

    return { clips, edgeTop, ...offsets, showEdge }
  }

  function readArtworkOffsets(viewportRect: DOMRect, viewportTop: number, edgeTop: number, scale: number) {
    const draggingSash = sashDragging()

    if (shellOriginDirty) {
      const shellRect = shell?.getBoundingClientRect()
      shellLeft = shellRect ? shellRect.left : 0
      shellTop = shellRect ? shellRect.top : 0
    }

    // Refresh the enclosing group's live rect on layout changes and during sash drags so moving
    // the pane and viewport together keeps stageOffsetX/Y invariant against a frozen Glass origin.
    if (shellOriginDirty || draggingSash) {
      const groupRect = group?.getBoundingClientRect()
      groupLeft = groupRect ? groupRect.left : viewportRect.left
      groupTop = groupRect ? groupRect.top : viewportTop
      shellOriginDirty = false
    }

    const stageOffsetX = (viewportRect.left - groupLeft) / scale
    const stageOffsetY = (viewportTop - groupTop) / scale + edgeTop

    if (!isSidebarGlass()) {
      frozenGlassBaseX = undefined
      frozenGlassBaseY = undefined

      return {
        artworkX: (viewportRect.left - shellLeft) / scale,
        artworkY: (viewportTop - shellTop) / scale + edgeTop,
        stageOffsetX,
        stageOffsetY
      }
    }

    // Sidebar-scope Glass paints the panel from its published --artwork-origin-x/y (geometry.ts),
    // which stays aligned across global-rail resizes and freezes during sash drags. Derive the
    // edge from that panel origin plus its live local offset so multiline prompt rewraps stay
    // aligned even while the panel origin is frozen.
    const groupOriginX = group ? Number.parseFloat(group.style.getPropertyValue('--artwork-origin-x')) : Number.NaN
    const groupOriginY = group ? Number.parseFloat(group.style.getPropertyValue('--artwork-origin-y')) : Number.NaN

    if (Number.isFinite(groupOriginX) && Number.isFinite(groupOriginY)) {
      return {
        artworkX: groupOriginX + stageOffsetX,
        artworkY: groupOriginY + stageOffsetY,
        stageOffsetX,
        stageOffsetY
      }
    }

    const baseX = viewportRect.left / scale
    const baseY = viewportTop / scale
    if (!draggingSash || frozenGlassBaseX === undefined || frozenGlassBaseY === undefined) {
      frozenGlassBaseX = baseX
      frozenGlassBaseY = baseY
    }

    return { artworkX: frozenGlassBaseX, artworkY: frozenGlassBaseY + edgeTop, stageOffsetX, stageOffsetY }
  }

  /** Apply a measured plan. Clipping changes no layout, scroll position, or React state; only
   *  covered siblings get a style update. */
  const writeClipPlan = ({ clips, edgeTop, artworkX, artworkY, stageOffsetX, stageOffsetY, showEdge }: ClipPlan) => {
    for (const element of clipped) {
      if (!clips.has(element)) {
        element.style.removeProperty(CLIP)
        element.removeAttribute('data-sticky-prompt-clip')
      }
    }

    clipped.clear()

    for (const [element, inset] of clips) {
      const value = String(inset)

      if (element.style.getPropertyValue(CLIP) !== value) {
        element.style.setProperty(CLIP, value)
        element.setAttribute('data-sticky-prompt-clip', '')
      }

      clipped.add(element)
    }

    // Only a prompt at rest has an edge: one being pushed out by the next turn moves every frame.
    // The last position stays written when the edge goes, so the skin can fade it out in place.
    if (edge && showEdge) {
      const value = String(edgeTop)

      if (edge.style.getPropertyValue(EDGE) !== value) {
        edge.style.setProperty(EDGE, value)
      }

      if (lastArtworkX !== artworkX) {
        edge.style.setProperty('--artwork-origin-x', `${artworkX}px`)
        lastArtworkX = artworkX
      }

      if (lastArtworkY !== artworkY) {
        edge.style.setProperty('--artwork-origin-y', `${artworkY}px`)
        lastArtworkY = artworkY
      }

      if (lastStageOffsetX !== stageOffsetX) {
        edge.style.setProperty('--artwork-stage-offset-x', `${stageOffsetX}px`)
        lastStageOffsetX = stageOffsetX
      }

      if (lastStageOffsetY !== stageOffsetY) {
        edge.style.setProperty('--artwork-stage-offset-y', `${stageOffsetY}px`)
        lastStageOffsetY = stageOffsetY
      }

      edge.setAttribute('data-sticky-prompt-edge', '')
    } else {
      edge?.removeAttribute('data-sticky-prompt-edge')
    }
  }

  const syncGroups = (
    viewportRect: DOMRect,
    readRect: (element: HTMLElement) => DOMRect = element => element.getBoundingClientRect()
  ) => {
    const groups = new Set(content.querySelectorAll<HTMLElement>(GROUP))

    for (const group of observed) {
      if (!groups.has(group)) {
        intersections.unobserve(group)
        sizes.unobserve(group)
        observed.delete(group)
        visible.delete(group)
        knownGroupRects.delete(group)
      }
    }

    for (const group of groups) {
      if (!observed.has(group)) {
        intersections.observe(group)
        observed.add(group)
      }

      // A row commit can rehome a turn before IO delivers. Measure only outer
      // boxes here; never force layout inside content-visibility's skipped rows.
      const rect = readRect(group)
      knownGroupRects.set(group, rect)

      if (rect.bottom > viewportRect.top && rect.top < viewportRect.bottom) {
        visible.add(group)
        sizes.observe(group)
      } else {
        visible.delete(group)
        sizes.unobserve(group)
      }
    }
  }

  const refreshVisibleGroupRects = (readRect: (element: HTMLElement) => DOMRect) => {
    for (const group of visible) {
      knownGroupRects.set(group, readRect(group))
    }
  }

  // Read then write, before paint, in the same frame as the transcript's other
  // box readers: the mask this writes can never force a second layout there.
  const unsubscribeFrame = subscribeScrollFrame(viewport, {
    read: geometry => {
      const entries = intersections.takeRecords?.() ?? []

      if (entries.length > 0) {
        for (const entry of entries) {
          pendingIntersectionTargets.add(entry.target as HTMLElement)
        }

        stale = true
      }

      if (needsReconcile) {
        needsReconcile = false
        pendingIntersectionTargets.clear()
        syncGroups(geometry.rect, geometry.readRect)
        stale = true
      } else if (pendingIntersectionTargets.size > 0) {
        refreshIntersectionTargets(geometry.rect, geometry.readRect)
        refreshVisibleGroupRects(geometry.readRect)
        stale = true
      } else {
        refreshVisibleGroupRects(geometry.readRect)
      }

      if (stale) {
        pending = readClipPlan(geometry.rect)
      }
    },
    write: () => {
      const measured = pending
      pending = null
      stale = false

      if (measured) {
        writeClipPlan(measured)
      }
    }
  })

  const measure = () => {
    stale = false
    pending = null
    writeClipPlan(readClipPlan(viewport.getBoundingClientRect()))
  }

  const schedule = () => {
    stale = true
    requestScrollFrame(viewport)
  }

  const reconcile = () => {
    needsReconcile = false
    intersections.takeRecords?.()
    pendingIntersectionTargets.clear()
    syncGroups(viewport.getBoundingClientRect())
    measure()
  }

  const scheduleReconcile = () => {
    needsReconcile = true
    requestScrollFrame(viewport)
  }

  const scheduleWithShellOrigin = () => {
    shellOriginDirty = true
    schedule()
  }

  const sizes = new ResizeObserver(entries => {
    if (entries.length === 0 || entries.some(entry => entry.target === viewport)) {
      shellOriginDirty = true
    }

    schedule()
  })

  const refreshIntersectionTargets = (viewportRect: DOMRect, readRect: (element: HTMLElement) => DOMRect) => {
    for (const group of pendingIntersectionTargets) {
      pendingIntersectionTargets.delete(group)

      if (!observed.has(group)) {
        continue
      }

      const rect = readRect(group)
      knownGroupRects.set(group, rect)

      if (rect.bottom > viewportRect.top && rect.top < viewportRect.bottom) {
        visible.add(group)
        sizes.observe(group)
      } else {
        visible.delete(group)
        sizes.unobserve(group)
        knownGroupRects.delete(group)
      }
    }
  }

  const intersections = new IntersectionObserver(
    entries => {
      for (const entry of entries) {
        pendingIntersectionTargets.add(entry.target as HTMLElement)
      }

      schedule()
    },
    { root: viewport }
  )

  sizes.observe(viewport)
  sizes.observe(content)
  viewport.addEventListener('scroll', schedule, { passive: true })
  window.addEventListener('resize', scheduleWithShellOrigin)
  window.visualViewport?.addEventListener('resize', scheduleWithShellOrigin)
  window.visualViewport?.addEventListener('scroll', scheduleWithShellOrigin)
  const glassObserver = new MutationObserver(scheduleWithShellOrigin)
  glassObserver.observe(document.documentElement, {
    attributeFilter: ['data-hermes-glass', 'data-hermes-glass-scope'],
    attributes: true
  })
  const paneLayout = subscribePaneLayoutFrame(scheduleWithShellOrigin)
  const unsubscribeZoom = onBrowserZoomSettled(scheduleWithShellOrigin)

  const dispose = () => {
    intersections.disconnect()
    sizes.disconnect()
    glassObserver.disconnect()
    viewport.removeEventListener('scroll', schedule)
    window.removeEventListener('resize', scheduleWithShellOrigin)
    window.visualViewport?.removeEventListener('resize', scheduleWithShellOrigin)
    window.visualViewport?.removeEventListener('scroll', scheduleWithShellOrigin)
    paneLayout.dispose()
    unsubscribeZoom()
    unsubscribeFrame()
    for (const element of clipped) {
      element.style.removeProperty(CLIP)
      element.removeAttribute('data-sticky-prompt-clip')
    }

    edge?.style.removeProperty(EDGE)
    edge?.style.removeProperty('--artwork-origin-x')
    edge?.style.removeProperty('--artwork-origin-y')
    edge?.style.removeProperty('--artwork-stage-offset-x')
    edge?.style.removeProperty('--artwork-stage-offset-y')
    edge?.removeAttribute('data-sticky-prompt-edge')
  }

  return { viewport, content, reconcile, scheduleReconcile, dispose }
}
