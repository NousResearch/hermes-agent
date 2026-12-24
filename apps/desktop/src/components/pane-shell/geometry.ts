/**
 * Pane geometry — AABB INTERSECTION → WINDOW-CONTROL AWARENESS. The window
 * controls (macOS traffic lights top-left; the Windows/Linux/WSLg renderer-drawn
 * cluster top-right) are a rectangle in viewport pixels. Any region whose rect
 * intersects it must reserve that space and expose a drag strip. One
 * `intersect()` call replaces per-layout inset special cases.
 *
 * Also publishes the WORKSPACE zone's edges as CSS vars (see
 * publishWorkspaceGeometry) — chrome that aligns to the main pane (titlebar
 * title et al) consumes `var(--workspace-left/right)` in plain CSS instead of
 * threading rects through React.
 */

import { type RefObject, useLayoutEffect, useState, useSyncExternalStore } from 'react'

import { $layoutTree } from '@/components/pane-shell/tree/store'
import { onThemeRepaint } from '@/hooks/use-theme-epoch'
import { browserUiScale, onBrowserZoomSettled } from '@/lib/browser-zoom'
import { $paneStates } from '@/store/panes'
import { $connection } from '@/store/session'
import { $portalShell } from '@/store/shell-variant'

// ---------------------------------------------------------------------------
// Rects
// ---------------------------------------------------------------------------

export interface Rect {
  x: number
  y: number
  width: number
  height: number
}

/** AABB intersection. Returns null when the rects don't overlap. */
export function intersect(a: Rect, b: Rect): Rect | null {
  const x = Math.max(a.x, b.x)
  const y = Math.max(a.y, b.y)
  const right = Math.min(a.x + a.width, b.x + b.width)
  const bottom = Math.min(a.y + a.height, b.y + b.height)

  if (right <= x || bottom <= y) {
    return null
  }

  return { x, y, width: right - x, height: bottom - y }
}

// ---------------------------------------------------------------------------
// Native window controls rect
// ---------------------------------------------------------------------------

/** Height of the band the native controls live in. */
const CONTROLS_BAND_HEIGHT = 34
/** Width of the macOS traffic-light cluster measured from the buttons' x. */
const MACOS_LIGHTS_WIDTH = 58
const MACOS_FALLBACK_BUTTON_X = 12

interface ConnectionLike {
  windowButtonPosition?: { x: number; y: number } | null
  nativeChrome?: { start: number; top: number; end: number } | null
  nativeOverlayWidth?: number | null
  isFullscreen?: boolean | null
  customWindowControls?: boolean | null
}

/**
 * Whether min/max/close are a renderer-DRAWN cluster (Windows/Linux/WSLg) rather
 * than native traffic lights. The cluster's stage is a real DOM surface with its
 * own hit targets, so no layout may paint a `-webkit-app-region: drag` strip over
 * its rectangle: Electron hit-tests window-drag regions before the page and the
 * buttons would swallow no hover or press at all.
 */
export function windowControlsAreCustom(connection: ConnectionLike | null): boolean {
  if (connection?.customWindowControls != null) {
    return connection.customWindowControls
  }

  return typeof window !== 'undefined' && window.hermesDesktop?.windowControls?.custom === true
}

/**
 * The overlap rect to paint as a window-drag strip, or null when min/max/close are renderer-drawn:
 * that cluster is a live DOM target, and a drag region over its rect would swallow every hover and
 * press before the page sees them (Windows/Linux/WSLg). macOS traffic lights stay native, so the
 * strip remains for their overlap.
 */
export function windowControlsDragOverlap(overlap: Rect | null): Rect | null {
  return overlap && !windowControlsAreCustom($connection.get()) ? overlap : null
}

/**
 * The native window-control rectangle in viewport pixels, or null when there
 * is nothing to dodge (fullscreen, plain browser, secondary windows with
 * hidden controls).
 */
export function windowControlsRect(connection: ConnectionLike | null, viewportWidth: number): Rect | null {
  const inElectron = typeof window !== 'undefined' && 'hermesDesktop' in window

  if (!inElectron) {
    return null
  }

  if (connection?.isFullscreen) {
    return null
  }

  const chrome = connection?.nativeChrome

  if (chrome) {
    if (chrome.end > 0) {
      return { x: viewportWidth - chrome.end, y: 0, width: chrome.end, height: chrome.top || CONTROLS_BAND_HEIGHT }
    }

    if (chrome.start > 0) {
      return { x: 0, y: 0, width: chrome.start, height: chrome.top || CONTROLS_BAND_HEIGHT }
    }

    return null
  }

  // Windows / Linux / WSLg fallback when nativeChrome is absent (older main/tests): the
  // renderer-drawn cluster owns the top-right corner.
  const overlayWidth = connection?.nativeOverlayWidth ?? 0

  if (overlayWidth > 0) {
    return { x: viewportWidth - overlayWidth, y: 0, width: overlayWidth, height: CONTROLS_BAND_HEIGHT }
  }
  // macOS: traffic lights on the top-left. windowButtonPosition === null means
  // the platform has no left-side controls at all (Windows/Linux w/o overlay).
  const pos = connection?.windowButtonPosition

  if (pos === null) {
    return null
  }

  const isMac = typeof navigator !== 'undefined' && /mac/i.test(navigator.platform)

  if (!pos && !isMac) {
    return null
  }

  const x = pos?.x ?? MACOS_FALLBACK_BUTTON_X

  return { x: 0, y: 0, width: x + MACOS_LIGHTS_WIDTH, height: CONTROLS_BAND_HEIGHT }
}

// ---------------------------------------------------------------------------
// Live hook
// ---------------------------------------------------------------------------

let cachedRect: Rect | null = null
let cachedKey = ''

function rectKey(r: Rect | null) {
  return r ? `${r.x},${r.y},${r.width},${r.height}` : ''
}

function readControlsRect(): Rect | null {
  const next = windowControlsRect($connection.get(), typeof window === 'undefined' ? 0 : window.innerWidth)
  const key = rectKey(next)

  // Referentially stable snapshot for useSyncExternalStore.
  if (key !== cachedKey) {
    cachedKey = key
    cachedRect = next
  }

  return cachedRect
}

function subscribeControlsRect(cb: () => void) {
  const unsubConnection = $connection.subscribe(() => cb())
  window.addEventListener('resize', cb)

  return () => {
    unsubConnection()
    window.removeEventListener('resize', cb)
  }
}

/** Reactive native window-controls rect (connection + viewport aware). */
export function useWindowControlsRect(): Rect | null {
  return useSyncExternalStore(subscribeControlsRect, readControlsRect, () => null)
}

// ---------------------------------------------------------------------------
// Per-element overlap
// ---------------------------------------------------------------------------

function sameRect(a: Rect | null, b: Rect | null) {
  if (a === b) {
    return true
  }

  if (!a || !b) {
    return false
  }

  return a.x === b.x && a.y === b.y && a.width === b.width && a.height === b.height
}

// ---------------------------------------------------------------------------
// Workspace-edge CSS vars
// ---------------------------------------------------------------------------

// --- Sash-drag deferral ------------------------------------------------------
// The tree sash sets this for the duration of a resize gesture (pointerdown to
// pointerup). While set, `publishWorkspaceGeometry` skips its :root custom
// property writes: each one invalidates computed style for the whole document,
// and the sash's ResizeObserver fires per frame. Measured live (LoAF, real
// session): drag frames of ~68ms with style+layout=67ms and no script ≥5ms;
// suppressing the writes recovered 14fps → 51fps. The vars only align titlebar
// chrome — republishing once on release is visually identical.
let sashDragDepth = 0
let onSashDragEnd: null | (() => void) = null

export function beginSashDrag() {
  sashDragDepth += 1
}

export function endSashDrag() {
  sashDragDepth = Math.max(0, sashDragDepth - 1)

  if (sashDragDepth === 0) {
    onSashDragEnd?.()
  }
}

const sashDragging = () => sashDragDepth > 0

/** The chat sidebar's pane (contrib/controller.tsx `sessionsPane`). */
const CHAT_SIDEBAR_PANE = 'sessions'

/**
 * Publish the workspace zone's viewport edges as root CSS vars:
 *   --workspace-left  : px from the viewport's left to the main zone
 *   --workspace-right : px from the main zone's right to the viewport's right
 *
 * Measured once per relevant change (zone resize via ResizeObserver, layout
 * mutations via $layoutTree, window resize) and consumed in plain CSS — the
 * measured-var idiom (--composer-measured-height), not per-component JS
 * geometry. Call once from the tree root; returns the disposer.
 */
/** True when the engine anchors `.portal-session-tab-cluster` and `.hermes-toast-region`
 *  directly to `--portal-workspace`, so writing `--workspace-left/right` onto `:root`
 *  (which invalidates style for the entire document on every pane toggle/resize) is unnecessary. */
function supportsWorkspaceAnchor(): boolean {
  return (
    typeof CSS !== 'undefined' &&
    typeof CSS.supports === 'function' &&
    CSS.supports('right', 'anchor(--a right, 0px)') &&
    CSS.supports('width', 'anchor-size(--a width, 0px)')
  )
}

const CUSTOM_CSS_ID = 'hermes-desktop-custom-css'
const WORKSPACE_EDGE_VAR_RE = /--workspace-(?:left|right)\b/

function customSkinReadsWorkspaceEdges(): boolean {
  return WORKSPACE_EDGE_VAR_RE.test(document.getElementById(CUSTOM_CSS_ID)?.textContent ?? '')
}

export function publishWorkspaceGeometry(): () => void {
  const root = document.documentElement
  const anchored = supportsWorkspaceAnchor()
  let publishingEdges = false
  let el: HTMLElement | null = null
  let lastLeft = NaN
  let lastRight = NaN
  let ro: ResizeObserver | null = null
  let unsubTree: () => void = () => {}
  let unsubZoom: () => void = () => {}

  const measure = () => {
    // DEFER during a sash drag (see beginSashDrag above) — republished once on
    // release via the onSashDragEnd hook registered below.
    if (!publishingEdges || sashDragging()) {
      return
    }

    const next = document.querySelector<HTMLElement>('[data-session-anchor="workspace"]')

    if (next !== el) {
      if (el) {
        ro?.unobserve(el)
      }

      el = next

      if (el) {
        ro?.observe(el)
      }
    }

    if (!el) {
      return
    }

    const r = el.getBoundingClientRect()
    const scale = browserUiScale(el, r)
    const left = Math.round(r.left / scale)
    const right = Math.round((window.innerWidth - r.right) / scale)

    // Skip unchanged writes: a sash drag fires the RO every frame, and each
    // :root custom-property set dirties style for everything that reads them.
    if (left !== lastLeft) {
      lastLeft = left
      root.style.setProperty('--workspace-left', `${left}px`)
    }

    if (right !== lastRight) {
      lastRight = right
      root.style.setProperty('--workspace-right', `${right}px`)
    }
  }

  // The chat sidebar's width, as --portal-sidebar-width: the redesign's page panels (Agents,
  // Schedules, Settings) take exactly this width, so the panel edge, its divider and the stage's
  // content edge never move between destinations. Unset (the CSS default) until the user sizes the
  // sidebar; kept while it is collapsed or off screen, so the panels keep the width it last had.
  let lastSidebar: number | undefined

  const publishSidebarWidth = () => {
    const width = $paneStates.get()[CHAT_SIDEBAR_PANE]?.widthOverride

    // Only the redesign reads it; classic leaves <html> style (and its theme-epoch watchers) alone.
    if (!$portalShell.get() || sashDragging() || width === lastSidebar) {
      return
    }

    lastSidebar = width

    if (typeof width === 'number') {
      root.style.setProperty('--portal-sidebar-width', `${width}px`)
    } else {
      root.style.removeProperty('--portal-sidebar-width')
    }
  }

  // Tree mutations move zones without resizing them (⌘\ flip) — re-measure a
  // frame later, after the DOM committed. RO covers width changes (sash drags,
  // side collapses); window resize covers the rest.
  const setPublishingEdges = (enabled: boolean) => {
    if (enabled === publishingEdges) {
      return
    }

    publishingEdges = enabled

    if (enabled) {
      ro = new ResizeObserver(() => measure())
      unsubTree = $layoutTree.listen(() => requestAnimationFrame(measure))
      unsubZoom = onBrowserZoomSettled(measure)
      window.addEventListener('resize', measure)
      measure()
    } else {
      window.removeEventListener('resize', measure)
      ro?.disconnect()
      ro = null
      el = null
      unsubTree()
      unsubTree = () => {}
      unsubZoom()
      unsubZoom = () => {}
      lastLeft = NaN
      lastRight = NaN
      root.style.removeProperty('--workspace-left')
      root.style.removeProperty('--workspace-right')
    }
  }

  const syncEdgePublishing = () => setPublishingEdges(!anchored || customSkinReadsWorkspaceEdges())
  const unsubPanes = $paneStates.subscribe(publishSidebarWidth)
  const unsubShell = $portalShell.listen(publishSidebarWidth)
  const unsubTheme = anchored ? onThemeRepaint(syncEdgePublishing) : () => {}
  // Drag released → publish the final geometry the deferral above skipped.
  onSashDragEnd = () =>
    requestAnimationFrame(() => {
      measure()
      publishSidebarWidth()
    })

  syncEdgePublishing()

  return () => {
    unsubTheme()
    unsubPanes()
    unsubShell()
    onSashDragEnd = null
    setPublishingEdges(false)
    root.style.removeProperty('--portal-sidebar-width')
  }
}

/**
 * Intersects an element's live viewport rect with the native window-controls
 * rect. Returns the overlap in ELEMENT-LOCAL coordinates (null when clear), so
 * the consumer can reserve the space and paint a drag strip without knowing
 * anything about platform, fullscreen state, or layout position.
 */
export function useWindowControlsOverlap(ref: RefObject<HTMLElement | null>, enabled = true): Rect | null {
  const controls = useWindowControlsRect()
  const [overlap, setOverlap] = useState<Rect | null>(null)

  useLayoutEffect(() => {
    const el = ref.current

    if (!enabled || !controls || !el) {
      setOverlap(null)

      return
    }

    const update = () => {
      const r = el.getBoundingClientRect()
      const hit = intersect(controls, { x: r.x, y: r.y, width: r.width, height: r.height })
      const local = hit ? { x: hit.x - r.x, y: hit.y - r.y, width: hit.width, height: hit.height } : null

      setOverlap(prev => (sameRect(prev, local) ? prev : local))
    }

    update()

    // Size changes fire the observer; cross-window moves fire `resize`. A pane
    // shifted only by a sibling's resize re-measures on its own grid reflow
    // (its track width changes), so this covers the shell's real cases.
    const ro = new ResizeObserver(update)
    ro.observe(el)
    window.addEventListener('resize', update)

    return () => {
      ro.disconnect()
      window.removeEventListener('resize', update)
    }
  }, [controls, enabled, ref])

  return overlap
}
