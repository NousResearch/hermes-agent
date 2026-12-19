import { hasNativeResizeObserver } from './native-observer'
import { readKey, writeKey } from './storage'

type ZoomState = { level: number; percent: number }

const storedUiScale = () => Number(document.documentElement.style.getPropertyValue('--browser-ui-scale')) || 1
let nonUnitZoomSeen = false

/** The zoom the element's measured box carries, or 0 when it has no layout box to compare. The
 *  layout box (offsetWidth/Height) is whole pixels, so the ratio is only exact to within a pixel
 *  of it: when the stored scale explains the box that closely, the stored scale is the answer. */
function measuredZoom(element: Element, box?: DOMRectReadOnly): number {
  if (!(element instanceof HTMLElement)) {
    return 0
  }

  const { height, width } = box ?? element.getBoundingClientRect()
  const wide = element.offsetWidth >= element.offsetHeight
  const [measured, layout] = wide ? [width, element.offsetWidth] : [height, element.offsetHeight]

  if (!layout || !Number.isFinite(measured)) {
    return 0
  }

  const stored = storedUiScale()

  return Math.abs(measured / stored - layout) < 1 ? stored : measured / layout
}

/**
 * The web app's own UI scale as a factor (1 when there is none: 100%, or a native window, whose
 * zoom is the browser's). Under it a measured box is in screen pixels and a CSS length is not, so
 * a length written from a measurement is divided by this first.
 *
 * An element's own `currentCSSZoom` answers first. Without it (WebKit), the factor is checked
 * against the element: WebKit can still hand back the previous zoom's box in the same task that
 * set the new one, and only a factor taken from that same box converts it. A caller converting a
 * box it already measured passes it as `box`.
 */
export const browserUiScale = (element?: Element | null, box?: DOMRectReadOnly): number => {
  const stored = storedUiScale()
  const rootZoom = typeof document === 'undefined' ? '' : document.documentElement.style.zoom

  if (stored !== 1 || (rootZoom !== '' && rootZoom !== '1')) {
    nonUnitZoomSeen = true
  } else if (!nonUnitZoomSeen && hasNativeResizeObserver()) {
    // At 100% scale (all native Electron windows and unzoomed Webapp tabs),
    // no CSS zoom is active anywhere in the document; returning 1 directly
    // avoids reading `element.currentCSSZoom`, which forces a synchronous
    // Blink UpdateStyleAndLayoutTree on every measurement call.
    return 1
  }

  const zoom = element && 'currentCSSZoom' in element ? (element as { currentCSSZoom?: number }).currentCSSZoom : 0

  if (Number.isFinite(zoom) && zoom && zoom > 0) {
    return zoom
  }

  const measured = element ? measuredZoom(element, box) : 0

  return measured > 0 ? measured : stored
}

export interface LayoutRect {
  bottom: number
  height: number
  left: number
  right: number
  top: number
  width: number
}

/** Convert a measured `DOMRectReadOnly` (screen pixels) into layout CSS pixels under `scale`. */
export function toLayoutRect(rect: DOMRectReadOnly, scale: number): LayoutRect {
  if (scale === 1) {
    return {
      bottom: rect.bottom,
      height: rect.height,
      left: rect.left,
      right: rect.right,
      top: rect.top,
      width: rect.width
    }
  }

  return {
    bottom: rect.bottom / scale,
    height: rect.height / scale,
    left: rect.left / scale,
    right: rect.right / scale,
    top: rect.top / scale,
    width: rect.width / scale
  }
}

/** `element.getBoundingClientRect()` converted to layout CSS pixels for `position: fixed` styling. */
export function layoutRect(element: Element): LayoutRect {
  const box = element.getBoundingClientRect()

  return toLayoutRect(box, browserUiScale(element, box))
}

/** Visual viewport dimensions (`window.innerWidth/Height` or `documentElement.clientWidth/Height`)
 *  converted into layout CSS pixels for fixed-position clamping under Webapp CSS zoom. */
export function layoutViewport(
  viewport: { height: number; width: number } = { height: window.innerHeight, width: window.innerWidth },
  element?: Element | null
): { height: number; width: number } {
  const scale = browserUiScale(element)

  return scale === 1 ? viewport : { height: viewport.height / scale, width: viewport.width / scale }
}

/** Subscribe to live Webapp UI-scale changes. Runs `callback` immediately and again across two
 *  animation frames because Blink can lag `getBoundingClientRect()` inside CSS `container`
 *  subtrees for up to two frames after `documentElement.style.zoom` changes. */
export function onBrowserZoomSettled(callback: () => void): () => void {
  let raf1 = 0
  let raf2 = 0

  const cancel = () => {
    if (raf1) {
      window.cancelAnimationFrame(raf1)
      raf1 = 0
    }

    if (raf2) {
      window.cancelAnimationFrame(raf2)
      raf2 = 0
    }
  }

  const unsubscribe = window.hermesDesktop?.zoom?.onChanged?.(() => {
    cancel()
    callback()
    raf1 = window.requestAnimationFrame(() => {
      raf1 = 0
      callback()
      raf2 = window.requestAnimationFrame(() => {
        raf2 = 0
        callback()
      })
    })
  })

  return () => {
    cancel()
    unsubscribe?.()
  }
}

/** App scale is independent of browser zoom and monitor pixel density. */
export function createBrowserZoom(basePath: string): NonNullable<Window['hermesDesktop']['zoom']> {
  const storageKey = `hermes:browser:ui-scale:${basePath || '/'}`
  const listeners = new Set<(state: ZoomState) => void>()
  let percent = 100

  const normalize = (value: number) =>
    Number.isFinite(value) && value > 0 ? Math.round(Math.min(200, Math.max(50, value))) : 100

  const state = (): ZoomState => ({ level: Math.log(percent / 100) / Math.log(1.2), percent })

  const apply = (value: number) => {
    percent = normalize(value)
    document.documentElement.style.zoom = String(percent / 100)
    document.documentElement.style.setProperty('--browser-ui-scale', String(percent / 100))
  }

  // Private browsing can deny storage; the current tab can still scale.
  apply(Number(readKey(storageKey)) || 100)

  const setPercent = (value: number) => {
    apply(value)
    // Keep the applied value even when persistence is unavailable.
    writeKey(storageKey, String(percent))
    listeners.forEach(callback => callback(state()))
    // Layout consumers such as terminal fit need to remeasure at the new scale.
    window.dispatchEvent(new Event('resize'))
  }

  return {
    get: async () => state(),
    factor: () => percent / 100,
    onChanged: callback => {
      listeners.add(callback)

      return () => {
        listeners.delete(callback)
      }
    },
    setPercent
  }
}
