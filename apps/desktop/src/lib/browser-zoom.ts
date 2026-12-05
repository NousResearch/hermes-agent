import { readKey, writeKey } from './storage'

type ZoomState = { level: number; percent: number }

const storedUiScale = () => Number(document.documentElement.style.getPropertyValue('--browser-ui-scale')) || 1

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
  const zoom = element && 'currentCSSZoom' in element ? (element as { currentCSSZoom?: number }).currentCSSZoom : 0

  if (Number.isFinite(zoom) && zoom && zoom > 0) {
    return zoom
  }

  const measured = element ? measuredZoom(element, box) : 0

  return measured > 0 ? measured : storedUiScale()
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
