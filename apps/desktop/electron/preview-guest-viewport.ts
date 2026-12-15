import type { WebContents } from 'electron'

import { isPreviewGuestSession } from './preview-guest-throttle'

/**
 * A preview guest's temporary CSS viewport (`drive_preview action=viewport`).
 *
 * Sizing the `<webview>` element does not move the guest page's layout
 * viewport reliably, so the size is applied where Chromium owns it: device
 * emulation on the guest's own WebContents. Media queries, `innerWidth` and
 * `devicePixelRatio` then answer the requested numbers. Only the window
 * embedding the guest may set or clear it.
 */

export interface PreviewGuestViewport {
  height: number
  /** Device pixel ratio to emulate; absent = the monitor's own. */
  scale?: number
  width: number
}

const LIMITS = { height: [240, 2160], scale: [1, 4], width: [240, 3840] } as const
// Phone/tablet widths lay out as a mobile viewport (meta viewport honoured);
// wider sizes stay desktop so a 1440 check is a desktop page.
const MOBILE_BELOW = 1024

const within = (value: unknown, [min, max]: readonly [number, number]) =>
  typeof value === 'number' && Number.isFinite(value) && value >= min && value <= max

export function parsePreviewGuestViewport(size: unknown): null | PreviewGuestViewport {
  if (size === null) {
    return null
  }

  const { height, scale, width } = (size ?? {}) as Partial<PreviewGuestViewport>

  if (!within(width, LIMITS.width) || !within(height, LIMITS.height)) {
    throw new Error('Invalid preview viewport size')
  }

  if (scale !== undefined && !within(scale, LIMITS.scale)) {
    throw new Error('Invalid preview viewport scale')
  }

  return { height: Math.round(height!), scale, width: Math.round(width!) }
}

/** Emulate `size` on `guest`, or drop the emulation (`null`). */
export function setPreviewGuestViewport(
  owner: WebContents,
  guest: undefined | WebContents,
  size: null | PreviewGuestViewport
): void {
  if (
    !guest ||
    guest.isDestroyed() ||
    guest.getType() !== 'webview' ||
    guest.hostWebContents !== owner ||
    !isPreviewGuestSession(guest.session)
  ) {
    throw new Error('Preview guest does not belong to this window')
  }

  if (!size) {
    guest.disableDeviceEmulation()

    return
  }

  const { height, scale, width } = size

  guest.enableDeviceEmulation({
    deviceScaleFactor: scale ?? 0,
    scale: 1,
    screenPosition: width < MOBILE_BELOW ? 'mobile' : 'desktop',
    screenSize: { height, width },
    viewPosition: { x: 0, y: 0 },
    viewSize: { height, width }
  })
}
