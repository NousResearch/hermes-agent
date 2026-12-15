import type { WebContents } from 'electron'

import { isPreviewGuestSession } from './preview-guest-throttle'

/**
 * A preview guest's temporary CSS viewport (`drive_preview action=viewport`).
 *
 * Sizing the `<webview>` element does not move the guest page's layout
 * viewport reliably, so the size is applied where Chromium owns it: a device
 * metrics override on the guest's own WebContents (the DevTools device-mode
 * mechanism). Media queries, the layout viewport and `devicePixelRatio` then
 * answer the requested numbers, and clearing the override hands the page back
 * to the pane's size (`disableDeviceEmulation` leaves the guest stuck at the
 * emulated size). Only the window embedding the guest may set or clear it.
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

// Guests whose debugger this module attached, so a reset never detaches a
// session something else owns.
const owned = new WeakSet<WebContents>()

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

// One change at a time per guest: a restore followed at once by a new size
// (the renderer re-leasing) must not interleave its detach with the attach.
const pending = new WeakMap<WebContents, Promise<unknown>>()

/** Emulate `size` on `guest`, or drop the emulation (`null`). */
export function setPreviewGuestViewport(
  owner: WebContents,
  guest: undefined | WebContents,
  size: null | PreviewGuestViewport
): Promise<void> {
  if (
    !guest ||
    guest.isDestroyed() ||
    guest.getType() !== 'webview' ||
    guest.hostWebContents !== owner ||
    !isPreviewGuestSession(guest.session)
  ) {
    return Promise.reject(new Error('Preview guest does not belong to this window'))
  }

  const next = (pending.get(guest) ?? Promise.resolve()).catch(() => {}).then(() => apply(guest, size))
  pending.set(guest, next)

  return next
}

async function apply(guest: WebContents, size: null | PreviewGuestViewport): Promise<void> {
  if (guest.isDestroyed()) {
    return
  }

  const { debugger: cdp } = guest

  if (!size) {
    if (owned.has(guest) && cdp.isAttached()) {
      await cdp.sendCommand('Emulation.clearDeviceMetricsOverride')
      cdp.detach()
    }

    owned.delete(guest)

    return
  }

  if (!cdp.isAttached()) {
    cdp.attach('1.3')
    owned.add(guest)
  } else if (!owned.has(guest)) {
    throw new Error('The preview page is being debugged elsewhere; close its developer tools and retry.')
  }

  const { height, scale, width } = size

  await cdp.sendCommand('Emulation.setDeviceMetricsOverride', {
    deviceScaleFactor: scale ?? 0,
    height,
    mobile: width < MOBILE_BELOW,
    screenHeight: height,
    screenWidth: width,
    width
  })
}
