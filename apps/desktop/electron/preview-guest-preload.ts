// Logic half of the preview pane's guest preload. The wiring half lives in
// `preview-guest-preload-entry.ts` (the bundled preload itself); this split
// keeps the handoff rules unit-testable in a plain Node environment.
//
// Mirrored by `PREVIEW_EXTERNAL_CHANNEL` in src/lib/preview-external.ts — the
// renderer tsconfig cannot import from electron/.
export const GUEST_EXTERNAL_CHANNEL = 'preview-open-external'

export interface GuestPressEvent {
  button?: number
  composedPath(): unknown[]
  isTrusted?: boolean
  type: string
}

/**
 * Tell the main process which frame a real press landed in, and which link it was on. The message
 * names no frame: main reads that off the sender (preview-guest-gesture.ts). Window capture, so it
 * goes out before the page's own handlers can ask for a window.
 */
export function installGuestPressReport(host: {
  addEventListener(type: string, listener: (event: GuestPressEvent) => void, capture: boolean): void
  report(kind: string, link?: string): void
}): void {
  for (const type of ['pointerdown', 'keydown', 'click', 'auxclick']) {
    host.addEventListener(
      type,
      event => {
        if (event.isTrusted !== true || (event.button ?? 0) > 1) {
          return
        }

        const link = event.composedPath().find(node => (node as { localName?: string }).localName === 'a')
        host.report(event.type, (link as undefined | { href?: string })?.href)
      },
      true
    )
  }
}

interface GuestEventTarget {
  closest(selector: string): { href: string } | null
}

export interface GuestClickEvent {
  button?: number
  ctrlKey?: boolean
  defaultPrevented?: boolean
  isTrusted?: boolean
  metaKey?: boolean
  preventDefault?: () => void
  shiftKey?: boolean
  target?: unknown
}

export interface GuestHandoffHost {
  addEventListener(type: 'click', listener: (event: GuestClickEvent) => void, capture?: boolean): void
  sendToHost(channel: string, ...args: unknown[]): void
  /** Use up the press this click came from. False when the page already opened something with it. */
  spendPress(): boolean
}

/**
 * Send a Ctrl/Cmd+Shift-clicked link to the host, for the system browser. Chromium reports that
 * click to the main process as a plain new tab, so preview-guest-popups.ts cannot tell the user
 * asked to leave; every other click is decided there. `host` is injected so tests can drive the
 * rules without Electron or a DOM.
 *
 * `isTrusted` keeps this out of the gesture-less forced-navigation class (GHSA-9f4c-93c8-jc8g):
 * page script can `dispatchEvent` a click but cannot forge it.
 */
export function installGuestExternalHandoff(host: GuestHandoffHost): void {
  // Bubble phase: a page that handles the click itself keeps it.
  host.addEventListener('click', event => {
    const native = event.shiftKey === true && (event.ctrlKey === true || event.metaKey === true)

    if (event.isTrusted !== true || (event.button ?? 0) !== 0 || !native || event.defaultPrevented) {
      return
    }

    const target = event.target as GuestEventTarget | null

    // `anchor.href` is the browser-resolved absolute URL, so relative addresses arrive fully
    // qualified for the host's scheme admission check.
    const href = typeof target?.closest === 'function' ? target.closest('a[href]')?.href : undefined

    if (typeof href !== 'string' || !/^https?:/i.test(href)) {
      return
    }

    event.preventDefault?.()

    if (host.spendPress()) {
      host.sendToHost(GUEST_EXTERNAL_CHANNEL, href)
    }
  })
}
