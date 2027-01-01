// Logic half of the preview pane's guest preload. The wiring half lives in
// `preview-guest-preload-entry.ts` (the bundled preload itself); this split
// keeps the handoff rules unit-testable in a plain Node environment.
//
// Mirrored by `PREVIEW_EXTERNAL_CHANNEL` in src/lib/preview-external.ts — the
// renderer tsconfig cannot import from electron/.
import type { PressKind } from './preview-guest-gesture'

export const GUEST_EXTERNAL_CHANNEL = 'preview-open-external'

export interface GuestPressEvent {
  button?: number
  composedPath(): unknown[]
  isTrusted?: boolean
  pointerType?: string
  timeStamp: number
  type: string
}

/** The address of the link an event landed on, through shadow roots; an SVG link keeps its own as an object. */
function linkOf(event: { composedPath(): unknown[] }): string | undefined {
  const link = event.composedPath().find(node => (node as { localName?: string }).localName === 'a') as
    | undefined
    | { baseURI: string; href?: string | { animVal: string } }

  const href = link?.href

  return typeof href === 'object' ? URL.parse(href.animVal, link!.baseURI)?.href : href
}

const PUSHED_INPUTS = new Set(['button', 'checkbox', 'color', 'file', 'image', 'radio', 'range', 'reset', 'submit'])

/** Whether an event landed where the user types or picks a value. */
function isInField(event: { composedPath(): unknown[] }): boolean {
  return (event.composedPath() as { isContentEditable?: boolean; localName?: string; type?: string }[]).some(
    ({ isContentEditable, localName, type }) =>
      isContentEditable === true ||
      localName === 'textarea' ||
      localName === 'select' ||
      (localName === 'input' && !PUSHED_INPUTS.has(type ?? ''))
  )
}

/**
 * Tell the main process which frame a real press landed in, when, and which link it was on. The
 * message names no frame: main reads that off the sender (preview-guest-gesture.ts). Window capture,
 * so it goes out before the page's own handlers can ask for a window.
 */
export function installGuestPressReport(host: {
  addEventListener(type: string, listener: (event: GuestPressEvent) => void, capture: boolean): void
  report(kind: PressKind, at: number, link: string | undefined, isTyping: boolean): void
}): void {
  for (const type of ['pointerdown', 'keydown', 'click']) {
    host.addEventListener(
      type,
      event => {
        const touch = event.pointerType === 'touch'

        // A finger going down may still be a scroll; its tap is the click.
        if (
          event.isTrusted !== true ||
          (event.button ?? 0) > 1 ||
          (type !== 'keydown' && touch !== (type === 'click'))
        ) {
          return
        }

        // On today's clock: a page's `timeOrigin` is wrong once the machine has slept.
        const at = Date.now() - (performance.now() - event.timeStamp)
        host.report(type === 'keydown' ? 'key' : touch ? 'touch' : 'mouse', at, linkOf(event), isInField(event))
      },
      true
    )
  }
}

export interface GuestClickEvent {
  button?: number
  composedPath(): unknown[]
  ctrlKey?: boolean
  defaultPrevented?: boolean
  isTrusted?: boolean
  metaKey?: boolean
  preventDefault?: () => void
  shiftKey?: boolean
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

    const href = linkOf(event)

    if (!href || !/^https?:/i.test(href)) {
      return
    }

    event.preventDefault?.()

    if (host.spendPress()) {
      host.sendToHost(GUEST_EXTERNAL_CHANNEL, href)
    }
  })
}
