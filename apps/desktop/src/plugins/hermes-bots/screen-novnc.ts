/**
 * What the Screen adjusts inside noVNC (core/rfb.js, core/util/cursor.js and core/util/events.js, pinned in
 * pnpm-lock.yaml) beyond its public options. screen-novnc.test.ts checks these internals against the noVNC the app
 * ships.
 *
 * - The size its resize requests ask for. noVNC's resizeSession asks for `_screenSize()`, the view in CSS pixels,
 *   which also sizes its scaling; `overrideRemoteResize` changes the size for its resize requests only. Fit
 *   resolution asks for a desktop of the view's shape at the desktop's own size, as Selkies does, rather than one
 *   desktop pixel per CSS pixel (`fitSizer`).
 * - On a touch device noVNC draws the remote cursor as a canvas of its own on the page's body (`_cursor._canvas`:
 *   fixed, z-index 65535). `touchCursor` finds it, and keeps noVNC's detach working once the Screen moves it.
 * - While a mouse button is down, noVNC covers the page with a capture element on the body
 *   (`#noVNC_mouse_capture_elem`). `skipCaptureProxyMenus` marks it as the Screen's own for context menus.
 */

export type Size = { h: number; w: number }

/** `1920x1080` as a size; null for anything else. */
export function parseSize(geometry: null | string | undefined): null | Size {
  const match = /^(\d+)x(\d+)$/.exec(geometry?.trim() ?? '')
  const size = match ? { h: Number(match[2]), w: Number(match[1]) } : null

  return size && size.w > 0 && size.h > 0 ? size : null
}

/** Desktop pixels per CSS pixel for Fit resolution: the view scaled until one side reaches the desktop's own size,
 *  but never more pixels than the device shows. */
export function fitScale(view: Size, own: Size, pixelRatio: number): number {
  return Math.min(own.w / view.w, own.h / view.h, Math.max(1, pixelRatio))
}

/** The view at `scale` desktop pixels per CSS pixel, within the desktop's own size. */
function scaledSize(view: Size, scale: number, own: Size): Size {
  return {
    h: Math.max(1, Math.min(own.h, Math.round(view.h * scale))),
    w: Math.max(1, Math.min(own.w, Math.round(view.w * scale)))
  }
}

/** The desktop size Fit resolution asks for, given the view (CSS pixels), the desktop's own size and the device
 *  pixel ratio. It is the view's shape, scaled until one side reaches the desktop's own size, which is what Selkies
 *  arrives at on a phone (rdmini's 1920x1080 gives a 412x812 view 548x1080). Windows and text then keep about the
 *  size they have at the desktop's own resolution. At one desktop pixel per CSS pixel they come out half as large
 *  again on a phone, with room for little. It never asks for more pixels than the device shows, nor for more than
 *  the desktop's own size; without that size it asks for the view itself. */
export function fitDesktopSize(view: Size, own: null | Size, pixelRatio: number): Size {
  if (!own || view.w <= 0 || view.h <= 0) {
    return { h: Math.floor(view.h), w: Math.floor(view.w) }
  }

  return scaledSize(view, fitScale(view, own, pixelRatio), own)
}

type ResizeInternals = { _requestRemoteResize?: () => void; _screenSize?: () => Size }

const hasOwn = (target: object, key: string) => Object.prototype.hasOwnProperty.call(target, key)

/** The desktop size for a view (CSS pixels). */
export type Sizer = (view: Size) => Size

/** Fit resolution: `fitDesktopSize` of the view. While `typing` (the phone keyboard is up, and the view is only
 *  shorter for it) the scale from before stays: windows and text keep their size and the desktop takes the shorter
 *  view's shape, rather than turning wide with everything a third of the size. */
export function fitSizer(own: null | Size, pixelRatio: () => number, typing: () => boolean = () => false): Sizer {
  let scale: null | number = null

  return view => {
    if (!own || view.w <= 0 || view.h <= 0) {
      return fitDesktopSize(view, own, pixelRatio())
    }

    if (scale === null || !typing()) {
      scale = fitScale(view, own, pixelRatio())
    }

    return scaledSize(view, scale, own)
  }
}

/** Make noVNC's resize requests (resizeSession) ask for `sizeFor(view)` instead of the view itself. Its scaling still
 *  fits whatever size the desktop takes into the view, and noVNC asks only when the size differs from the desktop's.
 *  Returns the undo. A noVNC without these internals keeps asking for the view: one desktop pixel per CSS pixel. */
export function overrideRemoteResize(client: object, sizeFor: Sizer): () => void {
  const rfb = client as ResizeInternals
  const request = rfb._requestRemoteResize
  const screenSize = rfb._screenSize

  if (
    typeof request !== 'function' ||
    typeof screenSize !== 'function' ||
    hasOwn(rfb, '_requestRemoteResize') ||
    hasOwn(rfb, '_screenSize')
  ) {
    return () => {}
  }

  // noVNC re-arms a throttled request with `this._requestRemoteResize.bind(this)`: that is this wrapper too.
  rfb._requestRemoteResize = () => {
    rfb._screenSize = () => sizeFor(screenSize.call(rfb))

    try {
      request.call(rfb)
    } finally {
      delete rfb._screenSize
    }
  }

  return () => {
    delete rfb._requestRemoteResize
  }
}

type CursorInternals = { _cursor?: { _canvas?: unknown; detach?: () => void } }

const detachKept = new WeakSet<object>()

/** noVNC's touch cursor canvas for this client, or null where noVNC lets the browser draw the cursor (no touch
 *  input). noVNC's detach removes the canvas from the body and throws for one that is elsewhere, so once found,
 *  detach first puts a canvas the Screen moved (into the pane, in full screen) back on the body. */
export function touchCursor(client: object): HTMLCanvasElement | null {
  const cursor = (client as CursorInternals)._cursor
  const canvas = cursor?._canvas

  if (!cursor || !(canvas instanceof HTMLCanvasElement) || canvas.style.position !== 'fixed') {
    return null
  }

  const detach = cursor.detach

  if (typeof detach === 'function' && !detachKept.has(cursor)) {
    detachKept.add(cursor)
    cursor.detach = function detachFromBody(this: unknown) {
      const body = canvas.ownerDocument.body

      if (canvas.isConnected && canvas.parentNode !== body) {
        body.append(canvas)
      }

      detach.call(this)
    }
  }

  return canvas
}

const CAPTURE_PROXY_ID = 'noVNC_mouse_capture_elem'
const CONTEXT_MENU_SKIP = 'data-context-menu-skip'

/** While a mouse button is down on the screen, noVNC covers the page with a capture element on the body, which
 *  forwards the pointer to the screen. Chrome on Linux and macOS fires a right-click's contextmenu as soon as the
 *  button goes down, so the event lands on that element, outside the Screen: the app's own menu would open beside
 *  the remote desktop's. This marks the element as owning its context gestures, now or as soon as noVNC adds it to
 *  the body (noVNC keeps one for the page). Returns the undo, which stops waiting for it. */
export function skipCaptureProxyMenus(doc: Document): () => void {
  const mark = () => {
    const proxy = doc.getElementById(CAPTURE_PROXY_ID)
    proxy?.setAttribute(CONTEXT_MENU_SKIP, '')

    return proxy !== null
  }

  const Observer = doc.defaultView?.MutationObserver

  if (mark() || !Observer || !doc.body) {
    return () => {}
  }

  const watch = new Observer(() => {
    if (mark()) {
      watch.disconnect()
    }
  })

  watch.observe(doc.body, { childList: true })

  return () => watch.disconnect()
}
