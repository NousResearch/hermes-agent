// @vitest-environment jsdom
/**
 * The Screen's adjustments inside noVNC (screen-novnc.ts): the desktop size Fit resolution asks for, the resize
 * requests that ask for a size of the Screen's choosing, noVNC's touch cursor canvas, and its mouse capture overlay.
 * The last tests read the shipped noVNC's source, so an upgrade that renames these internals fails here rather than
 * silently falling back.
 */

import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import path from 'node:path'

import { describe, expect, it } from 'vitest'

import {
  fitDesktopSize,
  fitSizer,
  overrideRemoteResize,
  parseSize,
  skipCaptureProxyMenus,
  touchCursor
} from './screen-novnc'

describe('fitDesktopSize', () => {
  const rdmini = { h: 1080, w: 1920 }

  it('gives a phone the view’s shape at the desktop’s own height, as Selkies does', () => {
    // The Screen pane on a phone (415x720 CSS px, 2.96 device px each): 1.5 desktop px per CSS px.
    expect(fitDesktopSize({ h: 720, w: 415 }, rdmini, 2.96)).toEqual({ h: 1080, w: 623 })
    // The whole phone (412x812): 548x1080; Selkies fitted its slightly taller view as 554x1080.
    expect(fitDesktopSize({ h: 812, w: 412 }, rdmini, 2.96)).toEqual({ h: 1080, w: 548 })
    // Sideways, the width reaches the desktop's own width first.
    expect(fitDesktopSize({ h: 412, w: 915 }, rdmini, 2.96)).toEqual({ h: 865, w: 1920 })
  })

  it('never asks for more pixels than the device shows, nor more than the desktop’s own size', () => {
    // A desktop browser: one desktop px per CSS px, as before.
    expect(fitDesktopSize({ h: 1000, w: 1600 }, rdmini, 1)).toEqual({ h: 1000, w: 1600 })
    // A view larger than the desktop keeps the desktop's own size along one side.
    expect(fitDesktopSize({ h: 1440, w: 2560 }, rdmini, 1)).toEqual({ h: 1080, w: 1920 })
    // A taller view than the desktop on a phone: the desktop's own height, not a size it would refuse.
    expect(fitDesktopSize({ h: 915, w: 412 }, { h: 900, w: 1600 }, 2.625)).toEqual({ h: 900, w: 405 })
  })

  it('asks for the view itself without the desktop’s own size', () => {
    expect(fitDesktopSize({ h: 720.4, w: 415.6 }, null, 3)).toEqual({ h: 720, w: 415 })
    expect(fitDesktopSize({ h: 0, w: 0 }, rdmini, 3)).toEqual({ h: 0, w: 0 })
  })

  it('reads a screen’s geometry', () => {
    expect(parseSize('1920x1080')).toEqual({ h: 1080, w: 1920 })
    expect(parseSize(' 3440x1286 ')).toEqual({ h: 1286, w: 3440 })
    expect(parseSize('0x1080')).toBeNull()
    expect(parseSize('auto')).toBeNull()
    expect(parseSize(undefined)).toBeNull()
  })
})

/** The shape of noVNC's RFB as far as resize requests go: resizeSession asks for `_screenSize()`, which the
 *  viewport scaling also reads. */
class FakeRfb {
  asked: Array<{ h: number; w: number }> = []
  later: Array<() => void> = []
  view = { h: 720, w: 415 }

  _screenSize() {
    return this.view
  }

  _requestRemoteResize() {
    this.asked.push(this._screenSize())
    // noVNC re-arms a throttled request this way.
    this.later.push(this._requestRemoteResize.bind(this))
  }
}

describe('overrideRemoteResize', () => {
  it('asks for the fitted size while the scaling still sees the view, until undone', () => {
    const rfb = new FakeRfb()
    const undo = overrideRemoteResize(
      rfb,
      fitSizer({ h: 1080, w: 1920 }, () => 3)
    )

    rfb._requestRemoteResize()
    expect(rfb.asked).toEqual([{ h: 1080, w: 623 }])
    expect(rfb._screenSize()).toEqual({ h: 720, w: 415 })

    // A throttled request re-armed while installed asks for the fitted size too.
    rfb.later[0]()
    expect(rfb.asked[1]).toEqual({ h: 1080, w: 623 })

    undo()
    rfb._requestRemoteResize()
    expect(rfb.asked[2]).toEqual({ h: 720, w: 415 })
    expect(Object.keys(rfb)).not.toContain('_requestRemoteResize')
  })

  it('keeps the scale while the phone keyboard is up, so windows and text keep their size', () => {
    const rfb = new FakeRfb()
    let typing = false
    overrideRemoteResize(
      rfb,
      fitSizer(
        { h: 1080, w: 1920 },
        () => 2.96,
        () => typing
      )
    )

    rfb._requestRemoteResize()
    expect(rfb.asked.at(-1)).toEqual({ h: 1080, w: 623 })

    // The keyboard up: the pane is 358 high. Its shape at the same 1.5 desktop px per CSS px, not 1228x1060.
    typing = true
    rfb.view = { h: 358, w: 415 }
    rfb._requestRemoteResize()
    expect(rfb.asked.at(-1)).toEqual({ h: 537, w: 623 })

    // The keyboard down: as before it opened.
    typing = false
    rfb.view = { h: 720, w: 415 }
    rfb._requestRemoteResize()
    expect(rfb.asked.at(-1)).toEqual({ h: 1080, w: 623 })

    // A short view without the keyboard (a phone turned sideways) is fitted anew.
    rfb.view = { h: 330, w: 915 }
    rfb._requestRemoteResize()
    expect(rfb.asked.at(-1)).toEqual({ h: 692, w: 1920 })
  })

  it('asks for whatever size its sizer gives, while the scaling still sees the view', () => {
    const rfb = new FakeRfb()
    const fullHd = { h: 1080, w: 1920 }
    overrideRemoteResize(rfb, () => fullHd)

    rfb._requestRemoteResize()
    rfb.view = { h: 1286, w: 3440 }
    rfb._requestRemoteResize()
    expect(rfb.asked).toEqual([fullHd, fullHd])
    expect(rfb._screenSize()).toEqual({ h: 1286, w: 3440 })
  })

  it('leaves a client without these internals alone', () => {
    const plain = { resizeSession: false }
    const undo = overrideRemoteResize(
      plain,
      fitSizer({ h: 1080, w: 1920 }, () => 3)
    )

    expect(Object.keys(plain)).toEqual(['resizeSession'])
    undo()
  })
})

describe('touchCursor', () => {
  function noVncCursor() {
    // As noVNC's Cursor on a touch device: a fixed canvas on the body, removed from the body on detach.
    const canvas = document.createElement('canvas')
    canvas.style.position = 'fixed'
    document.body.append(canvas)

    return {
      canvas,
      client: {
        _cursor: {
          _canvas: canvas,
          detach() {
            if (document.contains(canvas)) {
              document.body.removeChild(canvas)
            }
          }
        }
      }
    }
  }

  it('finds noVNC’s touch cursor, and its detach still works once the canvas is moved', () => {
    const { canvas, client } = noVncCursor()
    expect(touchCursor(client)).toBe(canvas)

    const pane = document.createElement('div')
    document.body.append(pane)
    pane.append(canvas)

    expect(() => client._cursor.detach()).not.toThrow()
    expect(canvas.isConnected).toBe(false)
    pane.remove()
  })

  it('finds nothing where the browser draws the cursor', () => {
    const canvas = document.createElement('canvas') // not fixed, not on the page: a CSS cursor instead
    expect(touchCursor({ _cursor: { _canvas: canvas, detach() {} } })).toBeNull()
    expect(touchCursor({})).toBeNull()
  })
})

describe('skipCaptureProxyMenus', () => {
  const captureOverlay = () => {
    // As noVNC's setCapture: one overlay for the page, made on the first press and appended to the body.
    const overlay = document.createElement('div')
    overlay.id = 'noVNC_mouse_capture_elem'
    document.body.append(overlay)

    return overlay
  }

  it('marks the capture overlay as owning its right-clicks, as soon as noVNC adds it', async () => {
    const off = skipCaptureProxyMenus(document)
    const overlay = captureOverlay()

    await Promise.resolve() // the observer's microtask
    expect(overlay.hasAttribute('data-context-menu-skip')).toBe(true)
    off()
    overlay.remove()
  })

  it('marks one that is already there, and stops waiting once undone', async () => {
    const there = captureOverlay()
    skipCaptureProxyMenus(document)()
    expect(there.hasAttribute('data-context-menu-skip')).toBe(true)
    there.remove()

    const off = skipCaptureProxyMenus(document)
    off()
    const later = captureOverlay()
    await Promise.resolve()
    expect(later.hasAttribute('data-context-menu-skip')).toBe(false)
    later.remove()
  })
})

describe('the noVNC the app ships', () => {
  const require = createRequire(import.meta.url)
  const core = path.dirname(require.resolve('@novnc/novnc'))
  const rfb = readFileSync(path.join(core, 'rfb.js'), 'utf8')
  const cursor = readFileSync(path.join(core, 'util', 'cursor.js'), 'utf8')
  const events = readFileSync(path.join(core, 'util', 'events.js'), 'utf8')

  it('asks for _screenSize() in its resize requests, and scales by it too', () => {
    const request = rfb.slice(rfb.indexOf('    _requestRemoteResize() {'), rfb.indexOf('    _screenSize() {'))

    expect(request).toContain('const size = this._screenSize();')
    expect(request).toContain('this._requestRemoteResize.bind(this)')
    expect(rfb).toMatch(/_updateScale\(\) \{[\s\S]*?const size = this\._screenSize\(\);/)
  })

  it('keeps its touch cursor as a fixed canvas on the body, removed from the body on detach', () => {
    expect(rfb).toContain('this._cursor = new Cursor();')
    expect(cursor).toContain("this._canvas.style.position = 'fixed';")
    expect(cursor).toContain('document.body.appendChild(this._canvas);')
    expect(cursor).toContain('document.body.removeChild(this._canvas);')
  })

  it('covers the page with one capture overlay on the body while a button is down, and passes its contextmenu on', () => {
    expect(events).toContain('document.getElementById("noVNC_mouse_capture_elem")')
    expect(events).toContain('document.body.appendChild(proxyElem);')
    expect(events).toContain("proxyElem.addEventListener('contextmenu', _captureProxy);")
    // The canvas it passes the event to refuses the browser's own menu.
    expect(rfb).toContain("this._canvas.addEventListener('contextmenu', this._eventHandlers.handleMouse);")
  })
})
