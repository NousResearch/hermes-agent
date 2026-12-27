import { describe, expect, it, vi } from 'vitest'

import {
  CLOSE_PREVIEW_REQUESTED_CHANNEL,
  type CloseRequestWindow,
  createWindowFocusClock,
  deliverCloseRequest
} from './close-request-route'

type Kind = 'browser' | 'chat' | 'hud'

function fakeWindow(kind: Kind, { destroyed = false, rendererDestroyed = false } = {}) {
  return {
    close: vi.fn(),
    isDestroyed: () => destroyed,
    kind,
    webContents: { isDestroyed: () => rendererDestroyed, send: vi.fn() }
  } satisfies CloseRequestWindow & { kind: Kind }
}

type FakeWindow = ReturnType<typeof fakeWindow>

function deps() {
  return {
    closeHud: vi.fn<(win: FakeWindow) => void>(),
    isBrowserPopout: (win: FakeWindow) => win.kind === 'browser',
    isHud: (win: FakeWindow) => win.kind === 'hud'
  }
}

describe('deliverCloseRequest', () => {
  // The P1: a ⌘W typed in a pop-out or peer window used to reach mainWindow.
  it('sends to the target window only, never to another window', () => {
    const main = fakeWindow('chat')
    const peer = fakeWindow('chat')

    deliverCloseRequest(peer, deps())

    expect(peer.webContents.send).toHaveBeenCalledExactlyOnceWith(CLOSE_PREVIEW_REQUESTED_CHANNEL)
    expect(main.webContents.send).not.toHaveBeenCalled()
  })

  it('closes a Browser pop-out window itself instead of messaging a renderer with no layout tree', () => {
    const popout = fakeWindow('browser')

    deliverCloseRequest(popout, deps())

    expect(popout.close).toHaveBeenCalledOnce()
    expect(popout.webContents.send).not.toHaveBeenCalled()
  })

  it('leaves HUD mode through the HUD close path rather than closing a tab', () => {
    const hud = fakeWindow('hud')
    const d = deps()

    deliverCloseRequest(hud, d)

    expect(d.closeHud).toHaveBeenCalledExactlyOnceWith(hud)
    expect(hud.close).not.toHaveBeenCalled()
    expect(hud.webContents.send).not.toHaveBeenCalled()
  })

  it('does nothing for a missing or destroyed target (no fallback window)', () => {
    const d = deps()
    const gone = fakeWindow('hud', { destroyed: true })
    const deadRenderer = fakeWindow('chat', { rendererDestroyed: true })

    deliverCloseRequest(null, d)
    deliverCloseRequest(undefined, d)
    deliverCloseRequest(gone, d)
    deliverCloseRequest(deadRenderer, d)

    expect(d.closeHud).not.toHaveBeenCalled()
    expect(gone.close).not.toHaveBeenCalled()
    expect(deadRenderer.webContents.send).not.toHaveBeenCalled()
  })
})

describe('createWindowFocusClock', () => {
  it('tracks time since focus per window', () => {
    let now = 1_000
    const clock = createWindowFocusClock<object>(() => now)
    const a = {}
    const b = {}

    clock.noteFocus(a)
    now += 150
    clock.noteFocus(b)
    now += 60

    expect(clock.msSinceFocus(a)).toBe(210)
    expect(clock.msSinceFocus(b)).toBe(60)
  })

  it('treats a never-focused or missing window as outside any grace period', () => {
    const clock = createWindowFocusClock<object>(() => 0)

    expect(clock.msSinceFocus({})).toBe(Number.POSITIVE_INFINITY)
    expect(clock.msSinceFocus(null)).toBe(Number.POSITIVE_INFINITY)
  })
})
