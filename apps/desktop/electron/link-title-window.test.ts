import assert from 'node:assert/strict'

import { test } from 'vitest'

import {
  createLinkTitleWindow,
  guardLinkTitleSession,
  linkTitleWindowOptions,
  readLinkTitleWindowTitle
} from './link-title-window'

interface AudioMuteCalls {
  audioMuted: boolean[]
  windowOpenHandlers: Array<(details: { url: string }) => unknown>
}

interface OpacityCalls {
  hide: number
  opacity: number[]
}

function makeFakeBrowserWindow() {
  const calls: AudioMuteCalls = {
    audioMuted: [],
    windowOpenHandlers: []
  }

  class FakeBrowserWindow {
    options: unknown
    webContents = {
      setAudioMuted(value: boolean) {
        calls.audioMuted.push(value)
      },
      setWindowOpenHandler(handler: (details: { url: string }) => unknown) {
        calls.windowOpenHandlers.push(handler)
      }
    }
    constructor(options: unknown) {
      this.options = options
    }
  }

  return { FakeBrowserWindow, calls }
}

test('linkTitleWindowOptions keeps the offscreen, hardened defaults', () => {
  const session = { id: 'link-titles' }
  const options = linkTitleWindowOptions(session)

  assert.equal(options.show, false)
  // #64867: a show:false leak must not be able to cover the chat window.
  assert.equal(options.x, -20000)
  assert.equal(options.y, -20000)
  assert.equal(options.skipTaskbar, true)
  assert.equal(options.focusable, false)
  assert.equal(options.webPreferences.session, session)
  assert.equal(options.webPreferences.contextIsolation, true)
  assert.equal(options.webPreferences.sandbox, true)
  assert.equal(options.webPreferences.nodeIntegration, false)
})

test('createLinkTitleWindow mutes audio so historical links never autoplay sound', () => {
  // Regression for #49505: the hidden title-fetch window loaded YouTube/watch
  // URLs (to read their <title>) without muting, leaking ~2s of audio on every
  // history re-render.
  const { FakeBrowserWindow, calls } = makeFakeBrowserWindow()

  const window = createLinkTitleWindow(FakeBrowserWindow, { id: 'link-titles' })

  assert.ok(window instanceof FakeBrowserWindow)
  assert.deepEqual(calls.audioMuted, [true])
  // GHSA-9f4c-93c8-jc8g: a page loaded for its title must not be able to pop a window.
  assert.equal(calls.windowOpenHandlers.length, 1)
  assert.deepEqual(calls.windowOpenHandlers[0]({ url: 'https://attacker.test/popup' }), { action: 'deny' })
})

test('createLinkTitleWindow hides and zeroes opacity so Windows cannot flash a blank frame', () => {
  // Regression for #64867: tier-2 title fetches for bot-walled URLs run during
  // browser-tool turns; the window must never paint over the Desktop chat even
  // if the platform leaks a show:false frame.
  const calls: OpacityCalls = { hide: 0, opacity: [] }

  class FakeBrowserWindow {
    options: unknown
    webContents = { setAudioMuted() {}, setWindowOpenHandler() {} }
    hide = () => {
      calls.hide += 1
    }
    setOpacity = (value: number) => {
      calls.opacity.push(value)
    }
    constructor(options: unknown) {
      this.options = options
    }
  }

  createLinkTitleWindow(FakeBrowserWindow, { id: 'link-titles' })

  assert.equal(calls.hide, 1)
  assert.deepEqual(calls.opacity, [0])
})

test('createLinkTitleWindow still returns the window if muting throws', () => {
  class ThrowingBrowserWindow {
    options: unknown
    webContents = {
      setAudioMuted() {
        throw new Error('webContents unavailable')
      }
    }
    constructor(options: unknown) {
      this.options = options
    }
  }

  const window = createLinkTitleWindow(ThrowingBrowserWindow, { id: 'link-titles' })

  assert.ok(window instanceof ThrowingBrowserWindow)
})

test('guardLinkTitleSession cancels downloads triggered by the title-fetch window', () => {
  let cancelled = false
  const handlers = {}
  guardLinkTitleSession({
    on: (e, h) => {
      handlers[e] = h
    }
  })
  handlers['will-download'](null, {
    cancel: () => {
      cancelled = true
    }
  })
  assert.ok(cancelled)
})

test('guardLinkTitleSession is a no-op when session.on throws', () => {
  assert.doesNotThrow(() =>
    guardLinkTitleSession({
      on() {
        throw new Error()
      }
    })
  )
})

test('readLinkTitleWindowTitle returns empty for missing or destroyed windows', () => {
  assert.equal(readLinkTitleWindowTitle(null), '')
  assert.equal(readLinkTitleWindowTitle(undefined), '')
  assert.equal(readLinkTitleWindowTitle({ isDestroyed: () => true }), '')
})

test('readLinkTitleWindowTitle returns empty when webContents is destroyed', () => {
  const window = {
    isDestroyed: () => false,
    webContents: { isDestroyed: () => true, getTitle: () => 'Should Not Read' }
  }

  assert.equal(readLinkTitleWindowTitle(window), '')
})

test('readLinkTitleWindowTitle swallows getTitle throws after teardown', () => {
  const window = {
    isDestroyed: () => false,
    webContents: {
      isDestroyed: () => false,
      getTitle: () => {
        throw new Error('Object has been destroyed')
      }
    }
  }

  assert.equal(readLinkTitleWindowTitle(window), '')
})

test('readLinkTitleWindowTitle returns trimmed page title', () => {
  const window = {
    isDestroyed: () => false,
    webContents: {
      isDestroyed: () => false,
      getTitle: () => 'Example Domain'
    }
  }

  assert.equal(readLinkTitleWindowTitle(window), 'Example Domain')
})
