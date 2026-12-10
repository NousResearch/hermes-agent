import assert from 'node:assert/strict'

import { describe, test } from 'vitest'

import { customWindowControlsEnabled, performWindowControl, registerWindowControlIpc } from './window-controls'

class FakeWindow {
  alwaysOnTop = false
  closed = false
  focusCalls = 0
  maximized = false
  minimized = false

  close() {
    this.closed = true
  }

  focus() {
    this.focusCalls += 1
  }

  isDestroyed() {
    return false
  }

  isMaximized() {
    return this.maximized
  }

  maximize() {
    this.maximized = true
  }

  minimize() {
    this.minimized = true
  }

  setAlwaysOnTop(flag: boolean) {
    this.alwaysOnTop = flag
  }

  unmaximize() {
    this.maximized = false
  }
}

describe('performWindowControl', () => {
  test('minimizes the sender window', () => {
    const win = new FakeWindow()

    assert.equal(performWindowControl(win, 'minimize'), true)
    assert.equal(win.minimized, true)
  })

  test('toggles maximize and restore', () => {
    const win = new FakeWindow()

    assert.equal(performWindowControl(win, 'toggle-maximize'), true)
    assert.equal(win.maximized, true)

    assert.equal(performWindowControl(win, 'toggle-maximize'), true)
    assert.equal(win.maximized, false)
  })

  test('restores keyboard focus after maximize and restore', () => {
    const win = new FakeWindow()

    performWindowControl(win, 'toggle-maximize')
    assert.equal(win.focusCalls, 1)

    performWindowControl(win, 'toggle-maximize')
    assert.equal(win.focusCalls, 2)
  })

  test('closes the sender window', () => {
    const win = new FakeWindow()

    assert.equal(performWindowControl(win, 'close'), true)
    assert.equal(win.closed, true)
  })

  test('rejects unknown actions and destroyed windows', () => {
    const win = new FakeWindow()

    assert.equal(performWindowControl(win, 'unknown'), false)
    assert.equal(performWindowControl({ ...win, isDestroyed: () => true }, 'minimize'), false)
  })
})

test('custom window controls are the renderer default on Windows, Linux and WSLg', () => {
  assert.equal(customWindowControlsEnabled('win32'), true)
  assert.equal(customWindowControlsEnabled('linux'), true)
  assert.equal(customWindowControlsEnabled(), process.platform !== 'darwin')
})

test('macOS keeps its native traffic lights', () => {
  assert.equal(customWindowControlsEnabled('darwin'), false)
})

describe('registerWindowControlIpc', () => {
  function fakeIpc() {
    const handlers = new Map<string, (event: { sender: unknown }, action: unknown, value?: unknown) => void>()

    return {
      handlers,
      on(channel: string, listener: (event: { sender: unknown }, action: unknown, value?: unknown) => void) {
        handlers.set(channel, listener)
      }
    }
  }

  test('dispatches the incoming action to performWindowControl on the resolved window', () => {
    const ipc = fakeIpc()
    const win = new FakeWindow()
    const senders: unknown[] = []

    registerWindowControlIpc(ipc as Parameters<typeof registerWindowControlIpc>[0], sender => {
      senders.push(sender)

      return win
    })

    const handler = ipc.handlers.get('hermes:window-control')

    assert.ok(handler)

    const sender = { id: 7 }

    handler({ sender }, 'toggle-maximize')
    assert.equal(win.maximized, true)
    assert.deepEqual(senders, [sender])

    handler({ sender }, 'minimize')
    assert.equal(win.minimized, true)
  })

  test('ignores non-string actions instead of dispatching them', () => {
    const ipc = fakeIpc()
    const win = new FakeWindow()

    registerWindowControlIpc(ipc as Parameters<typeof registerWindowControlIpc>[0], () => win)
    ipc.handlers.get('hermes:window-control')?.({ sender: {} }, { action: 'minimize' })
    assert.equal(win.minimized, false)
  })

  test('applies the always-on-top request to the window that asked', () => {
    const ipc = fakeIpc()
    const win = new FakeWindow()

    registerWindowControlIpc(ipc as Parameters<typeof registerWindowControlIpc>[0], () => win)

    const handler = ipc.handlers.get('hermes:window-control')

    handler({ sender: {} }, 'set-always-on-top', true)
    assert.equal(win.alwaysOnTop, true)

    handler({ sender: {} }, 'set-always-on-top', false)
    assert.equal(win.alwaysOnTop, false)

    // Anything but an explicit true unpins: a malformed payload must never be
    // read as "keep this window in front of every other app".
    handler({ sender: {} }, 'set-always-on-top', 'true')
    assert.equal(win.alwaysOnTop, false)
  })
})
