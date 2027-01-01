import { EventEmitter } from 'node:events'

import type { BrowserWindow, IpcMainInvokeEvent } from 'electron'
import { beforeEach, expect, it, vi } from 'vitest'

import type { HermesNotification } from './notification-types'

const host = vi.hoisted(() => ({
  bounce: vi.fn(),
  handle: vi.fn(),
  fromWebContents: vi.fn(),
  shown: [] as EventEmitter[],
  supported: true
}))

vi.mock('electron', () => ({
  app: { dock: { bounce: host.bounce } },
  BrowserWindow: { fromWebContents: host.fromWebContents },
  ipcMain: { handle: host.handle },
  Notification: class extends EventEmitter {
    static isSupported() {
      return host.supported
    }

    show() {
      host.shown.push(this)
    }
  }
}))

import { registerNativeNotifications } from './notification-ipc'

function windowStub(focused = true) {
  return Object.assign(new EventEmitter(), {
    flashFrame: vi.fn(),
    isDestroyed: vi.fn(() => false),
    isFocused: vi.fn(() => focused),
    webContents: { isDestroyed: vi.fn(() => false), send: vi.fn() }
  })
}

beforeEach(() => {
  host.bounce.mockReset()
  host.handle.mockReset()
  host.fromWebContents.mockReset()
  host.shown.length = 0
  host.supported = true
})

it('returns native clicks and approval actions to the emitting window, not the primary', async () => {
  const primary = windowStub()
  const source = windowStub()
  host.fromWebContents.mockReturnValue(source)
  const focusWindow = vi.fn()
  registerNativeNotifications({
    getMainWindow: () => primary as unknown as BrowserWindow,
    focusWindow,
    platform: 'darwin'
  })

  const notify = host.handle.mock.calls[0][1] as (
    event: IpcMainInvokeEvent,
    payload: HermesNotification
  ) => Promise<boolean>

  const payload = {
    kind: 'approval',
    sessionId: 'runtime-source',
    focusSessionId: 'stored-source',
    title: 'Approval',
    actions: [
      { id: 'approve', text: 'Approve' },
      { id: 'reject', text: 'Reject' }
    ]
  }

  expect(await notify({ sender: source.webContents } as unknown as IpcMainInvokeEvent, payload)).toBe(true)
  expect(focusWindow).not.toHaveBeenCalled()
  expect(primary.webContents.send).not.toHaveBeenCalled()
  host.shown[0].emit('click')
  expect(focusWindow).toHaveBeenCalledWith(source)
  expect(source.webContents.send).toHaveBeenCalledWith('hermes:focus-session', payload.focusSessionId)
  host.shown[0].emit('action', { actionIndex: 1 }, undefined)
  expect(source.webContents.send).toHaveBeenCalledWith('hermes:notification-action', {
    sessionId: payload.sessionId,
    actionId: 'reject'
  })
  expect(primary.webContents.send).not.toHaveBeenCalled()

  // A response must never jump to another window's gateway after its owner closes.
  source.isDestroyed.mockReturnValue(true)
  host.shown[0].emit('action', { actionIndex: 0 }, undefined)
  expect(primary.webContents.send).not.toHaveBeenCalled()
  host.shown[0].emit('click')
  expect(primary.webContents.send).toHaveBeenCalledWith('hermes:focus-session', payload.focusSessionId)
})

it('delivers plugin callbacks to their source and falls back only for navigation after it closes', async () => {
  const primary = windowStub()
  const source = windowStub()
  host.fromWebContents.mockReturnValue(source)
  const focusWindow = vi.fn()
  registerNativeNotifications({
    getMainWindow: () => primary as unknown as BrowserWindow,
    focusWindow,
    platform: 'darwin'
  })

  const notify = host.handle.mock.calls[0][1] as (
    event: IpcMainInvokeEvent,
    payload: HermesNotification
  ) => Promise<boolean>

  await notify({ sender: source.webContents } as unknown as IpcMainInvokeEvent, {
    kind: 'plugin',
    notifyId: 'source-callback',
    activate: '/plugin',
    actions: [{ id: 'open', text: 'Open', activate: '/plugin/detail' }]
  })
  host.shown[0].emit('action', { actionIndex: 0 }, undefined)
  expect(source.webContents.send).toHaveBeenCalledWith(
    'hermes:notification-activate',
    expect.objectContaining({
      actionId: 'open',
      notifyId: 'source-callback',
      activate: '/plugin/detail'
    })
  )
  expect(primary.webContents.send).not.toHaveBeenCalled()
  source.isDestroyed.mockReturnValue(true)
  host.shown[0].emit('click')
  expect(primary.webContents.send).toHaveBeenCalledWith(
    'hermes:notification-activate',
    expect.objectContaining({
      activate: '/plugin',
      notifyId: undefined
    })
  )
})

it.each([
  ['darwin', undefined, 'flash'],
  ['darwin', 'persistent', 'flash'],
  ['darwin', 'once', 'bounce'],
  ['darwin', 'off', 'nothing'],
  ['win32', 'once', 'flash'],
  ['win32', 'off', 'flash']
] as const)('on %s, dockBounce=%s asks for attention with %s and still delivers', async (platform, dockBounce, attention) => {
  const source = windowStub(false)
  host.fromWebContents.mockReturnValue(source)
  const focusWindow = vi.fn()
  registerNativeNotifications({ getMainWindow: () => null, focusWindow, platform })
  const notify = host.handle.mock.calls[0][1]
  const payload = { kind: 'turnDone', title: 'Done', ...(dockBounce === undefined ? {} : { dockBounce }) }

  expect(await notify({ sender: source.webContents }, payload)).toBe(true)
  expect(host.shown).toHaveLength(1)
  expect(source.flashFrame.mock.calls).toEqual(attention === 'flash' ? [[true]] : [])
  expect(host.bounce.mock.calls).toEqual(attention === 'bounce' ? [['informational']] : [])
  host.shown[0].emit('click')
  expect(focusWindow).toHaveBeenCalledWith(source)
})

it('bounces the Dock once per notification when the window is unfocused', async () => {
  const source = windowStub(false)
  host.fromWebContents.mockReturnValue(source)
  registerNativeNotifications({ getMainWindow: () => null, focusWindow: vi.fn(), platform: 'darwin' })
  const notify = host.handle.mock.calls[0][1]
  const send = (sessionId: string) =>
    notify({ sender: source.webContents }, { dockBounce: 'once', kind: 'turnDone', sessionId, title: 'Done' })

  await send('a')
  await send('b')
  expect(host.bounce).toHaveBeenCalledTimes(2)

  source.isFocused.mockReturnValue(true)
  await send('c')
  expect(host.bounce).toHaveBeenCalledTimes(2)
})

it('flashes an unfocused source window until it regains focus, and leaves a focused one alone', async () => {
  const source = windowStub(false)
  host.fromWebContents.mockReturnValue(source)
  registerNativeNotifications({ getMainWindow: () => null, focusWindow: vi.fn(), platform: 'win32' })

  const notify = host.handle.mock.calls[0][1] as (
    event: IpcMainInvokeEvent,
    payload: HermesNotification
  ) => Promise<boolean>

  const event = { sender: source.webContents } as unknown as IpcMainInvokeEvent

  await notify(event, { kind: 'turnDone', sessionId: 'a', title: 'Hermes finished' })
  await notify(event, { kind: 'turnDone', sessionId: 'b', title: 'Hermes finished' })
  expect(source.flashFrame.mock.calls).toEqual([[true]])

  source.emit('focus')
  expect(source.flashFrame.mock.calls).toEqual([[true], [false]])

  source.isFocused.mockReturnValue(true)
  await notify(event, { kind: 'turnDone', sessionId: 'c', title: 'Hermes finished' })
  expect(source.flashFrame).toHaveBeenCalledTimes(2)
})

it('shows one OS notification per coalesce key across distinct sessions, then releases it after its TTL', async () => {
  const source = windowStub()
  host.fromWebContents.mockReturnValue(source)
  registerNativeNotifications({ getMainWindow: () => null, focusWindow: vi.fn(), platform: 'darwin' })

  const notify = host.handle.mock.calls[0][1] as (
    event: IpcMainInvokeEvent,
    payload: HermesNotification
  ) => Promise<boolean>
  const event = { sender: source.webContents } as unknown as IpcMainInvokeEvent
  const now = vi.spyOn(Date, 'now').mockReturnValue(1_000)

  try {
    const diskFull = (sessionId: string) => ({
      body: 'Disk full',
      coalesceKey: 'disk-full:local:default',
      coalesceTtlMs: 30_000,
      kind: 'turnError',
      sessionId,
      title: 'Turn failed'
    })

    // 24 failing chats, one disk: the first speaks, the rest share its delivery.
    expect(await notify(event, diskFull('a'))).toBe(true)
    expect(await notify(event, diskFull('b'))).toBe(true)
    expect(host.shown).toHaveLength(1)

    now.mockReturnValue(30_999)
    await notify(event, diskFull('c'))
    expect(host.shown).toHaveLength(1)

    now.mockReturnValue(31_000)
    await notify(event, diskFull('d'))
    expect(host.shown).toHaveLength(2)
  } finally {
    now.mockRestore()
  }
})

it.each([
  ['darwin', true, true],
  ['darwin', false, false],
  ['win32', false, false]
  // Linux asks the session bus instead; notification-linux.test.ts covers it.
] as const)('on %s with Notification.isSupported() %s, main says it can notify: %s', async (platform, supported, expected) => {
  host.supported = supported
  registerNativeNotifications({ getMainWindow: () => null, focusWindow: vi.fn(), platform })

  const answer = host.handle.mock.calls.find(([channel]) => channel === 'hermes:notify:supported')?.[1] as
    | (() => boolean)
    | undefined

  expect(answer?.()).toBe(expected)
})
