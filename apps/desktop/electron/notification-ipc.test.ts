import { EventEmitter } from 'node:events'

import type { BrowserWindow, IpcMainInvokeEvent } from 'electron'
import { beforeEach, expect, it, vi } from 'vitest'

import type { HermesNotification } from './notification-types'

const host = vi.hoisted(() => ({
  handle: vi.fn(),
  fromWebContents: vi.fn(),
  shown: [] as Array<EventEmitter & { options?: Record<string, unknown> }>,
  supported: true
}))

vi.mock('electron', () => ({
  BrowserWindow: { fromWebContents: host.fromWebContents },
  ipcMain: { handle: host.handle },
  Notification: class extends EventEmitter {
    options: Record<string, unknown> | undefined

    constructor(options?: Record<string, unknown>) {
      super()
      this.options = options
    }

    static isSupported() {
      return host.supported
    }

    show() {
      host.shown.push(this)
    }
  }
}))

import { REDACTED_LOCKED_NOTIFICATION_TEXT, registerNativeNotifications } from './notification-ipc'

function windowStub(focused = true) {
  return Object.assign(new EventEmitter(), {
    flashFrame: vi.fn(),
    isDestroyed: vi.fn(() => false),
    isFocused: vi.fn(() => focused),
    webContents: { isDestroyed: vi.fn(() => false), send: vi.fn() }
  })
}

beforeEach(() => {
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

it('redacts title, body, and actions for locked sessions while preserving unlocked notifications', async () => {
  const source = windowStub()
  host.fromWebContents.mockReturnValue(source)
  const focusWindow = vi.fn()
  const lockedIds = new Set(['stored-locked'])

  registerNativeNotifications({
    focusWindow,
    getMainWindow: () => source as unknown as BrowserWindow,
    isSessionLocked: id => Boolean(id && lockedIds.has(id)),
    platform: 'darwin'
  })

  const notify = host.handle.mock.calls[0][1] as (
    event: IpcMainInvokeEvent,
    payload: HermesNotification
  ) => Promise<boolean>
  const event = { sender: source.webContents } as unknown as IpcMainInvokeEvent

  await notify(event, {
    actions: [{ id: 'approve', text: 'Approve' }],
    body: 'Secret acquisition offer: $42M',
    focusSessionId: 'stored-locked',
    kind: 'approval',
    sessionId: 'runtime-locked',
    title: 'Confidential Merger'
  })

  const redacted = host.shown[0]
  expect(redacted.options?.title).toBe('Hermes')
  expect(redacted.options?.body).toBe(REDACTED_LOCKED_NOTIFICATION_TEXT)
  expect(redacted.options?.actions).toEqual([])
  expect(JSON.stringify(redacted.options)).not.toContain('Confidential Merger')
  expect(JSON.stringify(redacted.options)).not.toContain('Secret acquisition')

  // Clicking the redacted notification still navigates to the locked chat's unlock screen.
  redacted.emit('click')
  expect(focusWindow).toHaveBeenCalledWith(source)
  expect(source.webContents.send).toHaveBeenCalledWith('hermes:focus-session', 'stored-locked')

  // Once unlocked, original title, body, and actions pass through normally.
  lockedIds.delete('stored-locked')
  await notify(event, {
    actions: [{ id: 'approve', text: 'Approve' }],
    body: 'Visible body text',
    focusSessionId: 'stored-locked',
    kind: 'turnDone',
    sessionId: 'runtime-unlocked',
    title: 'Visible Title'
  })

  const visible = host.shown[1]
  expect(visible.options?.title).toBe('Visible Title')
  expect(visible.options?.body).toBe('Visible body text')
  expect(visible.options?.actions).toEqual([{ text: 'Approve', type: 'button' }])
})

it('redacts when focusSessionId is undefined and sessionId is the locked id (exact-id defense-in-depth)', async () => {
  const source = windowStub()
  host.fromWebContents.mockReturnValue(source)
  const focusWindow = vi.fn()
  const lockedIds = new Set(['stored-locked'])

  registerNativeNotifications({
    focusWindow,
    getMainWindow: () => source as unknown as BrowserWindow,
    isSessionLocked: id => Boolean(id && lockedIds.has(id)),
    platform: 'darwin'
  })

  const notify = host.handle.mock.calls[0][1] as (
    event: IpcMainInvokeEvent,
    payload: HermesNotification
  ) => Promise<boolean>
  const event = { sender: source.webContents } as unknown as IpcMainInvokeEvent

  await notify(event, {
    actions: [{ id: 'approve', text: 'Approve' }],
    body: 'Locked secret text',
    kind: 'approval',
    sessionId: 'stored-locked',
    title: 'Locked Secret Title'
  })

  const redacted = host.shown[0]
  expect(redacted.options?.title).toBe('Hermes')
  expect(redacted.options?.body).toBe(REDACTED_LOCKED_NOTIFICATION_TEXT)
  expect(redacted.options?.actions).toEqual([])
  expect(JSON.stringify(redacted.options)).not.toContain('Locked Secret Title')
  expect(JSON.stringify(redacted.options)).not.toContain('Locked secret text')

  redacted.emit('click')
  expect(source.webContents.send).toHaveBeenCalledWith('hermes:focus-session', 'stored-locked')
})
