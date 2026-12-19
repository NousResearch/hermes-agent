// @vitest-environment jsdom
// The presence reporter claims "this client can alert" from turnDoneNotificationWouldFire. That
// claim is only honest while the predicate and the real dispatch agree on every guard that is
// knowable before the turn ends.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { type BrowserNotifyPayload, showBrowserNotification } from '@/lib/browser-notifications'

import {
  __resetTrackedDesktopChatSessionsForTests,
  dispatchNativeNotification,
  noteDesktopChatSession,
  setNativeNotifyEnabled,
  setNativeNotifyKind,
  turnDoneHostCanAlert,
  turnDoneNotificationWouldFire
} from './native-notifications'
import { __resetNativeNotifyBaselineForTests, markNativeNotifyBaseline } from './notify-baseline'
import { setActiveSessionId } from './session'

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const shown: string[] = []

class FakeNotification {
  static permission: NotificationPermission = 'granted'
  onclick: (() => void) | null = null
  constructor(title: string) {
    shown.push(title)
  }
  close() {}
}

let counter = 0

function setWindow({ focused, hidden }: { focused: boolean; hidden: boolean }) {
  Object.defineProperty(document, 'hidden', { configurable: true, value: hidden })
  Object.defineProperty(document, 'hasFocus', { configurable: true, value: () => focused })
}

beforeEach(() => {
  shown.length = 0
  vi.stubGlobal('Notification', FakeNotification)
  vi.stubGlobal('isSecureContext', true)
  setNativeNotifyEnabled(true)
  setNativeNotifyKind('turnDone', true)
  __resetNativeNotifyBaselineForTests()
  __resetTrackedDesktopChatSessionsForTests()
})

afterEach(() => {
  delete desktopWindow.hermesDesktop
  delete document.documentElement.dataset.hermesDesktopHost
  setActiveSessionId(null)
  __resetTrackedDesktopChatSessionsForTests()
  vi.unstubAllGlobals()
})

const cases = [
  // enabled, turnDone, quiet interval, focused, hidden, session is the active one
  [true, true, false, false, true, true],
  [true, true, false, false, false, true],
  [true, true, false, true, false, true],
  [true, true, false, false, true, false],
  [true, true, true, false, true, true],
  [false, true, false, false, true, true],
  [true, false, false, false, true, true]
] as const

describe('turnDoneNotificationWouldFire', () => {
  it.each(cases)(
    'Desktop: enabled %s, turnDone %s, quiet %s, focused %s, hidden %s, active %s agrees with dispatch',
    async (enabled, turnDone, quiet, focused, hidden, active) => {
      const supported = Promise.resolve(true)
      desktopWindow.hermesDesktop = {
        notify: vi.fn(async () => true),
        notifySupported: () => supported
      } as unknown as Window['hermesDesktop']
      const sessionId = `session-${(counter += 1)}`
      setNativeNotifyEnabled(enabled)
      setNativeNotifyKind('turnDone', turnDone)
      setActiveSessionId(active ? sessionId : 'another')
      setWindow({ focused, hidden })

      if (quiet) {
        markNativeNotifyBaseline()
      }

      // Main's answer arrives once per window; ask once so it is known.
      turnDoneNotificationWouldFire(sessionId)
      await supported
      const predicted = turnDoneNotificationWouldFire(sessionId)

      expect(dispatchNativeNotification({ kind: 'turnDone', sessionId, title: 'done' })).toBe(predicted)
    }
  )

  it.each([
    ['supported', true],
    ['unsupported', false],
    ['not known yet', false]
  ] as const)('Desktop: host notifications %s -> %s', async (state, expected) => {
    let answer = (_supported: boolean) => undefined as void
    const reply = new Promise<boolean>(resolve => (answer = resolve))
    const notifySupported = vi.fn(() => reply)
    desktopWindow.hermesDesktop = {
      notify: vi.fn(async () => true),
      notifySupported
    } as unknown as Window['hermesDesktop']
    const sessionId = `session-${(counter += 1)}`
    setActiveSessionId(sessionId)
    setWindow({ focused: false, hidden: true })

    turnDoneNotificationWouldFire(sessionId)

    if (state !== 'not known yet') {
      answer(state === 'supported')
      await reply
    }

    expect(turnDoneNotificationWouldFire(sessionId)).toBe(expected)
    // Asked once per window, not once per prediction.
    expect(notifySupported).toHaveBeenCalledTimes(1)
  })

  it('without a bridge nothing can show the notification', () => {
    const sessionId = `session-${(counter += 1)}`
    setActiveSessionId(sessionId)
    setWindow({ focused: false, hidden: true })

    expect(turnDoneNotificationWouldFire(sessionId)).toBe(false)
  })

  it('retries host notification support after a transient IPC rejection instead of latching false', async () => {
    const { readHostNotifySupport } = await import('./native-notifications')
    const notifySupported = vi
      .fn<() => Promise<boolean>>()
      .mockRejectedValueOnce(new Error('ipc transient failure'))
      .mockResolvedValueOnce(true)
    desktopWindow.hermesDesktop = {
      notify: vi.fn(async () => true),
      notifySupported
    } as unknown as Window['hermesDesktop']

    await readHostNotifySupport()
    expect(turnDoneHostCanAlert()).toBe(false)
    // Calling turnDoneHostCanAlert after the failed entry was cleared retries notifySupported.
    await readHostNotifySupport()
    expect(notifySupported).toHaveBeenCalledTimes(2)
    expect(turnDoneHostCanAlert()).toBe(true)

    // Once resolved, subsequent reads reuse the cached value.
    await readHostNotifySupport()
    expect(notifySupported).toHaveBeenCalledTimes(2)
  })

  it.each(['granted', 'denied', 'default'] as const)(
    'Webapp: live permission %s agrees with what the browser shows',
    permission => {
      document.documentElement.dataset.hermesDesktopHost = 'browser'
      desktopWindow.hermesDesktop = {
        notify: async (payload: BrowserNotifyPayload) => showBrowserNotification(payload)
      } as unknown as Window['hermesDesktop']
      FakeNotification.permission = permission
      const sessionId = `session-${(counter += 1)}`
      setActiveSessionId(sessionId)
      setWindow({ focused: false, hidden: true })

      const predicted = turnDoneNotificationWouldFire(sessionId)
      dispatchNativeNotification({ kind: 'turnDone', sessionId, title: 'done' })

      expect(predicted).toBe(permission === 'granted')
      expect(shown.length > 0).toBe(predicted)
    }
  )

  it('agrees with dispatch for tracked non-active Desktop chats when backgrounded and when focused', async () => {
    const supported = Promise.resolve(true)
    desktopWindow.hermesDesktop = {
      notify: vi.fn(async () => true),
      notifySupported: () => supported
    } as unknown as Window['hermesDesktop']
    const trackedId = `session-${(counter += 1)}`
    setActiveSessionId('other-chat')
    noteDesktopChatSession(trackedId)

    setWindow({ focused: false, hidden: false })
    turnDoneNotificationWouldFire(trackedId)
    await supported
    expect(turnDoneNotificationWouldFire(trackedId)).toBe(true)
    expect(dispatchNativeNotification({ kind: 'turnDone', sessionId: trackedId, title: 'done' })).toBe(true)

    setWindow({ focused: true, hidden: false })
    expect(turnDoneNotificationWouldFire(trackedId)).toBe(false)
    expect(dispatchNativeNotification({ kind: 'turnDone', sessionId: trackedId, title: 'done' })).toBe(false)
  })
})

describe('turnDoneHostCanAlert', () => {
  it('checks prefs, turnDone kind, baseline, and Desktop host support independent of active session', async () => {
    const supported = Promise.resolve(true)
    desktopWindow.hermesDesktop = {
      notify: vi.fn(async () => true),
      notifySupported: () => supported
    } as unknown as Window['hermesDesktop']
    setActiveSessionId(null)
    setWindow({ focused: true, hidden: false })

    // Not known yet until main answers.
    expect(turnDoneHostCanAlert()).toBe(false)
    await supported
    expect(turnDoneHostCanAlert()).toBe(true)

    setNativeNotifyKind('turnDone', false)
    expect(turnDoneHostCanAlert()).toBe(false)
    setNativeNotifyKind('turnDone', true)

    setNativeNotifyEnabled(false)
    expect(turnDoneHostCanAlert()).toBe(false)
    setNativeNotifyEnabled(true)

    markNativeNotifyBaseline()
    expect(turnDoneHostCanAlert()).toBe(false)
    __resetNativeNotifyBaselineForTests()
    expect(turnDoneHostCanAlert()).toBe(true)
  })

  it.each(['granted', 'denied', 'default'] as const)('Webapp: live permission %s', permission => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    desktopWindow.hermesDesktop = {
      notify: async (payload: BrowserNotifyPayload) => showBrowserNotification(payload)
    } as unknown as Window['hermesDesktop']
    FakeNotification.permission = permission

    expect(turnDoneHostCanAlert()).toBe(permission === 'granted')
  })

  it('returns false without a bridge', () => {
    expect(turnDoneHostCanAlert()).toBe(false)
  })
})
