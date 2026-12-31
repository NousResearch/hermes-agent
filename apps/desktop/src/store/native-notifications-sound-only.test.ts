// @vitest-environment jsdom
// "Sound only" alert mode: the chime replaces the OS notification, so nothing
// is posted — no banner, and (on macOS) no Dock-icon bounce for a background
// app's notification. Every guard, kind and mute the banner path applies still
// applies, and the prediction (`turnDoneNotificationWouldFire`) must not
// demand OS support the mode no longer needs.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { playNotifyChime } from '@/lib/notify-chime'

vi.mock('@/lib/notify-chime', () => ({ playNotifyChime: vi.fn() }))

import { setHapticsMuted } from './haptics'
import {
  dispatchNativeNotification,
  dispatchPluginNativeNotification,
  setNativeNotifyEnabled,
  setNativeNotifyKind,
  setNativeNotifySoundOnly,
  turnDoneNotificationWouldFire
} from './native-notifications'
import { __resetNativeNotifyBaselineForTests } from './notify-baseline'
import { setActiveSessionId } from './session'

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const chime = vi.mocked(playNotifyChime)
let counter = 0

function setBackgrounded() {
  Object.defineProperty(document, 'hidden', { configurable: true, value: true })
  Object.defineProperty(document, 'hasFocus', { configurable: true, value: () => false })
}

beforeEach(() => {
  chime.mockClear()
  setNativeNotifyEnabled(true)
  setNativeNotifyKind('turnDone', true)
  setNativeNotifyKind('plugin', true)
  setNativeNotifySoundOnly(false)
  setHapticsMuted(false)
  __resetNativeNotifyBaselineForTests()
  setBackgrounded()
})

afterEach(() => {
  delete desktopWindow.hermesDesktop
  setActiveSessionId(null)
  setNativeNotifySoundOnly(false)
})

describe('sound-only dispatch', () => {
  it('plays the chime instead of posting to the OS bridge', () => {
    desktopWindow.hermesDesktop = { notify: vi.fn(async () => true) } as unknown as Window['hermesDesktop']
    setNativeNotifySoundOnly(true)
    const sid = `session-${(counter += 1)}`
    setActiveSessionId(sid)

    expect(dispatchNativeNotification({ kind: 'turnDone', sessionId: sid, title: 'done' })).toBe(true)
    expect(chime).toHaveBeenCalledTimes(1)
    expect(desktopWindow.hermesDesktop.notify).not.toHaveBeenCalled()
  })

  it('never reaches the OS bridge even with no host support at all', () => {
    setNativeNotifySoundOnly(true)
    const sid = `session-${(counter += 1)}`
    setActiveSessionId(sid)

    expect(dispatchNativeNotification({ kind: 'turnDone', sessionId: sid, title: 'done' })).toBe(true)
    expect(chime).toHaveBeenCalledTimes(1)
  })

  it('respects the app-sounds mute', () => {
    setNativeNotifySoundOnly(true)
    setHapticsMuted(true)
    const sid = `session-${(counter += 1)}`
    setActiveSessionId(sid)

    expect(dispatchNativeNotification({ kind: 'turnDone', sessionId: sid, title: 'done' })).toBe(true)
    expect(chime).not.toHaveBeenCalled()
  })

  it('still applies the per-kind toggle', () => {
    setNativeNotifyKind('turnDone', false)
    setNativeNotifySoundOnly(true)

    const sid = `session-${(counter += 1)}`
    expect(dispatchNativeNotification({ kind: 'turnDone', sessionId: sid, title: 'done' })).toBe(false)
    expect(chime).not.toHaveBeenCalled()
  })

  it('posts to the OS bridge when the mode is off', () => {
    const notify = vi.fn(async () => true)
    desktopWindow.hermesDesktop = { notify } as unknown as Window['hermesDesktop']
    const sid = `session-${(counter += 1)}`
    setActiveSessionId(sid)

    expect(dispatchNativeNotification({ kind: 'turnDone', sessionId: sid, title: 'done' })).toBe(true)
    expect(chime).not.toHaveBeenCalled()
    expect(notify).toHaveBeenCalledTimes(1)
  })
})

describe('sound-only plugin notifications', () => {
  it('chimes and never hands a clickable payload to the OS', () => {
    const notify = vi.fn(async () => true)
    desktopWindow.hermesDesktop = { notify } as unknown as Window['hermesDesktop']
    setNativeNotifySoundOnly(true)

    dispatchPluginNativeNotification('demo', {
      title: 'Plugin ping',
      actions: [{ id: 'open', label: 'Open', onAction: () => undefined }]
    })

    expect(chime).toHaveBeenCalledTimes(1)
    expect(notify).not.toHaveBeenCalled()
  })
})

describe('sound-only prediction', () => {
  it('turnDoneNotificationWouldFire is true with no host bridge at all', () => {
    setNativeNotifySoundOnly(true)
    const sessionId = `session-${(counter += 1)}`
    setActiveSessionId(sessionId)

    expect(turnDoneNotificationWouldFire(sessionId)).toBe(true)
  })

  it('agrees with dispatch on a suppressed kind', () => {
    setNativeNotifyKind('turnDone', false)
    setNativeNotifySoundOnly(true)
    const sessionId = `session-${(counter += 1)}`
    setActiveSessionId(sessionId)

    expect(turnDoneNotificationWouldFire(sessionId)).toBe(false)
  })
})
