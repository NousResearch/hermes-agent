// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { onBrowserFocusSession, showBrowserNotification } from './browser-notifications'

const created: { onclick: (() => void) | null; options?: NotificationOptions; title: string }[] = []

class FakeNotification {
  static permission: NotificationPermission = 'default'
  static requestPermission = vi.fn(async () => FakeNotification.permission)
  onclick: (() => void) | null = null
  constructor(
    public title: string,
    public options?: NotificationOptions
  ) {
    created.push(this)
  }
  close() {}
}

describe('showBrowserNotification', () => {
  beforeEach(() => {
    created.length = 0
    FakeNotification.requestPermission.mockClear()
    vi.stubGlobal('Notification', FakeNotification)
    vi.stubGlobal('isSecureContext', true)
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('never asks for permission from an event (only a click in Settings may)', () => {
    FakeNotification.permission = 'default'

    expect(showBrowserNotification({ kind: 'approval', sessionId: 's1', title: 'Approval needed' })).toBe(false)
    expect(FakeNotification.requestPermission).not.toHaveBeenCalled()
    expect(created).toHaveLength(0)
  })

  it('opens the notified session through onFocusSession when clicked', () => {
    FakeNotification.permission = 'granted'
    const opened: string[] = []
    const off = onBrowserFocusSession(id => opened.push(id))
    const focus = vi.spyOn(window, 'focus').mockImplementation(() => undefined)

    expect(
      showBrowserNotification({
        focusSessionId: 'stored-1',
        kind: 'approval',
        sessionId: 'rt-1',
        title: 'Approval needed'
      })
    ).toBe(true)
    created[0].onclick?.()

    expect(focus).toHaveBeenCalled()
    expect(opened).toEqual(['stored-1'])
    off()
  })

  it('keys notification tags by (connectionId, profile, sessionId) so local and relayed sessions never collide', () => {
    FakeNotification.permission = 'granted'

    showBrowserNotification({
      connectionId: 'local',
      focusSessionId: 'same-id',
      kind: 'turnDone',
      profile: 'default',
      title: 'Local done'
    })

    showBrowserNotification({
      connectionId: 'mini',
      focusSessionId: 'same-id',
      kind: 'turnDone',
      profile: 'default',
      title: 'Mini default done'
    })

    showBrowserNotification({
      connectionId: 'mini',
      focusSessionId: 'same-id',
      kind: 'turnDone',
      profile: 'research',
      title: 'Mini research done'
    })

    showBrowserNotification({
      connectionId: 'mini',
      focusSessionId: 'same-id',
      kind: 'turnDone',
      profile: 'research',
      title: 'Mini research replay'
    })

    const tags = created.map(entry => entry.options?.tag)
    expect(new Set(tags.slice(0, 3)).size).toBe(3)
    expect(tags[2]).toBe(tags[3])
  })

  it('passes captured (connectionId, profile) through onBrowserFocusSession on click', () => {
    FakeNotification.permission = 'granted'
    const events: { id: string; owner?: { connectionId?: null | string; profile?: null | string } }[] = []
    const off = onBrowserFocusSession((id, owner) => {
      events.push({ id, owner })
    })
    vi.spyOn(window, 'focus').mockImplementation(() => undefined)

    showBrowserNotification({
      connectionId: 'mini',
      focusSessionId: 'same-id',
      kind: 'turnDone',
      profile: 'research',
      title: 'Mini done'
    })
    created[0].onclick?.()

    expect(events).toEqual([{ id: 'same-id', owner: { connectionId: 'mini', profile: 'research' } }])
    off()
  })
})
