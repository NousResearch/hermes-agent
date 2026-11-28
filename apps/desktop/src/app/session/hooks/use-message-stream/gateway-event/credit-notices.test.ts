import { afterEach, expect, it, vi } from 'vitest'

import { dispatchNativeNotification } from '@/store/native-notifications'
import { $notifications, clearNotifications, notify } from '@/store/notifications'

import { handleStatusEvent } from './status'
import type { GatewayEventContext } from './types'

vi.mock('@/store/native-notifications', () => ({ dispatchNativeNotification: vi.fn() }))

function context(sessionId: string, active: boolean, type = 'notification.show', profile = 'default') {
  const payload = { key: 'credits.depleted', kind: 'sticky', level: 'error', text: `✕ paused ${sessionId}` }

  return {
    deps: { queryClient: { invalidateQueries: vi.fn() } },
    event: { connectionId: 'connection-a', payload, profile, session_id: sessionId, type },
    explicitSid: sessionId,
    fromActiveSource: () => profile === 'default',
    isActiveEvent: active,
    payload,
    sessionId
  } as unknown as GatewayEventContext
}

afterEach(() => {
  clearNotifications()
  vi.clearAllMocks()
})

it('does not surface inactive-session or foreign-account credits over the selected chat', () => {
  handleStatusEvent(context('background', false))
  handleStatusEvent(context('foreground', true, 'notification.show', 'other-account'))
  expect($notifications.get()).toEqual([])
  expect(dispatchNativeNotification).not.toHaveBeenCalled()
})

it('clears only the source/session credit toast, including when its owner is no longer focused', () => {
  notify({ id: 'unrelated', message: 'Keep this warning' })
  handleStatusEvent(context('first', true))
  handleStatusEvent(context('second', true))
  expect($notifications.get()).toHaveLength(3)

  handleStatusEvent(context('second', false, 'notification.clear', 'other-account'))
  expect($notifications.get()).toHaveLength(3)
  handleStatusEvent(context('first', false, 'notification.clear'))
  expect($notifications.get().map(n => n.message).sort()).toEqual(['Keep this warning', 'paused second'])
  handleStatusEvent(context('second', true, 'notification.clear'))
  expect($notifications.get().map(n => n.id)).toEqual(['unrelated'])
})

it('keeps genuine foreground depletion visible, deduplicated and bound to its native-notification owner', () => {
  handleStatusEvent(context('foreground', true))
  handleStatusEvent(context('foreground', true))
  expect($notifications.get()).toHaveLength(1)
  expect($notifications.get()[0].message).toBe('paused foreground')
  expect(dispatchNativeNotification).toHaveBeenLastCalledWith(expect.objectContaining({
    global: false,
    sessionId: 'foreground'
  }))
})
