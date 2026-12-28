// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { RootTooltipProvider } from '@/components/ui/tooltip'
import { en } from '@/i18n/en'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $portalProjectSessions } from '@/store/portal-projects'
import { $sessions, $unreadFinishedSessionIds } from '@/store/session'
import { $sessionDotStateById } from '@/store/session-dot-state'
import { $unreadFinishedMarkers } from '@/store/session-unread'
import { $unreadWriteGuard } from '@/store/session-unread-remote'
import { makeSessionInfo } from '@/test/session-info'

import { PortalSidebarHead, usePortalSidebarSearch } from './portal-sidebar-head'

const save = vi.hoisted(() => vi.fn())
vi.mock('@/hermes', async original => ({ ...(await original<object>()), setSessionUnreadRemote: save }))

function Head() {
  return (
    <RootTooltipProvider>
      <PortalSidebarHead search={usePortalSidebarSearch(() => undefined)} />
    </RootTooltipProvider>
  )
}

const button = () => screen.queryByRole('button', { name: en.sidebar.markAllRead })

const reset = () => {
  $sessions.set([])
  $portalProjectSessions.set({})
  $unreadWriteGuard.set(new Map())
  $unreadFinishedSessionIds.set([])
  $unreadFinishedMarkers.set({})
  clearNotifications()
}

beforeEach(() => {
  reset()
  save.mockReset().mockResolvedValue({ ok: true })
})

afterEach(() => {
  cleanup()
  reset()
})

it('offers Mark all as read for chats marked unread by hand, and clears them on the backend that lists each', async () => {
  const recent = makeSessionInfo({ id: 'recent', profile: 'work', unread: true })
  const older = makeSessionInfo({ connection_id: 'box', id: 'older', profile: 'ops', unread: true })
  render(<Head />)
  expect(button()).toBeNull()

  act(() => {
    $sessions.set([recent, makeSessionInfo({ id: 'read', unread: false })])
    $portalProjectSessions.set({ project: { sessionCount: 1, sessionIds: ['older'], sessions: [older] } } as never)
  })
  expect($sessionDotStateById.get()['recent']).toBe('unread')

  await act(async () => void fireEvent.click(button()!))

  expect(save.mock.calls.map(([id, unread, owner]) => [id, unread, owner.connectionId, owner.profile])).toEqual([
    ['older', false, 'box', 'ops'],
    ['recent', false, undefined, 'work']
  ])
  expect($sessionDotStateById.get()['recent']).toBeUndefined()
  expect(button()).toBeNull()
})

it('puts the dot and the button back, and says so once, when the backend refuses', async () => {
  save.mockRejectedValue(new Error('offline'))
  $sessions.set([makeSessionInfo({ id: 'a', unread: true }), makeSessionInfo({ id: 'b', unread: true })])
  render(<Head />)
  await act(async () => void fireEvent.click(button()!))

  await waitFor(() => expect(button()).not.toBeNull())
  expect($sessions.get().map(row => row.unread)).toEqual([true, true])
  expect($notifications.get()).toHaveLength(1)
})
