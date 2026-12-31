import { act, cleanup, render, screen } from '@testing-library/react'
import { MemoryRouter, useLocation, useNavigate } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type * as Gateway from '@/store/gateway'
import { _resetInboxForTests, refreshInbox } from '@/store/inbox'
import type * as NativeNotifications from '@/store/native-notifications'
import { $notifications, clearNotifications } from '@/store/notifications'

import { registerFloatingComposer } from '../chat/composer/floating-target'

import { InboxView } from './index'

const { dispatchNativeNotification, requestGatewayForAgent } = vi.hoisted(() => ({
  dispatchNativeNotification: vi.fn((_alert: { activate?: string }) => true),
  requestGatewayForAgent: vi.fn()
}))

vi.mock('@/store/gateway', async importActual => ({
  ...(await importActual<typeof Gateway>()),
  requestGatewayForAgent
}))

vi.mock('@/store/native-notifications', async importActual => ({
  ...(await importActual<typeof NativeNotifications>()),
  dispatchNativeNotification
}))

let go: ReturnType<typeof useNavigate>

function App() {
  const { pathname, search } = useLocation()
  go = useNavigate()

  return (
    <>
      <output aria-label="path">{pathname + search}</output>
      {pathname === '/inbox' && <InboxView />}
    </>
  )
}

const path = () => screen.getByLabelText('path').textContent

const filed = (...ids: string[]) => ({
  items: ids.map(session_id => ({
    delivered_at: 1_800_000_000,
    job_id: 'job',
    job_name: 'Morning brief',
    preview: 'Three things',
    running: false,
    session_id,
    unread: true
  })),
  unread_count: ids.length
})

/** File results one at a time and return the address each one's alert opens. */
async function alertsFor(...ids: string[]) {
  requestGatewayForAgent.mockResolvedValue(filed())
  await refreshInbox()

  for (let count = 1; count <= ids.length; count += 1) {
    requestGatewayForAgent.mockResolvedValue(filed(...ids.slice(0, count)))
    await refreshInbox()
  }

  return dispatchNativeNotification.mock.calls.map(([alert]) => alert.activate!)
}

beforeEach(() => {
  render(
    <MemoryRouter>
      <App />
    </MemoryRouter>
  )
})

afterEach(() => {
  cleanup()
  clearNotifications()
  _resetInboxForTests()
  dispatchNativeNotification.mockClear()
  requestGatewayForAgent.mockReset()
})

it('opens the result an alert names', async () => {
  const [older] = await alertsFor('older', 'newer')
  await act(async () => void go(older))

  expect(path()).toMatch(/^\/older/)
})

it('moves the keyboard to the opened result, out of the chat beside it', async () => {
  const composers = ['main', 'tile:beside'].map(target => {
    const host = window.document.body.appendChild(window.document.createElement('div'))
    const box = host.appendChild(window.document.createElement('div'))
    host.dataset.composerOwner = target
    box.dataset.slot = 'composer-rich-input'
    box.tabIndex = 0

    return { box, host, unregister: registerFloatingComposer(target, { groupId: target, target: target as 'main' }) }
  })

  const [main, beside] = composers

  try {
    const [alert] = await alertsFor('result')
    beside.box.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }))
    beside.box.focus()
    expect(window.document.activeElement).toBe(beside.box)

    await act(async () => void go(alert))

    expect(window.document.activeElement).toBe(main.box)
  } finally {
    composers.forEach(({ host, unregister }) => {
      unregister()
      host.remove()
    })
  }
})

it('stays on the Inbox with a notice when the result was deleted before the click', async () => {
  const [alert] = await alertsFor('gone')
  requestGatewayForAgent.mockResolvedValue(filed())
  await act(async () => void go(alert))

  expect(path()).toBe('/inbox')
  expect($notifications.get().map(entry => entry.message)).toContain('This result is no longer in the Inbox.')
  expect($notifications.get().map(entry => entry.message)).not.toContain('Three things')
})

it('opens only the last of two alerts clicked, whichever agent answers first', async () => {
  const [first, second] = await alertsFor('first', 'second')
  const answers: Array<() => void> = []
  requestGatewayForAgent.mockImplementation(
    () => new Promise(resolve => answers.push(() => resolve(filed('first', 'second'))))
  )
  await act(async () => void go(first))
  const early = answers.splice(0)
  await act(async () => void go(second))
  await act(async () => answers.forEach(answer => answer()))
  await act(async () => early.forEach(answer => answer()))

  expect(path()).toMatch(/^\/second/)
})
