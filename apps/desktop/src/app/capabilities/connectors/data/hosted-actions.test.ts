// @vitest-environment jsdom
import { act, renderHook, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { HermesGateway } from '@/api/client'
import { setPrimaryGateway } from '@/store/gateway'
import { $notifications, clearNotifications } from '@/store/notifications'

import { deriveCards } from '../derive'

import { $accountOperations } from './account-operations'
import { useHostedActions } from './hosted-actions'

const [card] = deriveCards({ hosted: [{ connected: false, enabled: true, slug: 'gmail' }], local: [] })
const url = 'https://signin.test/gmail'

function connect() {
  const gateway = new HermesGateway()
  const request = vi.spyOn(gateway, 'request').mockResolvedValue({
    deadline_at: 10,
    op_id: 'op',
    seq: 1,
    settled: false,
    targets: [{ connect_url: url, kind: 'connector', name: 'gmail', state: 'initiated' }]
  })
  setPrimaryGateway(gateway)
  const { result } = renderHook(() => useHostedActions('default', []))

  return { request, start: () => result.current.startConnect(card, false) }
}

function browser() {
  document.documentElement.dataset.hermesDesktopHost = 'browser'
  const tab = { close: vi.fn(), closed: false, location: { href: '' }, opener: window }
  const open = vi.fn(() => tab)
  vi.stubGlobal('open', open)

  return { ...connect(), open, tab }
}

afterEach(() => {
  vi.useRealTimers()
  delete document.documentElement.dataset.hermesDesktopHost
  setPrimaryGateway(null)
  $accountOperations.set({})
  clearNotifications()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

it('opens a detached tab during the click and sends that tab to the sign-in page', async () => {
  const { open, start, tab } = browser()

  await act(async () => {
    const pending = start()
    expect(open).toHaveBeenCalledWith('', '_blank')
    expect(tab.opener).toBeNull()
    expect(tab.location.href).toBe('')
    await pending
  })
  expect(tab.location.href).toBe(url)
  expect(tab.close).not.toHaveBeenCalled()
  expect(open).toHaveBeenCalledTimes(1)
})

it('explains how to allow a blocked tab before starting a sign-in', async () => {
  const { request, start } = browser()
  vi.stubGlobal('open', () => null)

  await act(start)
  expect($notifications.get().map(notice => notice.message)).toEqual([
    'Your browser blocked the sign-in tab. Allow pop-ups for this site, then try again.'
  ])
  expect(request).not.toHaveBeenCalled()
})

it('keeps the tab open until a link that is still being prepared is ready', async () => {
  vi.useFakeTimers()
  const { request, start, tab } = browser()
  const reply = (seq: number, state: string, connect_url: null | string) => ({
    deadline_at: 10,
    op_id: 'op',
    seq,
    settled: false,
    targets: [{ connect_url, kind: 'connector', name: 'gmail', state }]
  })
  request
    .mockResolvedValueOnce(reply(1, 'pending', null))
    .mockResolvedValueOnce(reply(1, 'pending', null))
    .mockResolvedValueOnce(reply(2, 'initiated', url))

  await act(start)
  expect([tab.location.href, tab.close.mock.calls.length]).toEqual(['', 0])
  await act(() => vi.advanceTimersByTimeAsync(5000))
  expect([tab.location.href, tab.close.mock.calls.length]).toEqual([url, 0])
  expect(request).toHaveBeenCalledTimes(3)
  expect($notifications.get()).toEqual([])
})

it.each([
  ['closes the tab when the sign-in fails before it has a link', 'failed', null, 1],
  ['gives up a sign-in whose late link is not safe', 'initiated', 'javascript:alert(1)', 1]
])('%s', async (_, state, connect_url, closed) => {
  const { request, start, tab } = browser()
  const target = { connect_url: null, kind: 'connector', name: 'gmail', state: 'pending' }
  const reply = { deadline_at: 10, op_id: 'op', seq: 1, settled: false, targets: [target] }
  request
    .mockResolvedValueOnce(reply)
    .mockResolvedValueOnce({ ...reply, seq: 2, targets: [{ ...target, connect_url, state }] })

  await act(start)
  await waitFor(() => expect(tab.close).toHaveBeenCalledTimes(closed))
  expect(tab.location.href).toBe('')
  await waitFor(() => expect($notifications.get()).toHaveLength(connect_url ? 1 : 0))
})

it('reports a reply that can never have a link, and an account already connected is not one', async () => {
  const { request, start, tab } = browser()
  const connected = { connect_url: null, kind: 'connector', name: 'gmail', state: 'connected' }
  request
    .mockResolvedValueOnce({ op_id: 'done', settled: true, targets: [connected] })
    .mockResolvedValueOnce({ op_id: 'none', settled: false, targets: [] })

  await act(start)
  expect([tab.close.mock.calls.length, $notifications.get().length]).toEqual([1, 0])
  await act(start)
  expect([tab.close.mock.calls.length, $notifications.get().length]).toEqual([2, 1])
})

it('closes the blank tab on failure or when there is no safe sign-in link', async () => {
  const { request, start, tab } = browser()
  request
    .mockRejectedValueOnce(new Error('offline'))
    .mockResolvedValueOnce({ op_id: 'none', targets: [] })
    .mockResolvedValueOnce({ op_id: 'unsafe', targets: [{ name: 'gmail', connect_url: 'javascript:alert(1)' }] })

  await act(start)
  await act(start)
  await act(start)
  expect(tab.location.href).toBe('')
  expect(tab.close).toHaveBeenCalledTimes(3)
  expect(Object.keys($accountOperations.get())).not.toContain('unsafe')
})

it('gives the sign-in up when its tab was closed before the page was ready', async () => {
  const { start, tab } = browser()

  await act(async () => {
    const pending = start()
    tab.closed = true
    await pending
  })
  expect(tab.location.href).toBe('')
  expect($accountOperations.get()).toEqual({})
  expect($notifications.get()).toHaveLength(1)
})

it('hands a native sign-in to the desktop bridge without opening a tab', async () => {
  const openExternal = vi.fn()
  const open = vi.fn()
  vi.stubGlobal('hermesDesktop', { openExternal })
  vi.stubGlobal('open', open)

  await act(connect().start)
  expect(openExternal).toHaveBeenCalledWith(url)
  expect(open).not.toHaveBeenCalled()
})
