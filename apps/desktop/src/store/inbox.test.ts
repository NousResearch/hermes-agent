import { atom, type WritableAtom } from 'nanostores'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const { dispatchNativeNotification, notify, requestGatewayForAgent } = vi.hoisted(() => ({
  dispatchNativeNotification: vi.fn(),
  notify: vi.fn(),
  requestGatewayForAgent: vi.fn()
}))

vi.mock('@/app/routes', () => ({ INBOX_ROUTE: '/inbox' }))
vi.mock('@/store/connections', () => ({ $activeConnectionId: atom<null | string>('local') }))
vi.mock('@/store/gateway', () => ({ requestGatewayForAgent }))
vi.mock('@/store/profile', () => ({
  $activeGatewayProfile: atom('default'),
  $profiles: atom([]),
  $sessionListProfileScope: atom('__all__'),
  ALL_PROFILES: '__all__'
}))
vi.mock('@/store/session', () => ({ $gatewayState: atom('open') }))
vi.mock('@/store/native-notifications', () => ({ dispatchNativeNotification }))
vi.mock('@/store/notifications', () => ({ notify }))

import { $activeConnectionId as activeConnectionId } from '@/store/connections'
import { $fleetRoster } from '@/store/fleet-roster'
import { notifySessionsChanged } from '@/store/live-sync'
import { $activeGatewayProfile, $profiles, $sessionListProfileScope, ALL_PROFILES } from '@/store/profile'
import { $gatewayState } from '@/store/session'
import type { ProfileInfo } from '@/types/hermes'

import {
  $inboxAvailable,
  $inboxItems,
  $inboxLoaded,
  $inboxLoadError,
  $inboxUnreadCount,
  _resetInboxForTests,
  type InboxItem,
  markInboxItemRead,
  refreshInbox,
  watchInbox
} from './inbox'

// The real atom is read-only; the mock above is writable so tests can switch source.
const $activeConnectionId = activeConnectionId as WritableAtom<null | string>
const listScope = $sessionListProfileScope as WritableAtom<string>

const item = (id: string, over: Partial<InboxItem> = {}): InboxItem => ({
  delivered_at: 1_700_000_000,
  job_id: `job-${id}`,
  job_name: `Job ${id}`,
  preview: `result ${id}`,
  running: false,
  session_id: id,
  unread: true,
  ...over
})

function serveList(items: InboxItem[]) {
  requestGatewayForAgent.mockImplementationOnce(async () => ({
    items,
    unread_count: items.filter(entry => entry.unread).length
  }))
}

beforeEach(() => {
  $profiles.set([])
  $fleetRoster.set(null)
  listScope.set(ALL_PROFILES)
  $activeConnectionId.set('local')
  $activeGatewayProfile.set('default')
  $gatewayState.set('open')
  _resetInboxForTests()
  dispatchNativeNotification.mockReset()
  notify.mockReset()
  requestGatewayForAgent.mockReset()
})

const setProfiles = (...names: string[]) => $profiles.set(names.map(name => ({ name })) as ProfileInfo[])

describe('inbox store', () => {
  it('merges visible owners once on this connection, keeping same-id reads and rollbacks separate', async () => {
    $activeConnectionId.set('lab')
    setProfiles('default', 'work', 'alias', 'parked')
    const source = { connectionId: 'lab', connectionKind: 'remote' as const, connectionLabel: 'Lab' }
    $fleetRoster.set({
      agents: [
        { ...source, handle: 'alias', profile: 'alias', targetProfile: 'work' },
        { ...source, handle: 'parked', profile: 'parked', reachable: false },
        { ...source, connectionId: 'other', handle: 'other', profile: 'other' }
      ],
      sources: []
    })
    requestGatewayForAgent.mockImplementation(async (_, profile) => ({
      items: [item('twin', { delivered_at: profile === 'work' ? 20 : 10, job_name: profile })],
      unread_count: 1
    }))
    await refreshInbox()
    expect($inboxItems.get().map(row => row.job_name)).toEqual(['work', 'default'])
    expect(requestGatewayForAgent).toHaveBeenCalledTimes(2)
    expect($inboxUnreadCount.get()).toBe(2)
    const [work, home] = $inboxItems.get()
    expect(work.key).not.toBe(home.key)
    await markInboxItemRead(work)
    expect(requestGatewayForAgent).toHaveBeenLastCalledWith('lab', 'work', 'inbox.read', {
      read: true,
      session_id: 'twin'
    })
    await refreshInbox()
    expect($inboxItems.get().map(row => row.unread)).toEqual([false, true])
    expect($inboxUnreadCount.get()).toBe(1)
    requestGatewayForAgent.mockRejectedValueOnce(new Error('refused'))
    await expect(markInboxItemRead(work, false)).rejects.toThrow('refused')
    expect(requestGatewayForAgent).toHaveBeenLastCalledWith('lab', 'work', 'inbox.read', {
      read: false,
      session_id: 'twin'
    })
    expect($inboxUnreadCount.get()).toBe(1)
  })

  it('baselines newly listed owners, refreshes their changes, and drops them in single-profile scope', async () => {
    vi.useFakeTimers()
    setProfiles('default')
    let running = true
    requestGatewayForAgent.mockImplementation(async (_, profile) => ({
      items: [item('twin', { job_name: profile, running: profile === 'work' && running })],
      unread_count: 1
    }))
    const stop = watchInbox()
    try {
      await vi.advanceTimersByTimeAsync(0)
      setProfiles('default', 'work')
      await vi.advanceTimersByTimeAsync(0)
      expect($inboxUnreadCount.get()).toBe(2)
      expect(notify).not.toHaveBeenCalled()
      $activeGatewayProfile.set('work')
      expect($inboxUnreadCount.get()).toBe(2)
      $activeGatewayProfile.set('default')
      requestGatewayForAgent.mockClear()
      running = false
      notifySessionsChanged({ profiles: ['work'] }, { connectionId: 'other' })
      await vi.advanceTimersByTimeAsync(1500)
      expect(requestGatewayForAgent).not.toHaveBeenCalled()
      notifySessionsChanged({ profiles: ['work'] }, { connectionId: 'local' })
      await vi.advanceTimersByTimeAsync(1500)
      expect(requestGatewayForAgent.mock.calls.map(call => call[1])).toEqual(['work'])
      expect(notify).toHaveBeenCalledWith(expect.objectContaining({ title: 'work' }))
      requestGatewayForAgent.mockClear()
      listScope.set('default')
      expect($inboxUnreadCount.get()).toBe(1)
      await vi.advanceTimersByTimeAsync(0)
      expect(requestGatewayForAgent.mock.calls.map(call => call[1])).toEqual(['default'])
    } finally {
      stop()
      vi.useRealTimers()
    }
  })

  it('keeps healthy pages when one owner fails and never replays a recovered baseline', async () => {
    setProfiles('default', 'work')
    requestGatewayForAgent.mockRejectedValueOnce(new Error('unknown method'))
    serveList([item('work')])
    await refreshInbox()
    expect($inboxAvailable.get()).toBe(true)
    expect($inboxUnreadCount.get()).toBe(1)
    serveList([item('home')])
    requestGatewayForAgent.mockRejectedValueOnce(new Error('offline'))
    await refreshInbox()
    expect($inboxUnreadCount.get()).toBe(2)
    expect(notify).not.toHaveBeenCalled()
  })

  it('bounds concurrent list requests and drains the queue', async () => {
    const profiles = Array.from({ length: 12 }, (_, i) => `agent-${i}`)
    setProfiles(...profiles)
    let active = 0
    let peak = 0
    requestGatewayForAgent.mockImplementation(async (_, profile) => {
      peak = Math.max(peak, ++active)
      await Promise.resolve()
      active--
      return { items: [item(profile)], unread_count: 1 }
    })
    await refreshInbox()
    expect(peak).toBeLessThanOrEqual(4)
    expect($inboxUnreadCount.get()).toBe(profiles.length)
  })

  it('shows responsive owners without waiting for a slow one, discarding late replies after a round trip', async () => {
    setProfiles('default', 'work')
    let release!: () => void
    requestGatewayForAgent.mockImplementationOnce(
      () => new Promise(resolve => (release = () => resolve({ items: [item('late')], unread_count: 1 })))
    )
    serveList([item('fast')])
    const pending = refreshInbox()
    await vi.waitFor(() => expect($inboxItems.get().map(row => row.session_id)).toEqual(['fast']))
    $activeConnectionId.set('other')
    requestGatewayForAgent.mockResolvedValue({ items: [], unread_count: 0 })
    await refreshInbox()
    $activeConnectionId.set('local')
    await refreshInbox()
    release()
    await pending
    expect($inboxItems.get()).toEqual([])
    expect(notify).not.toHaveBeenCalled()
  })

  it('notifies only for unread runs that finish after the first list (the baseline)', async () => {
    // Launch: two unread results already waiting, one run still going.
    serveList([item('a'), item('b'), item('c', { running: true })])
    await refreshInbox()

    expect($inboxAvailable.get()).toBe(true)
    expect($inboxUnreadCount.get()).toBe(3)
    expect(notify).not.toHaveBeenCalled()
    expect(dispatchNativeNotification).not.toHaveBeenCalled()

    // c finishes and d lands; a and b are still listed and must not re-announce.
    serveList([item('d'), item('c'), item('a'), item('b')])
    await refreshInbox()

    expect(notify).toHaveBeenCalledTimes(1)
    expect(notify.mock.calls[0][0].message).toContain('Open the Inbox')
    expect(dispatchNativeNotification).toHaveBeenCalledTimes(1)
    expect(dispatchNativeNotification.mock.calls[0][0]).toMatchObject({
      activate: '/inbox',
      global: true,
      kind: 'inbox'
    })

    // The same list again is not news.
    serveList([item('d'), item('c'), item('a'), item('b')])
    await refreshInbox()

    expect(notify).toHaveBeenCalledTimes(1)
  })

  it('rolls an optimistic read back when inbox.read fails, and keeps it through a stale page', async () => {
    serveList([item('a'), item('b')])
    await refreshInbox()

    requestGatewayForAgent.mockRejectedValueOnce(new Error('boom'))
    await expect(markInboxItemRead($inboxItems.get()[0])).rejects.toThrow('boom')

    expect($inboxItems.get().find(entry => entry.session_id === 'a')?.unread).toBe(true)
    expect($inboxUnreadCount.get()).toBe(2)

    // A successful read whose ack races an older list page that still says unread.
    let ack!: () => void
    requestGatewayForAgent.mockImplementationOnce(() => new Promise(resolve => (ack = () => resolve({}))))
    const write = markInboxItemRead($inboxItems.get()[0])

    expect($inboxUnreadCount.get()).toBe(1)

    serveList([item('a'), item('b')])
    await refreshInbox()

    expect($inboxItems.get().find(entry => entry.session_id === 'a')?.unread).toBe(false)
    expect($inboxUnreadCount.get()).toBe(1)
    ack()
    await write
    expect(requestGatewayForAgent).toHaveBeenCalledWith('local', 'default', 'inbox.read', {
      read: true,
      session_id: 'a'
    })
  })

  it('keeps Inbox and Retry reachable while a new scope loads and after a transient failure', async () => {
    serveList([item('old')])
    await refreshInbox()
    $activeConnectionId.set('lab')
    requestGatewayForAgent.mockRejectedValueOnce(new Error('socket hang up'))
    const pending = refreshInbox()
    expect($inboxItems.get()).toEqual([])
    expect($inboxUnreadCount.get()).toBe(0)
    expect($inboxAvailable.get()).toBe(true)
    await pending
    expect($inboxLoaded.get()).toBe(false)
    expect($inboxLoadError.get()).toBe(true)
    expect($inboxAvailable.get()).toBe(true)
  })

  it('hides the inbox on a backend without inbox.list, with no error toast', async () => {
    serveList([item('a')])
    await refreshInbox()
    expect($inboxAvailable.get()).toBe(true)

    requestGatewayForAgent.mockRejectedValueOnce(Object.assign(new Error('unknown method'), { code: -32601 }))
    await refreshInbox()

    expect($inboxAvailable.get()).toBe(false)
    expect($inboxItems.get()).toEqual([])
    expect($inboxUnreadCount.get()).toBe(0)
    expect(notify).not.toHaveBeenCalled()
  })

  it('coalesces refreshes requested while one is in flight into a single follow-up', async () => {
    let release!: () => void
    requestGatewayForAgent.mockImplementationOnce(
      () => new Promise(resolve => (release = () => resolve({ items: [], unread_count: 0 })))
    )
    serveList([item('a')])

    const first = refreshInbox()
    void refreshInbox()
    void refreshInbox()
    release()
    await first

    expect(requestGatewayForAgent).toHaveBeenCalledTimes(2)
    expect($inboxItems.get().map(entry => entry.session_id)).toEqual(['a'])
  })

  it('routes inbox.list and inbox.read through the active connection, not the profile name alone', async () => {
    $activeConnectionId.set('homelab')
    $activeGatewayProfile.set('marina')
    serveList([item('a')])
    await refreshInbox()
    requestGatewayForAgent.mockResolvedValueOnce({})
    await markInboxItemRead($inboxItems.get()[0])

    expect(requestGatewayForAgent).toHaveBeenNthCalledWith(1, 'homelab', 'marina', 'inbox.list', { limit: 200 })
    expect(requestGatewayForAgent).toHaveBeenNthCalledWith(2, 'homelab', 'marina', 'inbox.read', {
      read: true,
      session_id: 'a'
    })
  })

  it('drops the old scope at once on a switch, and its late reply neither paints nor announces', async () => {
    serveList([item('a')])
    const stop = watchInbox()
    await vi.waitFor(() => expect($inboxItems.get()).toHaveLength(1))

    let releaseA!: () => void
    requestGatewayForAgent.mockImplementationOnce(
      () => new Promise(resolve => (releaseA = () => resolve({ items: [item('late'), item('a')], unread_count: 2 })))
    )
    const pending = refreshInbox()

    serveList([item('b')])
    $activeGatewayProfile.set('work')

    expect($inboxItems.get()).toEqual([])
    expect($inboxUnreadCount.get()).toBe(0)

    await vi.waitFor(() => expect($inboxItems.get().map(entry => entry.session_id)).toEqual(['b']))
    releaseA()
    await pending

    expect(notify).not.toHaveBeenCalled()
    expect($inboxItems.get().map(entry => entry.session_id)).toEqual(['b'])
    stop()
  })

  it('asks for the whole server window so every counted unread run is listed', async () => {
    serveList([item('a')])
    await refreshInbox()

    expect(requestGatewayForAgent).toHaveBeenCalledWith('local', 'default', 'inbox.list', { limit: 200 })
  })

  it('flags a failed first load (not a missing method) and clears it once a list lands', async () => {
    requestGatewayForAgent.mockRejectedValueOnce(new Error('socket hang up'))
    await refreshInbox()

    expect($inboxLoaded.get()).toBe(false)
    expect($inboxLoadError.get()).toBe(true)

    serveList([item('a')])
    await refreshInbox()

    expect($inboxLoaded.get()).toBe(true)
    expect($inboxLoadError.get()).toBe(false)

    // A failure after a landed list keeps the list and raises no error state.
    requestGatewayForAgent.mockRejectedValueOnce(new Error('socket hang up'))
    await refreshInbox()
    expect($inboxLoadError.get()).toBe(false)
    expect($inboxItems.get()).toHaveLength(1)
  })
})
