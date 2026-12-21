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
vi.mock('@/store/profile', () => ({ $activeGatewayProfile: atom('default'), $profiles: atom([]) }))
vi.mock('@/store/session', () => ({ $gatewayState: atom('open') }))
vi.mock('@/store/native-notifications', () => ({ dispatchNativeNotification }))
vi.mock('@/store/notifications', () => ({ notify }))

import { $activeConnectionId as activeConnectionId } from '@/store/connections'
import { $sessionsChangeNotice, $sessionsChangeTick } from '@/store/live-sync'
import { $activeGatewayProfile, $profiles as profilesAtom } from '@/store/profile'
import { $gatewayState } from '@/store/session'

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
const $profiles = profilesAtom as unknown as WritableAtom<{ name: string }[]>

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
  $activeConnectionId.set('local')
  $activeGatewayProfile.set('default')
  $gatewayState.set('open')
  _resetInboxForTests()
  $profiles.set([])
  dispatchNativeNotification.mockReset()
  notify.mockReset()
  requestGatewayForAgent.mockReset()
})

describe('inbox store', () => {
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
    await expect(markInboxItemRead('a')).rejects.toThrow('boom')

    expect($inboxItems.get().find(entry => entry.session_id === 'a')?.unread).toBe(true)
    expect($inboxUnreadCount.get()).toBe(2)

    // A successful read whose ack races an older list page that still says unread.
    let ack!: () => void
    requestGatewayForAgent.mockImplementationOnce(() => new Promise(resolve => (ack = () => resolve({}))))
    const write = markInboxItemRead('a')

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
    await markInboxItemRead('a')

    expect(requestGatewayForAgent).toHaveBeenNthCalledWith(1, 'homelab', 'marina', 'inbox.list', {
      kinds: ['run', 'message'],
      limit: 200
    })
    expect(requestGatewayForAgent).toHaveBeenNthCalledWith(2, 'homelab', 'marina', 'inbox.read', {
      read: true,
      session_id: 'a'
    })
  })

  it('drops the old scope at once on a switch, and its late reply neither paints nor announces', async () => {
    const stop = watchInbox()
    serveList([item('a')])
    await refreshInbox()
    expect($inboxItems.get()).toHaveLength(1)

    let releaseA!: () => void
    requestGatewayForAgent.mockImplementationOnce(
      () => new Promise(resolve => (releaseA = () => resolve({ items: [item('late'), item('a')], unread_count: 2 })))
    )
    const pending = refreshInbox()

    $activeGatewayProfile.set('work')

    expect($inboxItems.get()).toEqual([])
    expect($inboxUnreadCount.get()).toBe(0)

    serveList([item('b')])
    releaseA()
    await pending

    expect(notify).not.toHaveBeenCalled()
    expect($inboxItems.get().map(entry => entry.session_id)).toEqual(['b'])
    stop()
  })

  it('asks for the whole server window so every counted unread run is listed', async () => {
    serveList([item('a')])
    await refreshInbox()

    expect(requestGatewayForAgent).toHaveBeenCalledWith('local', 'default', 'inbox.list', {
      kinds: ['run', 'message'],
      limit: 200
    })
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

  it("lists every profile's messages beside the active runs, each read through its own profile", async () => {
    // Main Hermes posted a wake into its chat; a bot's routine result landed in its Bot Chat.
    $profiles.set([{ name: 'default' }, { name: 'weatherbot' }])
    const wake = item('bot-chat', {
      delivered_at: 1_700_000_300,
      headline: 'Dana needs your signature by 5pm',
      job_name: 'Dana needs your signature by 5pm',
      kind: 'message',
      message_id: 42,
      record_id: 'r1',
      source: 'Watching gmail'
    })
    const routine = item('wb-chat', { delivered_at: 1_700_000_200, kind: 'message', message_id: 7, record_id: 'r2' })
    requestGatewayForAgent.mockImplementation(async (_connection, profile, _method, params) =>
      profile === 'default'
        ? { items: [item('run-1'), wake], unread_count: 2 }
        : { items: (params as { kinds: string[] }).kinds.includes('message') ? [routine] : [], unread_count: 1 }
    )
    await refreshInbox()

    expect(requestGatewayForAgent).toHaveBeenCalledWith('local', 'weatherbot', 'inbox.list', {
      kinds: ['message'],
      limit: 200
    })
    expect($inboxItems.get().map(entry => [entry.kind ?? 'run', entry.profile, entry.session_id])).toEqual([
      ['message', 'default', 'bot-chat'],
      ['message', 'weatherbot', 'wb-chat'],
      ['run', undefined, 'run-1']
    ])
    expect($inboxUnreadCount.get()).toBe(3)

    requestGatewayForAgent.mockReset()
    requestGatewayForAgent.mockResolvedValue({ record_id: 'r2', session_id: 'wb-chat', unread: false })
    await markInboxItemRead($inboxItems.get()[1])
    expect(requestGatewayForAgent).toHaveBeenCalledWith('local', 'weatherbot', 'inbox.read', {
      kind: 'message',
      read: true,
      record_id: 'r2',
      session_id: 'wb-chat'
    })
    expect($inboxUnreadCount.get()).toBe(2)
  })

  it('lists runs exactly as before on an older backend that refuses kinds', async () => {
    $profiles.set([{ name: 'default' }, { name: 'weatherbot' }])
    requestGatewayForAgent.mockImplementationOnce(async () => {
      throw Object.assign(new Error('invalid_params: kinds'), { code: 4001 })
    })
    serveList([item('run-1')])
    await refreshInbox()

    expect(requestGatewayForAgent).toHaveBeenLastCalledWith('local', 'default', 'inbox.list', { limit: 200 })
    expect(requestGatewayForAgent).toHaveBeenCalledTimes(2) // never asks the other profiles
    expect($inboxItems.get().map(entry => entry.session_id)).toEqual(['run-1'])
  })

  it("refreshes on another profile's change notice and when the profile roster changes", async () => {
    vi.useFakeTimers()

    try {
      $profiles.set([{ name: 'default' }])
      requestGatewayForAgent.mockImplementation(async () => ({ items: [], unread_count: 0 }))
      const stop = watchInbox({ announce: false })

      await vi.advanceTimersByTimeAsync(2_000)
      const calls = () => requestGatewayForAgent.mock.calls.length
      const before = calls()

      // A profile appears: its messages are now listed, so the list is read again.
      $profiles.set([{ name: 'default' }, { name: 'weatherbot' }])
      await vi.advanceTimersByTimeAsync(2_000)
      expect(calls()).toBeGreaterThan(before)
      expect(requestGatewayForAgent.mock.calls.some(call => call[1] === 'weatherbot')).toBe(true)

      // A change scoped to weatherbot alone (not the active profile) still refreshes the Inbox.
      const afterRoster = calls()
      const tick = $sessionsChangeTick.get() + 1

      $sessionsChangeNotice.set({
        changes: null,
        connectionId: 'local',
        fullRefresh: false,
        profiles: ['weatherbot'],
        tick
      })
      $sessionsChangeTick.set(tick)
      await vi.advanceTimersByTimeAsync(2_000)
      expect(calls()).toBeGreaterThan(afterRoster)

      // One for a profile this window does not list changes nothing.
      const afterOther = calls()
      const unrelated = tick + 1

      $sessionsChangeNotice.set({
        changes: null,
        connectionId: 'local',
        fullRefresh: false,
        profiles: ['not-listed'],
        tick: unrelated
      })
      $sessionsChangeTick.set(unrelated)
      await vi.advanceTimersByTimeAsync(2_000)
      expect(calls()).toBe(afterOther)
      stop()
    } finally {
      vi.useRealTimers()
    }
  })

  it("re-reads only the profile a change names, and a profile whose read fails keeps what it showed", async () => {
    vi.useFakeTimers()

    try {
      $profiles.set([{ name: 'default' }, { name: 'weatherbot' }, { name: 'notesbot' }])
      const routine = item('wb-chat', { kind: 'message', message_id: 7, record_id: 'r2' })
      let weatherbotDown = false
      requestGatewayForAgent.mockImplementation(async (_connection, profile) => {
        if (profile === 'weatherbot' && weatherbotDown) {
          throw new Error('socket hang up')
        }

        return profile === 'weatherbot' ? { items: [routine], unread_count: 1 } : { items: [], unread_count: 0 }
      })
      const stop = watchInbox({ announce: false })

      await vi.advanceTimersByTimeAsync(2_000)
      expect($inboxUnreadCount.get()).toBe(1)
      requestGatewayForAgent.mockClear()

      const tickFor = (profiles: string[]) => {
        const tick = $sessionsChangeTick.get() + 1

        $sessionsChangeNotice.set({ changes: null, connectionId: 'local', fullRefresh: false, profiles, tick })
        $sessionsChangeTick.set(tick)
      }

      // A burst of changes in weatherbot alone: one read of weatherbot, none of the others.
      tickFor(['weatherbot'])
      tickFor(['weatherbot'])
      await vi.advanceTimersByTimeAsync(2_000)
      expect(requestGatewayForAgent.mock.calls.map(call => call[1])).toEqual(['weatherbot'])

      // Its next read fails: its message and unread count stay instead of dropping to zero.
      weatherbotDown = true
      requestGatewayForAgent.mockClear()
      tickFor(['weatherbot'])
      await vi.advanceTimersByTimeAsync(2_000)
      expect(requestGatewayForAgent.mock.calls.map(call => call[1])).toEqual(['weatherbot'])
      expect($inboxItems.get().map(entry => [entry.profile, entry.session_id])).toEqual([['weatherbot', 'wb-chat']])
      expect($inboxUnreadCount.get()).toBe(1)
      stop()
    } finally {
      vi.useRealTimers()
    }
  })

  it('a change landing while a full read is in flight is read once after it, never painted under it', async () => {
    $profiles.set([{ name: 'default' }, { name: 'weatherbot' }])
    const routine = (unread: boolean) =>
      item('wb-chat', { kind: 'message', message_id: 7, record_id: 'r2', unread })
    let releaseFirst!: () => void
    let weatherbotReads = 0
    requestGatewayForAgent.mockImplementation(async (_connection, profile) => {
      if (profile === 'default') {
        return { items: [], unread_count: 0 }
      }

      weatherbotReads += 1

      if (weatherbotReads === 1) {
        // The full read's weatherbot answer is the older one and lands last of its own read.
        await new Promise<void>(resolve => (releaseFirst = resolve))

        return { items: [routine(true)], unread_count: 1 }
      }

      return { items: [routine(false)], unread_count: 0 }
    })

    const full = refreshInbox()
    await vi.waitFor(() => expect(weatherbotReads).toBe(1))
    void refreshInbox(['weatherbot']) // weatherbot changed meanwhile
    releaseFirst()
    await full

    expect(requestGatewayForAgent.mock.calls.map(call => call[1])).toEqual(['default', 'weatherbot', 'weatherbot'])
    // The newer answer wins: the older in-flight one never overwrites it.
    expect($inboxItems.get().map(entry => entry.unread)).toEqual([false])
    expect($inboxUnreadCount.get()).toBe(0)
  })

  it("never announces a profile's existing backlog: its first good list is its baseline, however late", async () => {
    $profiles.set([{ name: 'default' }, { name: 'weatherbot' }])
    const message = (profile: string, id: string, at: number) =>
      item(`${profile}-${id}`, { delivered_at: at, kind: 'message', message_id: at, record_id: id })
    const lists: Record<string, InboxItem[] | 'down'> = { default: [], weatherbot: 'down' }
    requestGatewayForAgent.mockImplementation(async (_connection, profile) => {
      const list = lists[profile as string] ?? []

      if (list === 'down') {
        throw new Error('socket hang up')
      }

      return { items: list, unread_count: list.filter(entry => entry.unread).length }
    })

    await refreshInbox() // weatherbot's first read fails
    lists.weatherbot = [message('weatherbot', 'old', 1)]
    await refreshInbox() // its first good list: what was waiting is not news
    expect(notify).not.toHaveBeenCalled()

    $profiles.set([{ name: 'default' }, { name: 'weatherbot' }, { name: 'notesbot' }])
    lists.notesbot = [message('notesbot', 'old', 2)]
    await refreshInbox() // a profile that joined the roster later: the same
    expect(notify).not.toHaveBeenCalled()
    expect($inboxUnreadCount.get()).toBe(2)

    lists.weatherbot = [message('weatherbot', 'new', 3), message('weatherbot', 'old', 1)]
    await refreshInbox() // only what arrived after a profile's baseline is news
    expect(notify).toHaveBeenCalledTimes(1)
    expect(dispatchNativeNotification.mock.calls[0][0].tag).toBe('inbox:message:weatherbot:new')
  })
})
