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
vi.mock('@/store/profile', () => ({ $activeGatewayProfile: atom('default') }))
vi.mock('@/store/session', () => ({
  $gatewayState: atom('open'),
  $messagingSessions: atom<Array<{ _lineage_ids?: string[]; id: string; source?: string }>>([]),
  $sessions: atom<Array<{ _lineage_ids?: string[]; id: string; source?: string }>>([]),
  sessionMatchesStoredId: (row: { _lineage_ids?: string[]; id: string }, id: string) =>
    row.id === id || Boolean(row._lineage_ids?.includes(id))
}))
vi.mock('@/store/native-notifications', () => ({ dispatchNativeNotification }))
vi.mock('@/store/notifications', () => ({ notify }))

import { $activeConnectionId as activeConnectionId } from '@/store/connections'
import { $changeEventsAvailable, notifySessionsChanged, resetLiveSync } from '@/store/live-sync'
import { $activeGatewayProfile } from '@/store/profile'
import { $gatewayState, $sessions } from '@/store/session'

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
    expect(dispatchNativeNotification.mock.calls[0][0]).toMatchObject({ activate: '/inbox', global: true, kind: 'inbox' })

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

    expect(requestGatewayForAgent).toHaveBeenNthCalledWith(1, 'homelab', 'marina', 'inbox.list', { limit: 200 })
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

  it('skips inbox.list for known non-cron sessions, still refreshes for cron/inbox/unknown ids, and caps bursts', async () => {
    vi.useFakeTimers()
    vi.setSystemTime(100_000)
    resetLiveSync()
    $changeEventsAvailable.set(true)
    const sessionsAtom = $sessions as WritableAtom<Array<{ id: string; source?: string }>>
    sessionsAtom.set([
      { id: 'chat-1', source: 'cli' },
      { id: 'cron-1', source: 'cron' }
    ])
    serveList([item('inbox-1')])
    const stop = watchInbox()
    await vi.advanceTimersByTimeAsync(0)
    requestGatewayForAgent.mockClear()

    try {
      // 30 2s ticks for known non-cron chat-1 -> 0 inbox.list calls (was 30).
      for (let i = 1; i <= 30; i++) {
        notifySessionsChanged(
          { broadcast_id: `nc-${i}`, changes: [{ profile: 'default', seq: i, session_ids: ['chat-1'], tree_changed: false }], profiles: ['default'] },
          { connectionId: 'local', replayEpoch: 'ep-1' }
        )
        await vi.advanceTimersByTimeAsync(2_000)
      }
      expect(requestGatewayForAgent).not.toHaveBeenCalled()

      // Known cron session -> refreshes after 1.5s coalesce.
      serveList([item('inbox-1')])
      notifySessionsChanged(
        { broadcast_id: 'cr-1', changes: [{ profile: 'default', seq: 31, session_ids: ['cron-1'], tree_changed: false }], profiles: ['default'] },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
      await vi.advanceTimersByTimeAsync(1_600)
      expect(requestGatewayForAgent).toHaveBeenCalledTimes(1)

      // Existing inbox item updated on another device (even if also in $sessions as cli) -> refreshes.
      requestGatewayForAgent.mockClear()
      sessionsAtom.set([...sessionsAtom.get(), { id: 'inbox-1', source: 'cli' }])
      serveList([item('inbox-1', { unread: false })])
      notifySessionsChanged(
        { broadcast_id: 'ib-1', changes: [{ profile: 'default', seq: 32, session_ids: ['inbox-1'], tree_changed: false }], profiles: ['default'] },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
      await vi.advanceTimersByTimeAsync(5_100)
      expect(requestGatewayForAgent).toHaveBeenCalledTimes(1)

      // Unknown id (brand-new cron run not yet in $sessions) -> refreshes.
      requestGatewayForAgent.mockClear()
      serveList([item('inbox-1'), item('new-cron')])
      notifySessionsChanged(
        { broadcast_id: 'uk-1', changes: [{ profile: 'default', seq: 33, session_ids: ['new-cron'], tree_changed: false }], profiles: ['default'] },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
      await vi.advanceTimersByTimeAsync(5_100)
      expect(requestGatewayForAgent).toHaveBeenCalledTimes(1)
    } finally {
      stop()
      sessionsAtom.set([])
      resetLiveSync()
      vi.useRealTimers()
    }
  })

  it('refreshes inbox on focus (past 5 s cooldown) and immediately on power resume', async () => {
    vi.useFakeTimers()
    vi.setSystemTime(100_000)
    const winListeners = new Map<string, Set<() => void>>()
    const docListeners = new Map<string, Set<() => void>>()
    let wake: (() => void) | undefined
    vi.stubGlobal('window', {
      addEventListener: (t: string, fn: () => void) => winListeners.set(t, (winListeners.get(t) ?? new Set()).add(fn)),
      removeEventListener: (t: string, fn: () => void) => winListeners.get(t)?.delete(fn),
      hermesDesktop: { onPowerResume: (cb: () => void) => ((wake = cb), () => (wake = undefined)) }
    })
    vi.stubGlobal('document', {
      visibilityState: 'visible',
      addEventListener: (t: string, fn: () => void) => docListeners.set(t, (docListeners.get(t) ?? new Set()).add(fn)),
      removeEventListener: (t: string, fn: () => void) => docListeners.get(t)?.delete(fn)
    })

    serveList([item('inbox-1')])
    $gatewayState.set('open')
    const stop = watchInbox({ announce: false })
    try {
      await vi.advanceTimersByTimeAsync(0)
      requestGatewayForAgent.mockClear()

      // Inside 5 s cooldown: focus is ignored.
      await vi.advanceTimersByTimeAsync(2_000)
      for (const fn of winListeners.get('focus') ?? []) {
        fn()
      }
      await vi.advanceTimersByTimeAsync(0)
      expect(requestGatewayForAgent).not.toHaveBeenCalled()

      // Past 5 s cooldown: focus refreshes.
      serveList([item('inbox-1')])
      await vi.advanceTimersByTimeAsync(4_000)
      for (const fn of winListeners.get('focus') ?? []) {
        fn()
      }
      await vi.advanceTimersByTimeAsync(0)
      expect(requestGatewayForAgent).toHaveBeenCalledTimes(1)

      // Power resume refreshes immediately inside cooldown.
      serveList([item('inbox-1')])
      await vi.advanceTimersByTimeAsync(500)
      wake?.()
      await vi.advanceTimersByTimeAsync(0)
      expect(requestGatewayForAgent).toHaveBeenCalledTimes(2)
    } finally {
      stop()
      vi.unstubAllGlobals()
      vi.useRealTimers()
    }
  })

  it('skips inbox.list for recently dropped non-cron sessions, lineage aliases, and owner-scoped hidden subagents', async () => {
    vi.useFakeTimers()
    const { rememberNonCronSessionIds } = await import('./inbox')
    const sessionsAtom = $sessions as WritableAtom<
      Array<{
        _lineage_ids?: string[]
        _lineage_root_id?: string
        connection_id?: string
        id: string
        profile?: string
        source?: string
      }>
    >
    $changeEventsAvailable.set(true)
    sessionsAtom.set([
      {
        _lineage_ids: ['chat-del-mid'],
        _lineage_root_id: 'chat-del-root',
        connection_id: 'local',
        id: 'chat-del',
        profile: 'default',
        source: 'desktop'
      }
    ])
    serveList([])
    const stop = watchInbox({ announce: false })
    try {
      await vi.advanceTimersByTimeAsync(0)
      requestGatewayForAgent.mockClear()

      // Optimistically remove the compressed desktop chat before its delete sessions.changed arrives.
      sessionsAtom.set([])
      rememberNonCronSessionIds(['sub-hidden-1'], { connectionId: 'local', profile: 'default' })
      // Remembering the same ID under another profile must NOT suppress the active profile's inbox refresh.
      rememberNonCronSessionIds(['shared-cron-id'], { connectionId: 'local', profile: 'coder' })

      notifySessionsChanged(
        {
          broadcast_id: 'del-1',
          changes: [
            {
              deleted_ids: ['chat-del', 'chat-del-root', 'chat-del-mid'],
              profile: 'default',
              seq: 1,
              session_ids: ['sub-hidden-1']
            }
          ],
          profiles: ['default']
        },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
      await vi.advanceTimersByTimeAsync(6_000)
      expect(requestGatewayForAgent).not.toHaveBeenCalled()

      // Same ID remembered under 'coder' does NOT hide a notice for 'default' (owner-scoped).
      serveList([])
      notifySessionsChanged(
        {
          broadcast_id: 'del-2',
          changes: [{ deleted_ids: [], profile: 'default', seq: 2, session_ids: ['shared-cron-id'] }],
          profiles: ['default']
        },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
      await vi.advanceTimersByTimeAsync(6_000)
      expect(requestGatewayForAgent).toHaveBeenCalledTimes(1)

      // Positive control: a truly unknown ID triggers inbox.list once the coalesce/gap window elapses.
      serveList([])
      notifySessionsChanged(
        {
          broadcast_id: 'del-3',
          changes: [{ deleted_ids: [], profile: 'default', seq: 3, session_ids: ['unknown-cron-run'] }],
          profiles: ['default']
        },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
      await vi.advanceTimersByTimeAsync(6_000)
      expect(requestGatewayForAgent).toHaveBeenCalledTimes(2)
    } finally {
      stop()
      sessionsAtom.set([])
      vi.useRealTimers()
    }
  })

  it('keys untagged removed rows under the active remote primary connection instead of local', async () => {
    vi.useFakeTimers()
    const sessionsAtom = $sessions as WritableAtom<Array<{ id: string; profile?: string; source?: string }>>
    const connAtom = activeConnectionId as WritableAtom<null | string>
    connAtom.set('homelab')
    $changeEventsAvailable.set(true)
    sessionsAtom.set([{ id: 'remote-untagged', profile: 'default', source: 'desktop' }])
    serveList([])
    const stop = watchInbox({ announce: false })
    try {
      await vi.advanceTimersByTimeAsync(0)
      requestGatewayForAgent.mockClear()

      sessionsAtom.set([])
      notifySessionsChanged(
        {
          broadcast_id: 'remote-del',
          changes: [{ deleted_ids: ['remote-untagged'], profile: 'default', seq: 1, session_ids: [] }],
          profiles: ['default']
        },
        { connectionId: 'homelab', replayEpoch: 'ep-homelab' }
      )
      await vi.advanceTimersByTimeAsync(6_000)
      expect(requestGatewayForAgent).not.toHaveBeenCalled()

      // Switch to local: a same-ID notice on local must NOT be suppressed by homelab's dropped row.
      serveList([])
      connAtom.set('local')
      await vi.advanceTimersByTimeAsync(0)
      requestGatewayForAgent.mockClear()
      serveList([])
      notifySessionsChanged(
        {
          broadcast_id: 'local-same-id',
          changes: [{ deleted_ids: [], profile: 'default', seq: 2, session_ids: ['remote-untagged'] }],
          profiles: ['default']
        },
        { connectionId: 'local', replayEpoch: 'ep-local' }
      )
      await vi.advanceTimersByTimeAsync(6_000)
      expect(requestGatewayForAgent).toHaveBeenCalledTimes(1)
    } finally {
      stop()
      sessionsAtom.set([])
      connAtom.set('local')
      vi.useRealTimers()
    }
  })
})
