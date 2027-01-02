import { GatewayTransportError } from '@hermes/shared'
import { atom, type WritableAtom } from 'nanostores'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const { dispatchNativeNotification, notify, recordIaAction, requestGatewayForAgent } = vi.hoisted(() => ({
  dispatchNativeNotification: vi.fn(),
  notify: vi.fn(),
  recordIaAction: vi.fn(),
  requestGatewayForAgent: vi.fn()
}))

vi.mock('@/app/routes', () => ({ INBOX_ROUTE: '/inbox' }))
vi.mock('@/store/connections', () => ({ $activeConnectionId: atom<null | string>('local') }))
vi.mock('@/store/gateway', () => ({ requestGatewayForAgent }))
vi.mock('@/store/ia-metrics', () => ({ recordIaAction }))
vi.mock('@/store/profile', () => ({
  $activeGatewayProfile: atom('default'),
  $profiles: atom([]),
  $sessionListProfileScope: atom('__all__'),
  ALL_PROFILES: '__all__'
}))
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
import { $fleetRoster } from '@/store/fleet-roster'
import { $changeEventsAvailable, notifySessionsChanged, resetLiveSync } from '@/store/live-sync'
import { $activeGatewayProfile, $profiles, $sessionListProfileScope, ALL_PROFILES } from '@/store/profile'
import { $routeRequest } from '@/store/recovery-requests'
import { $gatewayState, $sessions } from '@/store/session'
import { tombstoneSessions, untombstoneSessions } from '@/store/session-removal'
import type { ProfileInfo } from '@/types/hermes'

import {
  $inboxAvailable,
  $inboxItems,
  $inboxLoaded,
  $inboxLoadError,
  $inboxMarkingAll,
  $inboxUnreadCount,
  $inboxUnsupported,
  _resetInboxForTests,
  findInboxResult,
  INBOX_TICK_MIN_GAP_MS,
  type InboxItem,
  inboxResultFromSearch,
  markAllInboxRead,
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

/** Hold every `inbox.list` until the test answers that agent's oldest one; reads are acked at once. */
function holdLists() {
  const held: Array<{ profile: string; resolve: (response: unknown) => void }> = []
  requestGatewayForAgent.mockImplementation((_, profile, method) =>
    method === 'inbox.list' ? new Promise(resolve => held.push({ profile, resolve })) : Promise.resolve({})
  )

  return {
    answer: (profile: string, ...items: InboxItem[]) => {
      const index = held.findIndex(entry => entry.profile === profile)
      expect(index, `a pending inbox.list for ${profile}`).not.toBe(-1)
      const [entry] = held.splice(index, 1)
      entry.resolve({ items, unread_count: items.filter(row => row.unread).length })
    },
    waiting: () => held.map(entry => entry.profile)
  }
}

const alerts = () => notify.mock.calls.map(([alert]) => alert.title)

const offline = (): never => {
  throw new Error('socket hang up')
}

const unsupported = (): never => {
  throw Object.assign(new Error('unknown method'), { code: -32601 })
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
  recordIaAction.mockReset()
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

  it('shows and announces each agent as it answers, re-reading it while a slow sibling is still out', async () => {
    setProfiles('default', 'slow')
    const lists = holdLists()
    const first = refreshInbox()
    lists.answer('default')
    // An empty first answer already opens the page and the sidebar entry.
    await vi.waitFor(() => expect($inboxLoaded.get()).toBe(true))
    expect($inboxAvailable.get()).toBe(true)
    lists.answer('slow')
    await first

    const pending = refreshInbox()
    lists.answer('default', item('one'))
    await vi.waitFor(() => expect($inboxUnreadCount.get()).toBe(1))
    expect(alerts()).toEqual(['Job one'])

    // One follow-up for the agent still out, however often it is asked for; none held back for the other.
    void refreshInbox()
    void refreshInbox()
    expect(lists.waiting()).toEqual(['slow', 'default'])
    lists.answer('default', item('two'), item('one'))
    await vi.waitFor(() => expect(alerts()).toEqual(['Job one', 'Job two']))
    lists.answer('default', item('two'), item('one'))
    lists.answer('slow', item('late'))
    await vi.waitFor(() => expect(lists.waiting()).toEqual(['slow']))
    lists.answer('slow', item('late'))
    await pending

    expect(lists.waiting()).toEqual([])
    expect(alerts()).toEqual(['Job one', 'Job two', 'Job late'])
    expect(dispatchNativeNotification).toHaveBeenCalledTimes(3)
  })

  it('counts one first proactive result when two agents finish in the same refresh', async () => {
    setProfiles('default', 'work')
    requestGatewayForAgent.mockResolvedValue({ items: [], unread_count: 0 })
    await refreshInbox()
    requestGatewayForAgent.mockImplementation(async (_, profile) => ({ items: [item(profile)], unread_count: 1 }))
    await refreshInbox()
    expect(alerts()).toEqual(['Job default', 'Job work'])
    expect(recordIaAction.mock.calls).toEqual([['ia.first_result.proactive', 'state']])
  })

  it('reads the active agent first when slow agents could fill every slot, and hands on each freed slot', async () => {
    $activeGatewayProfile.set('zed')
    setProfiles('a', 'b', 'c', 'd', 'e', 'zed')
    const lists = holdLists()
    const pending = refreshInbox()
    expect(lists.waiting()).toEqual(['zed', 'a', 'b', 'c'])
    lists.answer('zed', item('zed'))
    await vi.waitFor(() => expect(lists.waiting()).toEqual(['a', 'b', 'c', 'd']))
    expect($inboxUnreadCount.get()).toBe(1)

    // A new request for a running agent waits its turn behind agents not read yet.
    void refreshInbox(new Set(['a']))
    lists.answer('a')
    await vi.waitFor(() => expect(lists.waiting()).toEqual(['b', 'c', 'd', 'e']))
    lists.answer('b')
    await vi.waitFor(() => expect(lists.waiting()).toEqual(['c', 'd', 'e', 'a']))
    for (const profile of ['c', 'd', 'e', 'a']) {
      lists.answer(profile)
    }
    await pending
    expect(lists.waiting()).toEqual([])
  })

  it("gives a freed slot to an agent not read yet before the active agent's follow-up", async () => {
    setProfiles('a', 'b', 'c', 'default', 'work')
    const lists = holdLists()
    const pending = refreshInbox()
    expect(lists.waiting()).toEqual(['default', 'a', 'b', 'c'])
    void refreshInbox(new Set(['default']))
    lists.answer('default')
    await vi.waitFor(() => expect(lists.waiting()).toEqual(['a', 'b', 'c', 'work']))
    lists.answer('work', item('fresh'))
    await vi.waitFor(() => expect(lists.waiting()).toEqual(['a', 'b', 'c', 'default']))
    expect($inboxUnreadCount.get()).toBe(1)
    for (const profile of ['a', 'b', 'c', 'default']) {
      lists.answer(profile)
    }
    await pending
  })

  it.each([
    ['added', ['default', 'slow'], ['default', 'new', 'slow']],
    ['removed', ['default', 'gone', 'slow'], ['default', 'slow']]
  ])('raises an alert once when an agent is %s while another is still answering', async (_, before, after) => {
    setProfiles(...before)
    const lists = holdLists()
    const answerAll = (...items: InboxItem[]) => {
      for (const profile of lists.waiting()) {
        lists.answer(profile, ...(profile === 'default' ? items : [item(`old-${profile}`)]))
      }
    }
    const first = refreshInbox()
    answerAll()
    await first

    const stale = refreshInbox()
    lists.answer('default', item('done'))
    await new Promise(resolve => setTimeout(resolve))
    setProfiles(...after)
    const next = refreshInbox()
    // The old scope's leftovers and the new scope's reads all land now.
    answerAll(item('done'))
    answerAll(item('done'))
    await Promise.all([stale, next])
    const again = refreshInbox()
    answerAll(item('done'))
    await again

    expect(alerts()).toEqual(['Job done'])
    expect(dispatchNativeNotification).toHaveBeenCalledTimes(1)
    expect($inboxUnreadCount.get()).toBe(after.length)

    // An answer discarded by the change settles nothing: the new scope's read still alerts.
    const discarded = refreshInbox()
    setProfiles(...before)
    const reread = refreshInbox()
    answerAll(item('more'), item('done'))
    answerAll(item('more'), item('done'))
    await Promise.all([discarded, reread])
    expect(alerts()).toEqual(['Job done', 'Job more'])
  })

  it('announces no run the user marked read while its own list was still answering', async () => {
    serveList([item('seen', { running: true })])
    await refreshInbox()
    const lists = holdLists()
    const pending = refreshInbox()
    await markInboxItemRead($inboxItems.get()[0])
    lists.answer('default', item('seen'), item('waiting'))
    await pending
    expect(alerts()).toEqual(['Job waiting'])
  })

  it.each([
    ['hides an archived result at once and reads it back when that is undone', true, 1],
    ['leaves an archived result to a gateway that goes on listing it', false, 2]
  ])('%s', async (_, archive, shown) => {
    const stop = watchInbox()
    let items = [item('a'), item('b')]
    requestGatewayForAgent.mockImplementation(async () => ({ archive, items, unread_count: items.length }))
    await refreshInbox()
    // Another agent's run of the same id is not this one.
    tombstoneSessions(['a'], { connection_id: 'local', profile: 'work' })
    expect($inboxItems.get()).toHaveLength(2)

    tombstoneSessions(['a'], { connection_id: 'local', profile: 'default' })
    expect([$inboxItems.get().length, $inboxUnreadCount.get()]).toEqual([shown, shown])

    items = archive ? [item('b')] : items
    await refreshInbox()
    items = [item('a'), item('b')]
    untombstoneSessions(['a'], { connection_id: 'local', profile: 'default' })
    await vi.waitFor(() => expect($inboxItems.get()).toHaveLength(2))
    expect(alerts()).toEqual([])
    untombstoneSessions(['a'])
    stop()
  })

  it('does not announce an old result that archiving another one let back into the list', async () => {
    serveList([item('new', { delivered_at: 20 })])
    await refreshInbox()
    serveList([item('old', { delivered_at: 10 })])
    await refreshInbox()
    expect(alerts()).toEqual([])
    serveList([item('news', { delivered_at: 30 }), item('old', { delivered_at: 10 })])
    await refreshInbox()
    expect(alerts()).toEqual(['Job news'])
  })

  it('keeps the error up for a failed agent until that agent answers, whatever its siblings say', async () => {
    setProfiles('default', 'work')
    const answers: Record<string, () => unknown> = {
      default: () => ({ items: [], unread_count: 0 }),
      work: offline
    }
    requestGatewayForAgent.mockImplementation(async (_, profile) => answers[profile]())
    await refreshInbox()
    expect([$inboxAvailable.get(), $inboxLoaded.get(), $inboxLoadError.get()]).toEqual([true, true, true])

    // Both down, then only `work` is re-read: `default` still owes an answer.
    answers.default = offline
    await refreshInbox()
    answers.work = () => ({ items: [], unread_count: 0 })
    await refreshInbox(new Set(['work']))
    expect($inboxLoadError.get()).toBe(true)

    // Rows win over the error; once they are gone the unanswered agent shows again.
    answers.work = () => ({ items: [item('a')], unread_count: 1 })
    await refreshInbox(new Set(['work']))
    expect($inboxLoadError.get()).toBe(false)
    answers.work = () => ({ items: [], unread_count: 0 })
    await refreshInbox(new Set(['work']))
    expect($inboxLoadError.get()).toBe(true)

    answers.default = () => ({ items: [], unread_count: 0 })
    await refreshInbox(new Set(['default']))
    expect([$inboxLoaded.get(), $inboxLoadError.get()]).toEqual([true, false])
  })

  it('hides the Inbox only when every visible agent lacks inbox.list', async () => {
    serveList([])
    await refreshInbox()
    $activeConnectionId.set('lab')
    setProfiles('default', 'work')
    const answers: Record<string, () => never> = { default: offline, work: unsupported }
    requestGatewayForAgent.mockImplementation(async (_, profile) => answers[profile]())
    await refreshInbox()
    await refreshInbox(new Set(['work']))
    expect([$inboxAvailable.get(), $inboxLoadError.get()]).toEqual([true, true])

    // A later transient failure outdates an agent's own -32601 too.
    answers.work = offline
    await refreshInbox(new Set(['work']))
    answers.default = unsupported
    await refreshInbox(new Set(['default']))
    expect([$inboxAvailable.get(), $inboxLoadError.get()]).toEqual([true, true])

    answers.work = unsupported
    await refreshInbox(new Set(['work']))
    expect([$inboxAvailable.get(), $inboxLoadError.get()]).toEqual([false, false])
  })

  it('calls the Inbox unsupported only while no visible agent offers it', async () => {
    $activeConnectionId.set('lab')
    setProfiles('default', 'work')
    let workIsOld = false
    requestGatewayForAgent.mockImplementation(async (_, profile) =>
      profile === 'default' || workIsOld ? unsupported() : { items: [], unread_count: 0 }
    )
    await refreshInbox()
    expect([$inboxUnsupported.get(), $inboxLoaded.get()]).toEqual([false, true])

    workIsOld = true
    await refreshInbox()
    expect([$inboxUnsupported.get(), $inboxAvailable.get()]).toEqual([true, false])
  })

  it('keeps Retry when the visible agents change while disconnected, dropping failures that left', async () => {
    setProfiles('default', 'work')
    requestGatewayForAgent.mockImplementation(async () => offline())
    const stop = watchInbox()
    try {
      await vi.waitFor(() => expect($inboxLoadError.get()).toBe(true))
      await refreshInbox()
      $gatewayState.set('closed')
      setProfiles('default', 'new', 'work')
      expect([$inboxLoaded.get(), $inboxLoadError.get()]).toEqual([false, true])
      setProfiles('new')
      expect($inboxLoadError.get()).toBe(false)
    } finally {
      stop()
    }
  })

  it('polls while several agents are visible even with change events, and stops at one', async () => {
    vi.useFakeTimers()
    resetLiveSync()
    $changeEventsAvailable.set(true)
    requestGatewayForAgent.mockResolvedValue({ items: [], unread_count: 0 })
    const stop = watchInbox()
    try {
      await vi.advanceTimersByTimeAsync(180_000)
      expect(requestGatewayForAgent).toHaveBeenCalledTimes(1)

      // The gateway may not watch `editor`, so its finished run can come with no change notice.
      setProfiles('default', 'editor')
      await vi.advanceTimersByTimeAsync(0)
      requestGatewayForAgent.mockImplementation(async (_, profile) =>
        profile === 'editor' ? { items: [item('quiet')], unread_count: 1 } : { items: [], unread_count: 0 }
      )
      await vi.advanceTimersByTimeAsync(60_000)
      expect($inboxUnreadCount.get()).toBe(1)
      expect(alerts()).toEqual(['Job quiet'])

      setProfiles('default')
      await vi.advanceTimersByTimeAsync(0)
      requestGatewayForAgent.mockClear()
      await vi.advanceTimersByTimeAsync(180_000)
      expect(requestGatewayForAgent).not.toHaveBeenCalled()

      setProfiles('default', 'editor')
      await vi.advanceTimersByTimeAsync(0)
      requestGatewayForAgent.mockClear()
      stop()
      await vi.advanceTimersByTimeAsync(180_000)
      expect(requestGatewayForAgent).not.toHaveBeenCalled()
    } finally {
      stop()
      resetLiveSync()
      vi.useRealTimers()
    }
  })

  it('skips owners without inbox.list on the backstop poll and retries them after reconnect', async () => {
    vi.useFakeTimers()
    resetLiveSync()
    $changeEventsAvailable.set(true)
    setProfiles('default', 'a', 'b', 'c', 'd')
    const answers: Record<string, () => unknown> = {
      a: unsupported,
      b: offline,
      c: () => ({ items: [], unread_count: 0 }),
      d: () => ({ items: [], unread_count: 0 }),
      default: () => ({ items: [], unread_count: 0 })
    }
    requestGatewayForAgent.mockImplementation(async (_, profile) => answers[profile]())
    const listed = () => requestGatewayForAgent.mock.calls.map(call => call[1])
    const stop = watchInbox()

    try {
      await vi.advanceTimersByTimeAsync(0)
      expect($inboxAvailable.get()).toBe(true)
      requestGatewayForAgent.mockClear()

      await vi.advanceTimersByTimeAsync(60_000)
      expect(listed()).not.toContain('a')
      expect(listed()).toEqual(expect.arrayContaining(['default', 'b', 'c', 'd']))

      // A reconnect re-probes every visible owner, including the unsupported one.
      requestGatewayForAgent.mockClear()
      $gatewayState.set('closed')
      $gatewayState.set('open')
      await vi.advanceTimersByTimeAsync(0)
      expect(listed()).toContain('a')
    } finally {
      stop()
      resetLiveSync()
      vi.useRealTimers()
    }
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

  it('publishes nothing for an unchanged answer, and keeps the other rows when one changes', async () => {
    serveList([item('a'), item('b')])
    await refreshInbox()
    const [a, b] = $inboxItems.get()
    const published = vi.fn()
    const stop = $inboxItems.listen(published)

    serveList([item('a'), item('b')])
    await refreshInbox()
    expect(published).not.toHaveBeenCalled()

    serveList([item('a'), item('b', { unread: false })])
    await refreshInbox()
    stop()
    expect(published).toHaveBeenCalledTimes(1)
    expect($inboxItems.get()[0]).toBe(a)
    expect($inboxItems.get()[1]).toEqual({ ...b, unread: false })
  })

  it('sends an alert about one result to that result, and one about several to the list', async () => {
    serveList([])
    await refreshInbox()
    serveList([item('a')])
    await refreshInbox()
    serveList([item('a'), item('b'), item('c')])
    await refreshInbox()

    const [one, several] = dispatchNativeNotification.mock.calls.map(([alert]) => alert.activate as string)

    expect(several).toBe('/inbox')
    expect(one.split('?')[0]).toBe('/inbox')
    expect(inboxResultFromSearch(one.slice(one.indexOf('?')))).toEqual({
      connectionId: 'local',
      profile: 'default',
      session_id: 'a'
    })

    // The in-app card's Open goes to the same place.
    for (const [card, path] of [
      [notify.mock.calls[0][0], one],
      [notify.mock.calls[1][0], several]
    ]) {
      expect(card.action.label).toBe('Open')
      card.action.onClick()
      expect($routeRequest.get()?.path).toBe(path)
    }
  })

  it('finds and reads a result of an agent this window does not show', async () => {
    serveList([item('mine')])
    await refreshInbox()
    requestGatewayForAgent.mockClear()
    serveList([item('theirs')])

    const row = await findInboxResult({ connectionId: 'lab', profile: 'work', session_id: 'theirs' })
    requestGatewayForAgent.mockResolvedValueOnce({})
    await markInboxItemRead(row!)

    expect(requestGatewayForAgent.mock.calls).toEqual([
      ['lab', 'work', 'inbox.list', { limit: 200 }],
      ['lab', 'work', 'inbox.read', { read: true, session_id: 'theirs' }]
    ])
    expect($inboxUnreadCount.get()).toBe(1)
  })

  it.each(['has not loaded', 'loaded before it was filed'])('reads a result opened while its list %s', async state => {
    const loaded = state !== 'has not loaded'

    if (loaded) {
      serveList([item('older')])
      await refreshInbox()
    }

    const lists = holdLists()
    const refresh = refreshInbox()
    const row = { ...item('new'), connectionId: 'local', key: JSON.stringify(['local', 'default', 'new']), profile: 'default' }
    await markInboxItemRead(row)

    expect(requestGatewayForAgent).toHaveBeenCalledWith('local', 'default', 'inbox.read', { read: true, session_id: 'new' })
    // The list read that was under way answers from before the write.
    lists.answer('default', item('new'))
    await vi.waitFor(() => expect(lists.waiting()).toEqual(['default']))
    lists.answer('default', item('new', { unread: false }))
    await refresh

    expect($inboxItems.get().map(entry => entry.unread)).toEqual([false])
    expect($inboxUnreadCount.get()).toBe(0)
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

  it('marks every unread row read on its own agent, six at a time, leaving a result that lands meanwhile', async () => {
    setProfiles('default', 'work')
    const listed = Array.from({ length: 10 }, (_, i) => item(`run-${i}`, { unread: i > 0 }))
    requestGatewayForAgent.mockImplementation(async () => ({ items: listed, unread_count: 9 }))
    await refreshInbox()
    requestGatewayForAgent.mockClear()

    let active = 0
    let peak = 0
    const held: Array<() => void> = []
    requestGatewayForAgent.mockImplementation(async (_, profile, method) => {
      if (method === 'inbox.list') {
        return profile === 'work'
          ? { items: [item('late'), ...listed], unread_count: 10 }
          : { items: listed, unread_count: 9 }
      }

      peak = Math.max(peak, ++active)
      await new Promise<void>(resolve => held.push(resolve))
      active--

      return {}
    })
    const run = markAllInboxRead()
    // Every row changes at once; a second press does nothing.
    expect([$inboxUnreadCount.get(), $inboxMarkingAll.get()]).toEqual([0, true])
    await markAllInboxRead()
    await refreshInbox()
    await vi.waitFor(() => {
      held.splice(0).forEach(release => release())
      expect($inboxMarkingAll.get()).toBe(false)
    })
    await run

    const reads = requestGatewayForAgent.mock.calls.filter(call => call[2] === 'inbox.read')
    const wanted = listed.slice(1).map(row => row.session_id)
    for (const profile of ['default', 'work']) {
      expect(reads.filter(call => call[1] === profile).map(call => call[3].session_id)).toEqual(wanted)
    }
    expect(peak).toBe(6)
    expect($inboxItems.get().filter(row => row.unread).map(row => row.session_id)).toEqual(['late'])
    expect($inboxUnreadCount.get()).toBe(1)
  })

  it('keeps saved rows read when some fail, throws once, and stops asking an agent that went silent', async () => {
    setProfiles('default', 'work')
    const listed = Array.from({ length: 20 }, (_, i) => item(`run-${i}`))
    requestGatewayForAgent.mockImplementation(async () => ({ items: listed, unread_count: 20 }))
    await refreshInbox()
    requestGatewayForAgent.mockClear()
    requestGatewayForAgent.mockImplementation(async (_, profile, __, params) => {
      if (profile === 'work') {
        throw new GatewayTransportError('no_reply', 'request timed out')
      }

      if (params.session_id === 'run-3' || params.session_id === 'run-7') {
        throw new Error(`refused ${params.session_id}`)
      }

      return {}
    })
    await expect(markAllInboxRead()).rejects.toThrow()

    const unread = (profile: string) =>
      $inboxItems.get().filter(row => row.profile === profile && row.unread).map(row => row.session_id)
    expect(unread('default')).toEqual(['run-3', 'run-7'])
    expect(unread('work')).toHaveLength(20)
    expect($inboxUnreadCount.get()).toBe(22)
    expect($inboxMarkingAll.get()).toBe(false)
    expect(requestGatewayForAgent.mock.calls.filter(call => call[1] === 'work').length).toBeLessThanOrEqual(6)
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

  it("scopes the non-cron skip to the changed owner, so another agent's same-id chat cannot hide a new run", async () => {
    vi.useFakeTimers()
    vi.setSystemTime(100_000)
    resetLiveSync()
    $changeEventsAvailable.set(true)
    $activeConnectionId.set('lab')
    setProfiles('default', 'work')
    const sessionsAtom = $sessions as unknown as WritableAtom<
      Array<{ connection_id?: string; id: string; profile: string; source: string }>
    >
    sessionsAtom.set([
      { connection_id: 'lab', id: 'twin', profile: 'default', source: 'cli' },
      { connection_id: 'other', id: 'twin', profile: 'work', source: 'cli' }
    ])
    // The same id in the sibling's Inbox must not force a read for its owner either.
    requestGatewayForAgent.mockImplementation(async (_, profile) => ({
      items: profile === 'work' ? [item('twin')] : [],
      unread_count: profile === 'work' ? 1 : 0
    }))
    const stop = watchInbox()
    let seq = 0
    const change = (...profiles: string[]) => {
      seq++
      notifySessionsChanged(
        { changes: profiles.map(profile => ({ profile, seq, session_ids: ['twin'], tree_changed: false })), profiles },
        { connectionId: 'lab', replayEpoch: 'ep-1' }
      )
    }
    const listed = () => requestGatewayForAgent.mock.calls.map(call => call[1])

    try {
      await vi.advanceTimersByTimeAsync(0)
      requestGatewayForAgent.mockClear()

      change('default')
      await vi.advanceTimersByTimeAsync(INBOX_TICK_MIN_GAP_MS)
      expect(listed()).toEqual([])

      // Not in work's Inbox yet: only the other owners' rows could (wrongly) vouch for this id.
      $inboxItems.set([])
      change('default', 'work')
      await vi.advanceTimersByTimeAsync(1_500)
      expect(listed()).toEqual(['work'])

      // Owners that change inside the burst cap all survive to the one delayed read.
      requestGatewayForAgent.mockClear()
      sessionsAtom.set([])
      change('default')
      await vi.advanceTimersByTimeAsync(2_000)
      change('work')
      await vi.advanceTimersByTimeAsync(INBOX_TICK_MIN_GAP_MS - 2_001)
      expect(listed()).toEqual([])
      await vi.advanceTimersByTimeAsync(1)
      expect(listed()).toEqual(['default', 'work'])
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
})
