import { atom, type WritableAtom } from 'nanostores'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const { dispatchNativeNotification, displayed, notify, reopened, requestGatewayForAgent } = vi.hoisted(() => ({
  dispatchNativeNotification: vi.fn(),
  // session id -> the callbacks waiting for that chat's transcript to be on screen
  displayed: new Map<string, () => void>(),
  // session id -> what a later selection of that chat (after its receipt fired) runs
  reopened: new Map<string, () => void>(),
  notify: vi.fn(),
  requestGatewayForAgent: vi.fn()
}))

vi.mock('@/app/routes', () => ({ INBOX_ROUTE: '/inbox' }))
vi.mock('@/store/connections', () => ({ $activeConnectionId: atom<null | string>('local') }))
vi.mock('@/store/gateway', () => ({ requestGatewayForAgent }))
vi.mock('@/store/profile', () => ({ $activeGatewayProfile: atom('default') }))
vi.mock('@/store/session', () => ({ $gatewayState: atom('open'), ownerLookupSessionRows: () => [], lineageAliases: (id: string) => [id] }))
vi.mock('@/store/native-notifications', () => ({ dispatchNativeNotification }))
vi.mock('@/store/notifications', () => ({ notify }))
vi.mock('@/store/session-display', () => ({
  registerVersionedReceiptSource: () => () => {},
  whenSessionDisplayed: (id: string, then: () => void, options?: { onReopen?: () => void }) => {
    displayed.set(id, then)

    if (options?.onReopen) {
      reopened.set(id, options.onReopen)
    }

    return () => displayed.delete(id)
  }
}))

import { $activeConnectionId as activeConnectionId } from '@/store/connections'
import { $activeGatewayProfile } from '@/store/profile'
import { $gatewayState } from '@/store/session'

import {
  $inboxAvailable,
  $inboxHasOlder,
  $inboxItems,
  $inboxLoaded,
  $inboxLoadError,
  $inboxNeedsReviewCount,
  $inboxUnreadCount,
  _resetInboxForTests,
  type InboxItem,
  loadOlderInbox,
  markInboxItemRead,
  markInboxItemReadOnceDisplayed,
  refreshInbox,
  resolveInboxAlert,
  reviewInboxItem,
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
  displayed.clear()
  reopened.clear()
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

  it('writes the read receipt only once the opened run is on screen, and never after a switch', async () => {
    serveList([item('a'), item('b')])
    await refreshInbox()
    const onError = vi.fn()

    markInboxItemReadOnceDisplayed('a', onError)
    expect(requestGatewayForAgent).toHaveBeenCalledTimes(1) // only the list: nothing written at the click
    expect($inboxItems.get().find(row => row.session_id === 'a')?.unread).toBe(true)

    requestGatewayForAgent.mockResolvedValueOnce({ session_id: 'a', unread: false })
    displayed.get('a')?.()
    expect(requestGatewayForAgent).toHaveBeenLastCalledWith('local', 'default', 'inbox.read', {
      read: true,
      session_id: 'a'
    })

    // A switch to another profile before the transcript shows: the same id there stays untouched.
    markInboxItemReadOnceDisplayed('b', onError)
    $activeGatewayProfile.set('work')
    serveList([item('b')])
    await refreshInbox()
    displayed.get('b')?.()
    expect(requestGatewayForAgent).not.toHaveBeenCalledWith('local', 'work', 'inbox.read', expect.anything())
    expect(onError).not.toHaveBeenCalled()
  })

  it('names the read revision it opened, and shows a newer mark-unread when the receipt is not applied', async () => {
    serveList([item('a', { read_revision: 4 })])
    await refreshInbox()
    markInboxItemReadOnceDisplayed('a', vi.fn())

    // Another client reads it and marks it unread again while the transcript loads: same unread, rev 6.
    serveList([item('a', { read_revision: 6 })])
    await refreshInbox()

    requestGatewayForAgent.mockResolvedValueOnce({ applied: false, read_revision: 6, session_id: 'a', unread: true })
    displayed.get('a')?.()
    await vi.waitFor(() => expect($inboxItems.get()[0].unread).toBe(true))

    expect(requestGatewayForAgent).toHaveBeenLastCalledWith('local', 'default', 'inbox.read', {
      read: true,
      read_revision: 4,
      session_id: 'a'
    })
    expect($inboxUnreadCount.get()).toBe(1)
    serveList([item('a', { read_revision: 6 })])
    await refreshInbox()
    expect($inboxItems.get()[0].unread).toBe(true) // no pending write left to paint read over it
  })

  it('retries a failed receipt when the chat is opened again, at the revision then current', async () => {
    serveList([item('a', { read_revision: 2 })])
    await refreshInbox()
    const onError = vi.fn()
    markInboxItemReadOnceDisplayed('a', onError)

    requestGatewayForAgent.mockRejectedValueOnce(new Error('socket hang up'))
    displayed.get('a')?.()
    await vi.waitFor(() => expect(onError).toHaveBeenCalledTimes(1))
    expect($inboxItems.get()[0].unread).toBe(true)

    displayed.delete('a')
    reopened.get('a')?.() // selected again from the sidebar
    requestGatewayForAgent.mockResolvedValueOnce({ applied: true, read_revision: 3, session_id: 'a', unread: false })
    displayed.get('a')?.()
    expect(requestGatewayForAgent).toHaveBeenLastCalledWith('local', 'default', 'inbox.read', {
      read: true,
      read_revision: 2,
      session_id: 'a'
    })
    await vi.waitFor(() => expect($inboxItems.get()[0].unread).toBe(false))
  })

  it('pages older results under the loaded ones and keeps them through a refresh', async () => {
    requestGatewayForAgent.mockResolvedValueOnce({
      items: [item('c'), item('b')],
      needs_review_count: 3,
      next_cursor: 'cursor-b',
      retained_count: 3,
      unread_count: 3
    })
    await refreshInbox()
    expect($inboxHasOlder.get()).toBe(true)

    requestGatewayForAgent.mockResolvedValueOnce({ items: [item('a')], next_cursor: null, unread_count: 3 })
    await loadOlderInbox()
    expect(requestGatewayForAgent).toHaveBeenLastCalledWith('local', 'default', 'inbox.list', {
      before: 'cursor-b',
      limit: 200
    })
    expect($inboxItems.get().map(row => row.session_id)).toEqual(['c', 'b', 'a'])
    expect($inboxHasOlder.get()).toBe(false)
  })

  it('re-reads every loaded page on refresh: no gap under new results, no row another client removed', async () => {
    // A backend over 202 kept results, newest first, `before` = the last id served.
    let rows = Array.from({ length: 202 }, (_, n) => item(String(202 - n)))

    requestGatewayForAgent.mockImplementation(async (_c, _p, method, params: { before?: string; limit: number }) => {
      if (method !== 'inbox.list') {
        throw new Error(method)
      }

      const start = params.before ? rows.findIndex(row => Number(row.session_id) < Number(params.before)) : 0
      const page = start < 0 ? [] : rows.slice(start, start + params.limit)
      const more = start >= 0 && start + params.limit < rows.length

      return {
        items: page,
        next_cursor: more ? page[page.length - 1].session_id : null,
        unread_count: rows.length
      }
    })

    await refreshInbox()
    await loadOlderInbox()
    expect($inboxItems.get()).toHaveLength(202)
    expect($inboxHasOlder.get()).toBe(false)

    // Meanwhile: a new result lands, another client deletes result 1 and reviews result 3.
    rows = [item('203'), ...rows.filter(row => row.session_id !== '1')].map(row =>
      row.session_id === '3' ? { ...row, needs_review: false, review_revision: 1, reviewed: true } : row
    )
    await refreshInbox()

    expect($inboxItems.get().map(row => row.session_id)).toEqual(rows.map(row => row.session_id))
    expect($inboxItems.get().find(row => row.session_id === '3')).toMatchObject({ reviewed: true })
    expect($inboxHasOlder.get()).toBe(false)
  })

  it('shows the review the backend kept, and rolls a refused one back', async () => {
    const reviewable = (id: string) => item(id, { needs_review: true, review_revision: 0, reviewed: false })
    requestGatewayForAgent.mockResolvedValueOnce({
      items: [reviewable('a'), reviewable('b')],
      needs_review_count: 2,
      unread_count: 0
    })
    await refreshInbox()

    // Another client reviewed and reopened 'a' meanwhile: our revision-0 decision is not applied.
    requestGatewayForAgent.mockResolvedValueOnce({ applied: false, reviewed: false, revision: 2, session_id: 'a' })
    await reviewInboxItem('a', true)
    expect(requestGatewayForAgent).toHaveBeenLastCalledWith('local', 'default', 'inbox.review', {
      revision: 0,
      reviewed: true,
      session_id: 'a'
    })
    expect($inboxItems.get()[0]).toMatchObject({ needs_review: true, review_revision: 2, reviewed: false })
    expect($inboxNeedsReviewCount.get()).toBe(2)

    requestGatewayForAgent.mockRejectedValueOnce(new Error('offline'))
    await expect(reviewInboxItem('b', true)).rejects.toThrow('offline')
    expect($inboxItems.get()[1]).toMatchObject({ needs_review: true, reviewed: false })
    expect($inboxNeedsReviewCount.get()).toBe(2)
  })

  it('never lets a late review reply or rollback repaint an older decision over a newer refresh', async () => {
    const row = (revision: number, reviewed: boolean) =>
      item('a', { needs_review: !reviewed, review_revision: revision, reviewed, unread: false })

    serveList([row(0, false)])
    await refreshInbox()

    // Reviewed here (revision 0 -> 1); its reply is held while another client reopens (revision 2).
    let reply!: (value: unknown) => void
    requestGatewayForAgent.mockImplementationOnce(() => new Promise(resolve => (reply = resolve)))
    const pending = reviewInboxItem('a', true)
    requestGatewayForAgent.mockResolvedValueOnce({ items: [row(2, false)], needs_review_count: 1, unread_count: 0 })
    await refreshInbox()
    reply({ applied: true, reviewed: true, revision: 1, session_id: 'a' })
    await pending
    expect($inboxItems.get()[0]).toMatchObject({ needs_review: true, review_revision: 2, reviewed: false })
    expect($inboxNeedsReviewCount.get()).toBe(1)

    // A later refresh echoing revision 2 is not overridden by a remembered revision-1 write either.
    serveList([row(2, false)])
    await refreshInbox()
    expect($inboxItems.get()[0]).toMatchObject({ review_revision: 2, reviewed: false })

    // A failed write whose rollback lands after a refresh showed revision 3 leaves revision 3 alone.
    let fail!: (error: Error) => void
    requestGatewayForAgent.mockImplementationOnce(() => new Promise((_resolve, reject) => (fail = reject)))
    const refused = reviewInboxItem('a', true)
    requestGatewayForAgent.mockResolvedValueOnce({ items: [row(3, true)], needs_review_count: 0, unread_count: 0 })
    await refreshInbox()
    fail(new Error('offline'))
    await expect(refused).rejects.toThrow('offline')
    expect($inboxItems.get()[0]).toMatchObject({ needs_review: false, review_revision: 3, reviewed: true })
    expect($inboxNeedsReviewCount.get()).toBe(0)
  })

  it('never announces an older page it loaded as new results on the next refresh', async () => {
    requestGatewayForAgent.mockResolvedValueOnce({ items: [item('b')], next_cursor: 'cursor-b', unread_count: 2 })
    await refreshInbox()
    requestGatewayForAgent.mockResolvedValueOnce({ items: [item('a')], next_cursor: null, unread_count: 2 })
    await loadOlderInbox()

    requestGatewayForAgent.mockResolvedValueOnce({ items: [item('b')], next_cursor: 'cursor-b', unread_count: 2 })
    requestGatewayForAgent.mockResolvedValueOnce({ items: [item('a')], next_cursor: null, unread_count: 2 })
    await refreshInbox()
    expect($inboxItems.get().map(entry => entry.session_id)).toEqual(['b', 'a'])
    expect(notify).not.toHaveBeenCalled()
    expect(dispatchNativeNotification).not.toHaveBeenCalled()
  })
})

describe('inbox store: stale replies and paging (PR #170300 review)', () => {
  it('shows a newer mark-unread from another client once a list passes the accepted read revision', async () => {
    serveList([item('a', { read_revision: 1 })])
    await refreshInbox()

    requestGatewayForAgent.mockImplementationOnce(async () => ({ applied: true, read_revision: 2, session_id: 'a', unread: false }))
    await markInboxItemRead('a')
    expect($inboxItems.get()[0].unread).toBe(false)

    // Another client marked it unread again (revision 3) before any list confirmed our read.
    serveList([item('a', { read_revision: 3, unread: true })])
    await refreshInbox()
    expect($inboxItems.get()[0].unread).toBe(true)
    expect($inboxUnreadCount.get()).toBe(1)
  })

  it('keeps the needs-review count with the row when an older list lands after Mark reviewed', async () => {
    requestGatewayForAgent.mockImplementationOnce(async () => ({
      items: [item('a', { needs_review: true, review_revision: 0, reviewed: false })],
      needs_review_count: 1,
      unread_count: 1
    }))
    await refreshInbox()

    requestGatewayForAgent.mockImplementationOnce(async () => ({ applied: true, revision: 1, reviewed: true, session_id: 'a' }))
    await reviewInboxItem('a', true)
    expect($inboxNeedsReviewCount.get()).toBe(0)

    // A list read before the decision landed.
    requestGatewayForAgent.mockImplementationOnce(async () => ({
      items: [item('a', { needs_review: true, review_revision: 0, reviewed: false })],
      needs_review_count: 1,
      unread_count: 1
    }))
    await refreshInbox()
    expect($inboxItems.get()[0].reviewed).toBe(true)
    expect($inboxNeedsReviewCount.get()).toBe(0)
  })

  it('never drops an older page that landed while a refresh was reading', async () => {
    requestGatewayForAgent.mockImplementationOnce(async () => ({ items: [item('a')], next_cursor: 'c1', unread_count: 2 }))
    await refreshInbox()

    let release!: (value: unknown) => void
    requestGatewayForAgent.mockImplementationOnce(() => new Promise(resolve => (release = resolve)))
    const refreshing = refreshInbox()

    requestGatewayForAgent.mockImplementationOnce(async () => ({ items: [item('b')], next_cursor: null, unread_count: 2 }))
    await loadOlderInbox()
    expect($inboxItems.get().map(row => row.session_id)).toEqual(['a', 'b'])

    // The refresh that started with one loaded row answers late; the rerun reads both pages.
    requestGatewayForAgent.mockImplementationOnce(async () => ({ items: [item('a')], next_cursor: 'c1', unread_count: 2 }))
    requestGatewayForAgent.mockImplementationOnce(async () => ({ items: [item('b')], next_cursor: null, unread_count: 2 }))
    release({ items: [item('a')], next_cursor: 'c1', unread_count: 2 })
    await refreshing
    expect($inboxItems.get().map(row => row.session_id)).toEqual(['a', 'b'])
  })
})

describe('single-result alert click target', () => {
  const alertIdFor = (sessionId: string) =>
    dispatchNativeNotification.mock.calls
      .map(([input]) => input as { notifyId?: string; tag?: string })
      .find(input => input.tag === `inbox:${sessionId}`)?.notifyId

  // The backend's one-result answer: the run's item at its live compression tip, or none.
  const serveLookup = (sessionId: string, items: InboxItem[]) =>
    requestGatewayForAgent.mockImplementationOnce(async () => ({ items, session_id: sessionId, unread_count: 0 }))

  async function alertFor(sessionId: string, over: Partial<InboxItem> = {}) {
    serveList([])
    await refreshInbox()
    serveList([item(sessionId, over)])
    await refreshInbox()

    return alertIdFor(sessionId)
  }

  beforeEach(() => dispatchNativeNotification.mockReturnValue(true))

  it('opens the exact first result after a second alert lands, and keeps a batch on the Inbox', async () => {
    serveList([])
    await refreshInbox()
    // Agent A's run finishes, then agent B's, before the user clicks A's alert.
    serveList([item('a', { delivered_at: 1 })])
    await refreshInbox()
    serveList([item('b', { delivered_at: 2 }), item('a', { delivered_at: 1 })])
    await refreshInbox()

    serveLookup('a', [item('a', { delivered_at: 1 })])
    const first = await resolveInboxAlert(alertIdFor('a'))

    expect(first).toMatchObject({ item: { session_id: 'a' }, kind: 'open', profile: 'default' })
    expect(requestGatewayForAgent).toHaveBeenLastCalledWith('local', 'default', 'inbox.list', {
      limit: 1,
      session_id: 'a'
    })

    // Two results in one refresh: one batch alert with no exact target.
    serveList([item('c'), item('d'), item('b'), item('a')])
    await refreshInbox()
    const batch = dispatchNativeNotification.mock.calls.at(-1)?.[0] as { activate?: string; notifyId?: string }

    expect(batch).toMatchObject({ activate: '/inbox', tag: 'inbox' })
    expect(batch.notifyId).toBeUndefined()
    expect(await resolveInboxAlert(batch.notifyId)).toBeNull()
  })

  it('opens the successor the backend resolved through lineage, and calls a run removed only on its word', async () => {
    const id = await alertFor('a', { delivered_at: 5 })

    serveLookup('a', [item('a-2', { delivered_at: 5, job_id: 'job-a' })])
    expect(await resolveInboxAlert(id)).toMatchObject({ item: { session_id: 'a-2' }, kind: 'open' })

    serveLookup('a', [])
    expect(await resolveInboxAlert(id)).toEqual({ kind: 'inbox', profile: 'default', reason: 'removed' })
  })

  it('a newest page is no proof: a same-stamp sibling is not opened and a missing id is not removed', async () => {
    const id = await alertFor('a', { delivered_at: 5 })

    // An older backend ignores the lookup and answers its newest page (no echo).
    serveList([item('twin', { delivered_at: 5, job_id: 'job-a' })])
    expect(await resolveInboxAlert(id)).toEqual({ kind: 'inbox', profile: 'default', reason: 'unavailable' })
    serveList([])
    expect(await resolveInboxAlert(id)).toEqual({ kind: 'inbox', profile: 'default', reason: 'unavailable' })
  })

  it('an owner switch during the lookup never opens the result in the agent now on screen', async () => {
    const id = await alertFor('a')

    requestGatewayForAgent.mockImplementationOnce(async () => {
      $activeGatewayProfile.set('other')

      return { items: [item('a')], session_id: 'a', unread_count: 0 }
    })

    expect(await resolveInboxAlert(id)).toEqual({ kind: 'inbox', profile: 'default', reason: 'otherOwner' })
  })

  it('never reads another profile: a click after a switch lands on the Inbox naming the owner', async () => {
    const id = await alertFor('a')

    $activeGatewayProfile.set('other')
    requestGatewayForAgent.mockClear()

    expect(await resolveInboxAlert(id)).toEqual({ kind: 'inbox', profile: 'default', reason: 'otherOwner' })
    expect(requestGatewayForAgent).not.toHaveBeenCalled()
  })

  it('a renderer reload never reuses an alert id, so an old notification cannot name a new target', async () => {
    // Each load raises the first alert of its life for the same run; the ids must still differ.
    const raiseInFreshLoad = async () => {
      vi.resetModules()
      const load = await import('./inbox')
      dispatchNativeNotification.mockClear()
      serveList([])
      await load.refreshInbox()
      serveList([item('a')])
      await load.refreshInbox()
      load._resetInboxForTests()

      return { id: alertIdFor('a'), load }
    }

    const before = await raiseInFreshLoad()
    const after = await raiseInFreshLoad()

    expect(after.id).toBeTruthy()
    expect(after.id).not.toBe(before.id)
  })
})
