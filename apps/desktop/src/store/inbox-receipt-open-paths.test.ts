import { atom, type WritableAtom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'

// The real Inbox store and the real display watcher, wired as at boot; only the wire and the layout's
// focused pane are stand-ins. The "backend" keeps one result's read state with its read revision.
const focus = vi.hoisted(() => ({ isTile: null as unknown, storedId: null as unknown }))

vi.mock('./session-focus', () => {
  focus.storedId = atom<null | string>(null)
  focus.isTile = atom(false)

  return {
    $focusedSessionIsTile: focus.isTile,
    $focusedStoredSessionId: focus.storedId,
    TILE_PANE_PREFIX: 'session-tile:'
  }
})

const wire = vi.hoisted(() => ({
  backend: { read_revision: 1, unread: true },
  // An older kept result past the listed page (`c`): reached only by the one-result lookup.
  older: { read_revision: 4, unread: true } as null | { read_revision: number; unread: boolean },
  reads: [] as Record<string, unknown>[],
  setUnread: vi.fn(() => Promise.resolve({ ok: true }))
}))

vi.mock('@/hermes', () => ({ setApiRequestProfile: () => {}, setSessionUnreadRemote: wire.setUnread }))
vi.mock('@/app/cron/open-cron-run', () => ({ openCronRun: vi.fn() }))
vi.mock('@/app/open-session', () => ({ openSession: vi.fn() }))
vi.mock('@/app/routes', () => ({ INBOX_ROUTE: '/inbox' }))
vi.mock('@/store/native-notifications', () => ({ dispatchNativeNotification: vi.fn() }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<object>()),
  requestGatewayForAgent: vi.fn(async (_connection: unknown, _profile: unknown, method: string, params: any) => {
    const { backend } = wire

    if (method === 'inbox.list' && params.session_id !== undefined) {
      const item = params.session_id === 'c' ? wire.older : null

      return {
        items: item ? [{ delivered_at: 0, job_id: 'j', job_name: 'J', preview: 'p', running: false, session_id: 'c', ...item }] : [],
        session_id: params.session_id,
        unread_count: 0
      }
    }

    if (method === 'inbox.list') {
      return {
        items: [
          { delivered_at: 1, job_id: 'j', job_name: 'J', preview: 'p', running: false, session_id: 'a', ...backend }
        ],
        unread_count: backend.unread ? 1 : 0
      }
    }

    if (method === 'inbox.read' && params.session_id === 'c') {
      wire.reads.push(params)
      const older = wire.older!

      if (params.read_revision !== older.read_revision) {
        return { applied: false, session_id: 'c', ...older }
      }

      wire.older = { read_revision: older.read_revision + 1, unread: !params.read }

      return { applied: true, session_id: 'c', ...wire.older }
    }

    if (method === 'inbox.read') {
      wire.reads.push(params)

      // A read naming an older revision than the backend's is refused: another client changed it since.
      if (params.read && params.read_revision !== undefined && params.read_revision !== backend.read_revision) {
        return { applied: false, session_id: 'a', ...backend }
      }

      backend.unread = !params.read
      backend.read_revision += 1

      return { applied: true, session_id: 'a', ...backend }
    }

    throw new Error(`unexpected ${method}`)
  })
}))

import { $inboxItems, _resetInboxForTests, refreshInbox, watchInbox } from './inbox'
import { $activeSessionId, $gatewayState, $sessions, setSelectedStoredSessionId } from './session'
import { $chatViewCover, watchOpenedSessionReads } from './session-display'
import { noteUserSessionOpen } from './session-open-intent'
import { $sessionStates, $sessionTiles, publishSessionState } from './session-states'

const focused = () => focus.storedId as WritableAtom<null | string>
const settle = async () => {
  for (let i = 0; i < 6; i += 1) {
    await new Promise<void>(resolve => setTimeout(resolve, 0))
  }
}

let hasFocus = true

class FakeDocument extends EventTarget {
  get visibilityState() {
    return 'visible'
  }

  hasFocus() {
    return hasFocus
  }
}

/** A route, recovery or reconnect selecting `a` and resuming its transcript into the main pane. */
async function selectAndShow(runtimeId: string) {
  setSelectedStoredSessionId('a')
  focused().set('a')
  publishSessionState(runtimeId, createClientSessionState('a'))
  $activeSessionId.set(runtimeId)
  await settle()
}

const stops: (() => void)[] = []

beforeEach(async () => {
  vi.stubGlobal('document', new FakeDocument())
  vi.stubGlobal('window', new EventTarget())
  hasFocus = true
  wire.backend = { read_revision: 1, unread: true }
  wire.older = { read_revision: 4, unread: true }
  wire.reads = []
  wire.setUnread.mockClear()
  _resetInboxForTests()
  $chatViewCover.set('none')
  $sessionTiles.set([])
  $sessionStates.set({})
  $sessions.set([{ id: 'a', unread: true } as never])
  focused().set(null)
  $gatewayState.set('open')
  stops.push(watchOpenedSessionReads(), watchInbox())
  await refreshInbox()
})

afterEach(() => {
  stops.splice(0).forEach(stop => stop())
  setSelectedStoredSessionId(null)
  $activeSessionId.set(null)
  vi.unstubAllGlobals()
})

describe('an Inbox result opened by a route keeps its versioned read receipt (PR #170300 display12)', () => {
  it('holds the revision seen at selection through focus and a reconnect; only a deliberate open clears it', async () => {
    hasFocus = false // opened by route while another app has focus
    await selectAndShow('rt-1')
    expect(wire.reads).toEqual([])

    // The phone marks it unread again (revision 2) while the receipt is held; the app's list shows it.
    wire.backend = { read_revision: 2, unread: true }
    await refreshInbox()

    hasFocus = true // the user brings the window forward
    window.dispatchEvent(new Event('focus'))
    await settle()
    expect(wire.setUnread).not.toHaveBeenCalled() // never the sidebar's unversioned clear
    expect(wire.reads).toEqual([{ read: true, read_revision: 1, session_id: 'a' }])
    expect(wire.backend).toEqual({ read_revision: 2, unread: true }) // refused: the phone's mark stands
    expect($inboxItems.get()[0].unread).toBe(true)

    // The backend restarts; the renderer re-binds and re-selects the open chat on its own.
    focused().set(null)
    $activeSessionId.set(null)
    await settle()
    await selectAndShow('rt-2')
    await refreshInbox()
    expect(wire.reads).toHaveLength(1)
    expect(wire.setUnread).not.toHaveBeenCalled()
    expect(wire.backend.unread).toBe(true)

    // The person opens it again: a fresh receipt at the revision current now clears it.
    noteUserSessionOpen('a')
    await selectAndShow('rt-2')
    expect(wire.reads.at(-1)).toEqual({ read: true, read_revision: 2, session_id: 'a' })
    expect(wire.backend.unread).toBe(false)
    expect(wire.setUnread).not.toHaveBeenCalled()
  })

  it('a result the Inbox does not list takes a receipt at the revision current at selection', async () => {
    // A cron run older than the listed page, opened by a route while another app has focus.
    $sessions.set([{ id: 'a', unread: true } as never, { id: 'c', source: 'cron', unread: true } as never])
    hasFocus = false
    setSelectedStoredSessionId('c')
    focused().set('c')
    publishSessionState('rt-c', createClientSessionState('c'))
    $activeSessionId.set('rt-c')
    await settle()

    // The phone reads it and marks it unread again (revision 6) before the window is focused.
    wire.older = { read_revision: 6, unread: true }
    hasFocus = true
    window.dispatchEvent(new Event('focus'))
    await settle()
    expect(wire.setUnread).not.toHaveBeenCalled() // never the sidebar's unversioned clear
    expect(wire.reads).toEqual([{ read: true, read_revision: 4, session_id: 'c' }])
    expect(wire.older).toEqual({ read_revision: 6, unread: true }) // refused: the phone's mark stands

    // A deliberate open looks it up again and clears it at the revision current now.
    noteUserSessionOpen('c')
    await settle()
    expect(wire.reads.at(-1)).toEqual({ read: true, read_revision: 6, session_id: 'c' })
    expect(wire.older).toEqual({ read_revision: 7, unread: false })
    expect(wire.setUnread).not.toHaveBeenCalled()
  })

  it('a deliberate reopen while the transcript loads replaces the waiting receipt; one write, no duplicates (review 4930667455)', async () => {
    noteUserSessionOpen('a') // the first click: armed at revision 1
    setSelectedStoredSessionId('a')
    focused().set('a') // selected; the transcript is still loading
    await settle()

    // The phone marks it unread again (revision 2) while loading; a reconnect re-selects it on its own.
    wire.backend = { read_revision: 2, unread: true }
    await refreshInbox()
    setSelectedStoredSessionId('a')
    await settle()

    noteUserSessionOpen('a') // the user clicks the row again before it loads
    await settle()
    publishSessionState('rt-1', createClientSessionState('a'))
    $activeSessionId.set('rt-1')
    await settle()
    expect(wire.reads).toEqual([{ read: true, read_revision: 2, session_id: 'a' }])
    expect(wire.backend.unread).toBe(false)

    noteUserSessionOpen('a') // clicking it again once read writes nothing more
    await settle()
    expect(wire.reads).toHaveLength(1)
    expect(wire.setUnread).not.toHaveBeenCalled()
  })

  it('an accepted receipt for an unlisted result never blocks a later deliberate reopen (review 4930667476)', async () => {
    $sessions.set([{ id: 'a', unread: true } as never, { id: 'c', source: 'cron', unread: true } as never])
    setSelectedStoredSessionId('c')
    focused().set('c')
    publishSessionState('rt-c', createClientSessionState('c'))
    $activeSessionId.set('rt-c')
    await settle()
    expect(wire.older).toEqual({ read_revision: 5, unread: false }) // accepted; no list ever shows `c`

    wire.older = { read_revision: 6, unread: true } // the phone marks it unread again
    await refreshInbox()
    noteUserSessionOpen('c') // reopened from the sidebar while it stays on screen
    await settle()
    expect(wire.reads.at(-1)).toEqual({ read: true, read_revision: 6, session_id: 'c' })
    expect(wire.older).toEqual({ read_revision: 7, unread: false })
    expect(wire.setUnread).not.toHaveBeenCalled()
  })

  it('uses the alert lookup revision even when a newer page arrives before display', async () => {
    const { openInboxItem } = await import('@/app/inbox/open-inbox-alert')
    const item = { ...$inboxItems.get()[0], session_id: 'c', read_revision: 4 }
    openInboxItem(item, 'default', vi.fn())
    wire.older = { read_revision: 6, unread: true }
    $inboxItems.set([{ ...item, read_revision: 6 }])
    setSelectedStoredSessionId('c')
    focused().set('c')
    publishSessionState('rt-c', createClientSessionState('c'))
    $activeSessionId.set('rt-c')
    await settle()
    expect(wire.reads).toEqual([{ read: true, read_revision: 4, session_id: 'c' }])
    expect(wire.older).toEqual({ read_revision: 6, unread: true })
  })

  it('a read result whose continued chat is unread takes the receipt; only acceptance clears the chat', async () => {
    // Continued as a chat: the Inbox keeps it read, the chat's later turns badge its sidebar row.
    wire.backend = { read_revision: 1, unread: false }
    await refreshInbox()
    hasFocus = false
    await selectAndShow('rt-1')

    // Another client writes a newer read revision while the receipt is held: it is refused.
    wire.backend = { read_revision: 2, unread: false }
    await refreshInbox()
    hasFocus = true
    window.dispatchEvent(new Event('focus'))
    await settle()
    expect(wire.reads).toEqual([{ read: true, read_revision: 1, session_id: 'a' }])
    expect($sessions.get()[0].unread).toBe(true) // never cleared on a stale revision
    expect(wire.setUnread).not.toHaveBeenCalled()

    // A deliberate open writes at the revision current now; the accepted receipt clears the chat.
    noteUserSessionOpen('a')
    await selectAndShow('rt-1')
    expect(wire.reads.at(-1)).toEqual({ read: true, read_revision: 2, session_id: 'a' })
    expect($sessions.get()[0].unread).toBe(false)
    expect($inboxItems.get()[0].unread).toBe(false)
    expect(wire.setUnread).not.toHaveBeenCalled()
  })

  it('an unlisted result read in the Inbox whose chat is unread takes the receipt at its revision', async () => {
    wire.older = { read_revision: 4, unread: false }
    $sessions.set([{ id: 'a', unread: false } as never, { id: 'c', source: 'cron', unread: true } as never])
    setSelectedStoredSessionId('c')
    focused().set('c')
    publishSessionState('rt-c', createClientSessionState('c'))
    $activeSessionId.set('rt-c')
    await settle()
    expect(wire.reads).toEqual([{ read: true, read_revision: 4, session_id: 'c' }])
    expect($sessions.get()[1].unread).toBe(false)
    expect(wire.setUnread).not.toHaveBeenCalled()
  })

  it('a read result whose continued chat shows unread in the sidebar still advances its watermark (review 4929535514)', async () => {
    // Read in the Inbox (revision 3); newer messages in the continued chat lit the sidebar's dot.
    wire.backend = { read_revision: 3, unread: false }
    await refreshInbox()
    await selectAndShow('rt-1')
    expect(wire.reads).toEqual([{ read: true, read_revision: 3, session_id: 'a' }])
    expect(wire.setUnread).not.toHaveBeenCalled() // the versioned receipt, never the unversioned clear
    expect($inboxItems.get()[0].unread).toBe(false)
  })

  it('a read result whose chat is read everywhere writes nothing on open', async () => {
    wire.backend = { read_revision: 3, unread: false }
    $sessions.set([{ id: 'a', unread: false } as never])
    await refreshInbox()
    await selectAndShow('rt-1')
    expect(wire.reads).toEqual([])
    expect(wire.setUnread).not.toHaveBeenCalled()
  })

  it('a cron chat the backend says is no kept result keeps the sidebar clear', async () => {
    wire.older = null
    $sessions.set([{ id: 'c', source: 'cron', unread: true } as never])
    setSelectedStoredSessionId('c')
    focused().set('c')
    publishSessionState('rt-c', createClientSessionState('c'))
    $activeSessionId.set('rt-c')
    await settle()
    expect(wire.setUnread).toHaveBeenCalledTimes(1)
    expect(wire.reads).toEqual([])
  })

  it('leaves a chat the Inbox does not list to the sidebar clear', async () => {
    $sessions.set([{ id: 'b', unread: true } as never])
    setSelectedStoredSessionId('b')
    focused().set('b')
    publishSessionState('rt-b', createClientSessionState('b'))
    $activeSessionId.set('rt-b')
    await settle()
    expect(wire.setUnread).toHaveBeenCalledTimes(1)
    expect(wire.reads).toEqual([])
  })
})
