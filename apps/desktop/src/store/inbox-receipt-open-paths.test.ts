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
  reads: [] as Record<string, unknown>[],
  setUnread: vi.fn(() => Promise.resolve({ ok: true }))
}))

vi.mock('@/hermes', () => ({ setApiRequestProfile: () => {}, setSessionUnreadRemote: wire.setUnread }))
vi.mock('@/app/routes', () => ({ INBOX_ROUTE: '/inbox' }))
vi.mock('@/store/native-notifications', () => ({ dispatchNativeNotification: vi.fn() }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<object>()),
  requestGatewayForAgent: vi.fn(async (_connection: unknown, _profile: unknown, method: string, params: any) => {
    const { backend } = wire

    if (method === 'inbox.list') {
      return {
        items: [
          { delivered_at: 1, job_id: 'j', job_name: 'J', preview: 'p', running: false, session_id: 'a', ...backend }
        ],
        unread_count: backend.unread ? 1 : 0
      }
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
