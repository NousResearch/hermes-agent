import { atom, type WritableAtom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'

// A result popped out to its own window (another owner's same-id chat holds it in the clicking window).
// The real Inbox store, hand-off and display watcher as a session window boots them; only the wire, the
// focused pane and the cross-window relay (Electron IPC between the app's windows) are stand-ins.
const focus = vi.hoisted(() => ({ isTile: null as unknown, storedId: null as unknown }))

vi.mock('./session-focus', () => {
  focus.storedId = atom<null | string>(null)
  focus.isTile = atom(false)

  return { $focusedSessionIsTile: focus.isTile, $focusedStoredSessionId: focus.storedId, TILE_PANE_PREFIX: 'session-tile:' }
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
    const item = { delivered_at: 1, job_id: 'j', job_name: 'J', preview: 'p', running: false, session_id: 'a' }

    if (method === 'inbox.list') {
      return { items: [{ ...item, ...wire.backend }], session_id: params.session_id, unread_count: 0 }
    }

    if (method === 'inbox.read') {
      wire.reads.push(params)

      if (params.read_revision !== undefined && params.read_revision !== wire.backend.read_revision) {
        return { applied: false, session_id: 'a', ...wire.backend }
      }

      wire.backend = { read_revision: wire.backend.read_revision + 1, unread: !params.read }

      return { applied: true, session_id: 'a', ...wire.backend }
    }

    throw new Error(`unexpected ${method}`)
  })
}))

import { _resetInboxForTests, watchInboxReceipts } from './inbox'
import { _resetInboxReceiptOffersForTests, answerInboxReceiptAsks, offerInboxReceipt } from './inbox-receipt-handoff'
import { $activeSessionId, $gatewayState, $sessions, setSelectedStoredSessionId } from './session'
import { $chatViewCover, watchOpenedSessionReads } from './session-display'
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

async function show(runtimeId: string) {
  setSelectedStoredSessionId('a')
  focused().set('a')
  publishSessionState(runtimeId, createClientSessionState('a'))
  $activeSessionId.set(runtimeId)
  await settle()
}

async function bringForward() {
  hasFocus = true
  window.dispatchEvent(new Event('focus'))
  await settle()
}

const stops: (() => void)[] = []

beforeEach(() => {
  const listeners = new Set<(payload: unknown) => void>()
  const relay = {
    onMessage: (callback: (payload: unknown) => void) => (listeners.add(callback), () => listeners.delete(callback)),
    send: (payload: unknown) => queueMicrotask(() => listeners.forEach(listener => listener(payload)))
  }

  vi.stubGlobal('document', new FakeDocument())
  vi.stubGlobal('window', Object.assign(new EventTarget(), { hermesDesktop: { windowRelay: relay } }))
  hasFocus = false
  wire.backend = { read_revision: 1, unread: true }
  wire.reads = []
  wire.setUnread.mockClear()
  _resetInboxForTests()
  _resetInboxReceiptOffersForTests()
  $chatViewCover.set('none')
  $sessionTiles.set([])
  $sessionStates.set({})
  $sessions.set([{ id: 'a', source: 'cron', unread: true } as never])
  focused().set(null)
  $gatewayState.set('open')
  // The clicking window answers asks; the pop-out boots its display watcher and receipt watcher.
  stops.push(answerInboxReceiptAsks())
})

afterEach(() => {
  stops.splice(0).forEach(stop => stop())
  setSelectedStoredSessionId(null)
  $activeSessionId.set(null)
  vi.unstubAllGlobals()
})

describe('a popped-out Inbox result takes the receipt at the revision clicked (review 4930951343)', () => {
  it('a new pop-out never clears a mark-unread made while it loads or waits for focus', async () => {
    offerInboxReceipt({ connectionId: null, profile: 'default' }, 'a', 1) // clicked at revision 1
    stops.push(watchOpenedSessionReads(), watchInboxReceipts(() => 'a'))
    await settle()

    // The phone reads it and marks it unread again (revision 3) while the pop-out loads.
    wire.backend = { read_revision: 3, unread: true }
    await show('rt-1')
    await bringForward()

    expect(wire.setUnread).not.toHaveBeenCalled() // never the sidebar's unversioned clear
    expect(wire.reads).toEqual([{ read: true, read_revision: 1, session_id: 'a' }])
    expect(wire.backend).toEqual({ read_revision: 3, unread: true }) // refused: the phone's mark stands
  })

  it('a pop-out already open for the result (reused, not reloaded) takes the broadcast receipt', async () => {
    stops.push(watchOpenedSessionReads(), watchInboxReceipts(() => 'a'))
    wire.backend = { read_revision: 2, unread: true }
    await show('rt-1')
    await bringForward() // already looked at: its own receipt at revision 2 cleared it
    expect(wire.backend).toEqual({ read_revision: 3, unread: false })

    // Marked unread elsewhere (revision 4); the window sits behind the app; the result is clicked.
    hasFocus = false
    wire.backend = { read_revision: 4, unread: true }
    offerInboxReceipt({ connectionId: 'local', profile: 'default' }, 'a', 4)
    await settle()
    await bringForward()

    expect(wire.setUnread).not.toHaveBeenCalled()
    expect(wire.reads.at(-1)).toEqual({ read: true, read_revision: 4, session_id: 'a' })
    expect(wire.backend).toEqual({ read_revision: 5, unread: false })
  })
})
