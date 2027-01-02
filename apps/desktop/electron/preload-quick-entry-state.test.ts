import { beforeEach, expect, it, vi } from 'vitest'

// Tripwire for the boot race in HADESK-1348: main replays the cached quick-
// entry state on `did-finish-load`, which lands before the quick renderer's
// React effect calls `quickEntry.onState`. The preload must keep that payload
// and hand it to the first subscriber, then keep forwarding live updates.

const listeners = new Map<string, Array<(...args: unknown[]) => void>>()

const host = vi.hoisted(() => ({
  exposeInMainWorld: vi.fn(),
  send: vi.fn<(channel: string, ...args: unknown[]) => void>(),
  sendSync: vi.fn((): unknown => ({})),
  on: vi.fn((channel: string, listener: (...args: unknown[]) => void) => {
    const existing = listeners.get(channel)

    if (existing) {
      existing.push(listener)
    } else {
      listeners.set(channel, [listener])
    }
  }),
  removeListener: vi.fn()
}))

vi.mock('electron', () => ({
  contextBridge: { exposeInMainWorld: host.exposeInMainWorld },
  ipcRenderer: { send: host.send, sendSync: host.sendSync, on: host.on, removeListener: host.removeListener },
  webFrame: {},
  webUtils: {}
}))

beforeEach(() => {
  vi.resetModules()
  listeners.clear()
  host.exposeInMainWorld.mockClear()
})

function emit(channel: string, payload: unknown): void {
  for (const listener of listeners.get(channel) ?? []) {
    listener({}, payload)
  }
}

type QuickEntryBridge = { onState: (listener: (payload: unknown) => void) => () => void }

async function loadQuickEntryBridge(): Promise<QuickEntryBridge> {
  // Imported per test (after vi.resetModules) to start from a fresh module-level
  // buffer; a static import would share the first test's buffered state.
  await import('./preload')
  const registration = host.exposeInMainWorld.mock.calls.at(-1)

  expect(registration).toBeDefined()

  const exposed = registration![1] as { quickEntry: QuickEntryBridge }

  return exposed.quickEntry
}

it('hands the latest state that arrived before subscription to the first subscriber', async (): Promise<void> => {
  const bridge = await loadQuickEntryBridge()
  const stale = { connected: false, sessions: [] }
  const latest = { connected: true, locale: 'en', sessions: [{ id: 'one', title: 'One' }] }

  emit('hermes:quick-entry:state', stale)
  emit('hermes:quick-entry:state', latest)

  const received: unknown[] = []
  bridge.onState(payload => received.push(payload))

  expect(received).toEqual([latest])
})

it('keeps delivering live pushes and stops after unsubscribe', async (): Promise<void> => {
  const bridge = await loadQuickEntryBridge()
  const received: unknown[] = []
  const unsubscribe = bridge.onState(payload => received.push(payload))

  expect(received).toEqual([])

  emit('hermes:quick-entry:state', { connected: true })
  unsubscribe()
  emit('hermes:quick-entry:state', { connected: false })

  expect(received).toEqual([{ connected: true }])
})

it('unsubscribing one subscriber neither silences the others nor clears the buffer', async (): Promise<void> => {
  const bridge = await loadQuickEntryBridge()
  const first: unknown[] = []
  const second: unknown[] = []
  const unsubscribeFirst = bridge.onState(payload => first.push(payload))

  bridge.onState(payload => second.push(payload))
  emit('hermes:quick-entry:state', { connected: true })
  unsubscribeFirst()
  emit('hermes:quick-entry:state', { connected: false })

  expect(first).toEqual([{ connected: true }])
  expect(second).toEqual([{ connected: true }, { connected: false }])

  const late: unknown[] = []
  bridge.onState(payload => late.push(payload))
  expect(late).toEqual([{ connected: false }])
})

it('replays the current state once to a listener that joins during a fan-out', async (): Promise<void> => {
  const quickEntry = await loadQuickEntryBridge()
  const received: unknown[] = []
  let joined = false

  quickEntry.onState(() => {
    if (joined) {
      return
    }

    joined = true
    quickEntry.onState(payload => received.push(payload))
  })

  emit('hermes:quick-entry:state', { connected: true })

  expect(received).toEqual([{ connected: true }])
})

it('skips a subscriber removed by an earlier listener during the same push', async (): Promise<void> => {
  const quickEntry = await loadQuickEntryBridge()
  const removed: unknown[] = []
  const kept: unknown[] = []
  let stopRemoved: (() => void) | undefined

  quickEntry.onState(() => stopRemoved?.())
  stopRemoved = quickEntry.onState(payload => removed.push(payload))
  quickEntry.onState(payload => kept.push(payload))

  emit('hermes:quick-entry:state', { connected: true })

  expect(removed).toEqual([])
  expect(kept).toEqual([{ connected: true }])
})
