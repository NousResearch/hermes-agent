import { beforeEach, expect, it, vi } from 'vitest'

// Minimal ipcRenderer whose listeners the test can emit into in any order, so
// the preload can be driven the way main drives it: a state push landing before
// the window's React tree subscribes.
const ipc = vi.hoisted(() => {
  type Listener = (event: unknown, payload: unknown) => void
  const listeners = new Map<string, Set<Listener>>()

  return {
    listeners,
    on: vi.fn((channel: string, listener: Listener) => {
      const set = listeners.get(channel) ?? new Set<Listener>()
      set.add(listener)
      listeners.set(channel, set)
    }),
    removeListener: vi.fn((channel: string, listener: Listener) => {
      listeners.get(channel)?.delete(listener)
    }),
    emit: (channel: string, payload: unknown) => {
      for (const listener of listeners.get(channel) ?? []) {
        listener({}, payload)
      }
    },
    exposeInMainWorld: vi.fn(),
    send: vi.fn(),
    sendSync: vi.fn((): unknown => ({})),
    invoke: vi.fn(async (): Promise<unknown> => ({ ok: true }))
  }
})

vi.mock('electron', () => ({
  contextBridge: { exposeInMainWorld: ipc.exposeInMainWorld },
  ipcRenderer: {
    on: ipc.on,
    removeListener: ipc.removeListener,
    send: ipc.send,
    sendSync: ipc.sendSync,
    invoke: ipc.invoke
  },
  webFrame: {},
  webUtils: {}
}))

type QuickEntryBridge = {
  onState: (callback: (payload: unknown) => void) => () => void
}

// Each case needs a virgin preload module: the state cache lives at module
// scope, exactly as it does in a freshly spawned quick window.
beforeEach(() => {
  vi.resetModules()
  ipc.listeners.clear()
  ipc.exposeInMainWorld.mockClear()
})

async function quickEntryBridge(): Promise<QuickEntryBridge> {
  await import('./preload')

  const registration = ipc.exposeInMainWorld.mock.calls.find(([name]) => name === 'hermesDesktop')
  const bridge = registration?.[1] as { quickEntry?: QuickEntryBridge } | undefined

  expect(bridge?.quickEntry?.onState).toBeTypeOf('function')

  return bridge!.quickEntry!
}

it('replays the state push that landed before the quick window subscribed', async (): Promise<void> => {
  const bridge = await quickEntryBridge()
  const payload = { connected: true, sessions: [] as unknown[] }

  // Main replays `quickEntryLastState` on did-finish-load, which fires before
  // the dynamic import mounts the app: nobody is listening yet.
  ipc.emit('hermes:quick-entry:state', payload)

  const seen: unknown[] = []
  bridge.onState(next => seen.push(next))

  expect(seen).toEqual([payload])
})

it('still delivers live pushes after a late subscriber arrives', async (): Promise<void> => {
  const bridge = await quickEntryBridge()
  const seen: unknown[] = []

  ipc.emit('hermes:quick-entry:state', { connected: false, sessions: [] })
  const off = bridge.onState(next => seen.push(next))
  ipc.emit('hermes:quick-entry:state', { connected: true, sessions: ['s1'] })
  off()
  ipc.emit('hermes:quick-entry:state', { connected: false, sessions: [] })

  expect(seen).toEqual([{ connected: false, sessions: [] }, { connected: true, sessions: ['s1'] }])
})

it('replays nothing when main has never pushed a state', async (): Promise<void> => {
  const bridge = await quickEntryBridge()
  const seen: unknown[] = []

  bridge.onState(next => seen.push(next))

  expect(seen).toEqual([])
})
