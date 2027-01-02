// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, HermesConnection } from '@/global'
import type { HermesGateway } from '@/hermes'
import { $connectionsRegistry, $pendingConnectionId } from '@/store/connections'
import { $gateway, setPrimaryGatewayConnectionId } from '@/store/gateway'
import { $dirtyPreviewUrls } from '@/store/preview-edit'
import { $connection } from '@/store/session'
import { reloadWithoutLaunchRoute, restartInPlace, restartOnConnection } from '@/store/windows'

import { followSavedGateways, noteOpening } from './follow-saved-gateways'

const popOut = vi.hoisted(() => ({ is: false }))
vi.mock(import('@/store/windows'), async importOriginal => {
  const real = await importOriginal()

  return {
    ...real,
    // What a window was opened as is read once, when its page loads.
    isMainWindow: () => !popOut.is && !real.isPeerInstanceWindow(),
    reloadWithoutLaunchRoute: vi.fn(),
    restartInPlace: vi.fn(),
    restartOnConnection: vi.fn()
  }
})

const saved = (ids: string[], primary = ids[0] ?? 'local') =>
  ({
    connections: [
      { id: 'local', kind: 'local', label: 'This device' },
      ...ids.map(id => ({ id, kind: 'remote', label: id }))
    ],
    primary,
    version: 2
  }) as unknown as DesktopConnectionsRegistry

const publish = (connectionId: null | string) => $connection.set({ connectionId } as unknown as HermesConnection)
/** Connected: the live socket and what the window shows agree. */
const show = (connectionId: null | string) => {
  setPrimaryGatewayConnectionId(connectionId)
  publish(connectionId)
}
const settle = () => new Promise(resolve => setTimeout(resolve, 0))
let onDisk = saved([])
const list = vi.fn(async () => onDisk)
let stop = () => undefined as void

/** The list as Electron has it; this window reads it when it is told of a change. */
const save = (next: DesktopConnectionsRegistry) => {
  onDisk = next
  $connectionsRegistry.set(next)
}

beforeEach(async () => {
  vi.stubGlobal('hermesDesktop', { connections: { list }, remoteOnlyBackend: true })
  save(saved(['a', 'b', 'c']))
  stop = followSavedGateways()
  show('a')
  vi.clearAllMocks()
})

afterEach(() => {
  stop()
  vi.stubGlobal('hermesDesktop', { remoteOnlyBackend: true })
  noteOpening(null)
  popOut.is = false
  window.history.replaceState(null, '', '/')
  $pendingConnectionId.set(null)
  setPrimaryGatewayConnectionId(null)
  $gateway.set(null)
  $connection.set(null)
  $connectionsRegistry.set(null)
  vi.unstubAllGlobals()
})

it('restarts on the primary when the gateway it shows is removed, and only then', async () => {
  save(saved(['a', 'c'], 'c'))
  await settle()
  expect(list).not.toHaveBeenCalled()
  expect(restartOnConnection).not.toHaveBeenCalled()

  save(saved(['b', 'c'], 'c'))
  await settle()
  expect(restartOnConnection).toHaveBeenCalledExactlyOnceWith('c')
})

it.each([
  ['the gateway the user is switching to', saved(['b', 'c'], 'b'), 'c', 'c'],
  ['the primary when that one is gone too', saved(['b', 'c'], 'c'), 'x', 'c'],
  ['any saved one when full Desktop is primary', saved(['b', 'c'], 'local'), null, 'b']
])('restarts on %s', async (_name, registry, pending, lands) => {
  $pendingConnectionId.set(pending)
  save(registry)
  await settle()
  expect(restartOnConnection).toHaveBeenCalledExactlyOnceWith(lands)
})

it.each([
  ['a remote before the added local agent', saved(['b', 'c'], ''), null, 'b'],
  ['the added local agent when it is primary', saved(['b', 'c'], 'local'), null, 'local'],
  ['the added local agent the user is switching to', saved(['b', 'c'], 'b'), 'local', 'local'],
  ['the added local agent when no remote is left', saved([], ''), null, 'local']
])('restarts on %s', async (_name, registry, pending, lands) => {
  vi.stubGlobal('hermesDesktop', { connections: { list }, localAgent: {}, remoteOnlyBackend: true })
  $pendingConnectionId.set(pending)
  save(registry)
  await settle()
  expect(restartOnConnection).toHaveBeenCalledExactlyOnceWith(lands)
})

it('restarts where it is when the added local agent is removed, even after its socket closed', async () => {
  stop()
  vi.stubGlobal('hermesDesktop', { connections: { list }, localAgent: {}, remoteOnlyBackend: true })
  stop = followSavedGateways()
  show('b')
  window.history.replaceState(null, '', '#/chat-on-b')
  const left = saved(['a', 'b'], 'a')
  save({ ...left, connections: left.connections.filter(row => row.id !== 'local') })
  await settle()
  expect(restartInPlace).toHaveBeenCalledExactlyOnceWith('b', 'default')
  expect(window.location.hash).toBe('#/chat-on-b')
})

it.each([
  ['remote', '#/chat-here'],
  ['local', '#/']
] as const)('when the added local agent is removed under an unnamed %s gateway', async (mode, hash) => {
  stop()
  vi.stubGlobal('hermesDesktop', { connections: { list }, localAgent: {}, remoteOnlyBackend: true })
  stop = followSavedGateways()
  setPrimaryGatewayConnectionId(null, mode)
  publish(null)
  window.history.replaceState(null, '', '#/chat-here')
  const left = saved(['a', 'b'], 'a')
  save({ ...left, connections: left.connections.filter(row => row.id !== 'local') })
  await settle()
  expect(window.location.hash).toBe(hash)
  expect(vi.mocked(restartInPlace).mock.calls).toEqual(mode === 'remote' ? [[null, 'default']] : [])
  expect(vi.mocked(restartOnConnection).mock.calls).toEqual(mode === 'remote' ? [] : [['a']])
})

it('restarts once, however many changes follow before the page is gone', async () => {
  save(saved(['b', 'c']))
  await settle()
  save(saved(['c']))
  show('x')
  await settle()
  expect(restartOnConnection).toHaveBeenCalledExactlyOnceWith('b')
})

it('waits for an unsaved file edit, then restarts on what is saved by then', async () => {
  $dirtyPreviewUrls.set({ 'file:///repo/notes.md': true })
  save(saved(['b', 'c'], 'b'))
  await settle()
  expect(restartOnConnection).not.toHaveBeenCalled()

  save(saved(['c']))
  $dirtyPreviewUrls.set({})
  await settle()
  expect(restartOnConnection).toHaveBeenCalledExactlyOnceWith('c')
})

it('holds the restart for an edit begun while the list was being read', async () => {
  save(saved(['b', 'c'], 'b'))
  expect(list).toHaveBeenCalledOnce()
  $dirtyPreviewUrls.set({ 'file:///repo/notes.md': true })
  await settle()
  const restartsWhileDirty = vi.mocked(restartOnConnection).mock.calls.length

  $dirtyPreviewUrls.set({})
  await settle()
  expect(restartsWhileDirty).toBe(0)
  expect(restartOnConnection).toHaveBeenCalledExactlyOnceWith('b')
})

it('returns to setup when none is left', async () => {
  save(saved([]))
  await settle()
  expect(reloadWithoutLaunchRoute).toHaveBeenCalledOnce()
  expect(restartOnConnection).not.toHaveBeenCalled()
})

it.each([
  ['#/chat-on-a?connection=a&profile=default', '#/'],
  ['#/settings?tab=gateway', '#/settings?tab=gateway']
])('restarts from %s at %s', async (open, lands) => {
  window.history.replaceState(null, '', open)
  save(saved(['b']))
  await settle()
  expect(restartOnConnection).toHaveBeenCalledOnce()
  expect(window.location.hash).toBe(lands)
})

it('leaves a gateway removed earlier when the window falls back to it', async () => {
  show('b')
  save(saved(['b', 'c'], 'c'))
  await settle()
  expect(restartOnConnection).not.toHaveBeenCalled()

  // The window's first gateway is where it goes when the one in front closes.
  show('a')
  await settle()
  expect(restartOnConnection).toHaveBeenCalledExactlyOnceWith('c')
})

it('goes by the live connection when the window already names another gateway', async () => {
  // The one in front was removed: the window's first gateway, removed before it, is live again
  // while the window is told the primary's name.
  setPrimaryGatewayConnectionId('a')
  publish('c')
  save(saved(['c']))
  await settle()
  expect(restartOnConnection).toHaveBeenCalledExactlyOnceWith('c')
})

it('leaves when the connection falls back to a removed gateway before the window names it', async () => {
  show('b')
  save(saved(['b', 'c'], 'c'))
  await settle()
  expect(restartOnConnection).not.toHaveBeenCalled()

  setPrimaryGatewayConnectionId('a')
  $gateway.set({} as HermesGateway)
  await settle()
  expect(restartOnConnection).toHaveBeenCalledExactlyOnceWith('c')
})

describe('a window that is still opening its gateway', () => {
  const target = vi.fn(async (): Promise<null | string> => null)

  const start = async (registry = saved(['a', 'b', 'c'])) => {
    stop()
    setPrimaryGatewayConnectionId(null)
    $connection.set(null)
    save(registry)
    vi.stubGlobal('hermesDesktop', { connections: { list }, getConnectionTarget: target, remoteOnlyBackend: true })
    stop = followSavedGateways()
  }

  // Not named: startup knows what a launch opens, a default or an address that is not in the list included.
  it.each([
    ['its route names it', { connectionId: 'b', profile: 'default' }, null],
    ['Electron works it out', null, 'b'],
    ['Electron works it out for a profile', { connectionId: null, profile: 'work' }, 'b']
  ])('launches again when that is removed: %s', async (_name, route, answer) => {
    await start()
    target.mockResolvedValue(answer)
    noteOpening(route)
    await settle()
    expect(target.mock.calls).toEqual(answer ? [[route?.profile]] : [])
    save(saved(['b', 'c'], 'c'))
    await settle()
    expect(reloadWithoutLaunchRoute).not.toHaveBeenCalled()

    save(saved(['c']))
    await settle()
    expect(reloadWithoutLaunchRoute).toHaveBeenCalledOnce()
    expect(restartOnConnection).not.toHaveBeenCalled()
  })

  it('leaves when the removal reaches this window before its target lookup finishes', async () => {
    await start()
    const slow = Promise.withResolvers<null | string>()
    target.mockReturnValueOnce(slow.promise)
    noteOpening(null)
    save(saved(['c']))
    slow.resolve('b')
    await settle()
    expect(reloadWithoutLaunchRoute).toHaveBeenCalledOnce()
  })

  it('leaves when the list already dropped the explicit launch target', async () => {
    await start(saved(['c']))
    noteOpening({ connectionId: 'b' })
    await settle()
    expect(reloadWithoutLaunchRoute).toHaveBeenCalledOnce()
  })

  it('leaves when the launch target was noted before following started', async () => {
    stop()
    setPrimaryGatewayConnectionId(null)
    $connection.set(null)
    save(saved(['c']))
    vi.stubGlobal('hermesDesktop', { connections: { list }, getConnectionTarget: target, remoteOnlyBackend: true })
    noteOpening({ connectionId: 'b' })
    stop = followSavedGateways()
    await settle()
    expect(reloadWithoutLaunchRoute).toHaveBeenCalledOnce()
  })

  it('goes by its latest try, also while the gateway it came from is still there', async () => {
    await start()
    show('a')
    const slow = Promise.withResolvers<null | string>()
    target.mockReturnValueOnce(slow.promise)
    noteOpening(null)
    noteOpening({ connectionId: 'c' })
    slow.resolve('b')
    await settle()
    save(saved(['a', 'c']))
    await settle()
    expect(reloadWithoutLaunchRoute).not.toHaveBeenCalled()

    save(saved(['a']))
    await settle()
    expect(reloadWithoutLaunchRoute).toHaveBeenCalledOnce()
  })

  it('goes by its connection once it has one', async () => {
    await start()
    noteOpening({ connectionId: 'b' })
    show('a')
    save(saved(['a', 'c']))
    await settle()
    expect(reloadWithoutLaunchRoute).not.toHaveBeenCalled()

    save(saved(['c']))
    await settle()
    expect(restartOnConnection).toHaveBeenCalledExactlyOnceWith('c')
  })

  it.each([
    ['in setup', async () => null],
    ['when Electron cannot say', () => Promise.reject(new Error('busy'))]
  ])('stays %s', async (_name, answer) => {
    await start(saved(['a', 'b'], ''))
    target.mockImplementationOnce(answer)
    noteOpening(null)
    save(saved(['b'], ''))
    await settle()
    expect(reloadWithoutLaunchRoute).not.toHaveBeenCalled()
    expect(restartOnConnection).not.toHaveBeenCalled()
  })
})

it('stays on a gateway that was just added, before it has read the new list', async () => {
  onDisk = saved(['a', 'b', 'c', 'new'])
  show('new')
  await settle()
  expect(list).toHaveBeenCalledOnce()
  expect(restartOnConnection).not.toHaveBeenCalled()
})

it('stays on an address that was never saved', async () => {
  show(null)
  save(saved([]))
  await settle()
  expect(reloadWithoutLaunchRoute).not.toHaveBeenCalled()
  expect(restartOnConnection).not.toHaveBeenCalled()
})

it('tries again on the next change when the list could not be read', async () => {
  vi.spyOn(console, 'warn').mockImplementation(() => undefined)
  list.mockRejectedValueOnce(new Error('busy'))
  save(saved(['b']))
  await settle()
  expect(restartOnConnection).not.toHaveBeenCalled()
  save(saved(['b']))
  await settle()
  expect(restartOnConnection).toHaveBeenCalledExactlyOnceWith('b')
})

it.each([
  ['restarts a second window', '/?peer=1', false, true, 1],
  ['leaves a pop-out alone', '/', true, true, 0],
  ['leaves full Desktop alone', '/', false, false, 0]
])('%s', async (_name, address, pop, remoteOnlyBackend, restarts) => {
  stop()
  popOut.is = pop
  window.history.replaceState(null, '', address)
  vi.stubGlobal('hermesDesktop', { connections: { list }, remoteOnlyBackend })
  stop = followSavedGateways()
  save(saved(['b']))
  await settle()
  expect(restartOnConnection).toHaveBeenCalledTimes(restarts)
})
