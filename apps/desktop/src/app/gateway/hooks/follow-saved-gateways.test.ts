// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, HermesConnection } from '@/global'
import { $connectionsRegistry, $pendingConnectionId } from '@/store/connections'
import { $connection } from '@/store/session'
import { reloadWithoutLaunchRoute, restartOnConnection } from '@/store/windows'

import { followSavedGateways } from './follow-saved-gateways'

const popOut = vi.hoisted(() => ({ is: false }))
vi.mock(import('@/store/windows'), async importOriginal => ({
  ...(await importOriginal()),
  // What a window was opened as is read once, when its page loads.
  isMainWindow: () => !popOut.is && !window.location.search,
  reloadWithoutLaunchRoute: vi.fn(),
  restartOnConnection: vi.fn()
}))

const saved = (ids: string[], primary = ids[0] ?? 'local') =>
  ({
    connections: [
      { id: 'local', kind: 'local', label: 'This device' },
      ...ids.map(id => ({ id, kind: 'remote', label: id }))
    ],
    primary,
    version: 2
  }) as unknown as DesktopConnectionsRegistry

const show = (connectionId: null | string) => $connection.set({ connectionId } as unknown as HermesConnection)
const settle = () => new Promise(resolve => setTimeout(resolve, 0))
let onDisk = saved([])
const list = vi.fn(async () => onDisk)
let stop = () => undefined as void

/** The list as Electron has it; this window reads it when it is told of a change. */
const save = (next: DesktopConnectionsRegistry) => {
  onDisk = next
  $connectionsRegistry.set(next)
}

beforeEach(() => {
  vi.clearAllMocks()
  vi.stubGlobal('hermesDesktop', { connections: { list }, remoteOnlyBackend: true })
  save(saved(['a', 'b', 'c']))
  show('a')
  stop = followSavedGateways()
})

afterEach(() => {
  stop()
  popOut.is = false
  window.history.replaceState(null, '', '/')
  $pendingConnectionId.set(null)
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
