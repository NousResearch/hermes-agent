import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, expect, test, vi } from 'vitest'

import type { ConnectionRegistry } from '../connection-registry'

import type { LocalAgentRouting } from './routing'

afterEach(() => {
  vi.unstubAllGlobals()
  vi.resetModules()
})

async function light(primary: string, remotes = ['lab', 'home']) {
  vi.stubGlobal('__HERMES_INSTALL_STAMP__', { payload: 'light', updateMechanism: 'electron-updater' })
  const stamp = await import('../install-stamp')
  const routes = await import('../desktop-remote-route')
  const routing = await import('./routing')
  const { normalizeRegistry } = await import('../connection-registry')
  const { createFirstRunSetupGate } = await import('../first-run-setup-gate')
  const { runPrimaryBackendStartup } = await import('../primary-backend-startup')
  const hideChoice = vi.fn()
  const gate = createFirstRunSetupGate({ stuckAfterMs: 0, hideChoice })
  const disk = {
    config: { mode: 'local' } as Record<string, any>,
    registry: normalizeRegistry({
      version: 2,
      primary,
      launchMode: 'primary',
      lastUsed: primary,
      connections: [
        { id: 'local', kind: 'local', label: 'This device' },
        ...remotes.map(id => ({ id, kind: 'remote', label: id, url: `https://${id}.example` }))
      ]
    })
  }
  const io: LocalAgentRouting = {
    readRegistry: () => disk.registry,
    writeRegistry: next => void (disk.registry = next),
    readConfig: () => disk.config,
    writeConfig: next => void (disk.config = next),
    route: registry => routes.resolveDesktopRemoteRoute({ config: disk.config, registry }),
    assertCanChange: () => undefined,
    announce: vi.fn(),
    resumeSetup: gate.openAddedAgent,
    clearFailure: vi.fn(),
    primaryIsRemote: () => null,
    teardownPrimary: vi.fn(async () => undefined),
    resetPrimary: vi.fn(async () => undefined),
    applyPrimary: vi.fn(),
    pool: new Map<string, { remote?: boolean }>([
      ['conn:local::work', {}],
      ['work', {}],
      ['conn:lab::work', { remote: true }]
    ])
  }
  const boots = (registry: ConnectionRegistry = disk.registry) => io.route(registry)?.connectionId ?? 'local'
  const add = () => {
    const fallback = routing.currentRemote(io)
    stamp.setAddedLocalAgent({ fallback })

    return fallback
  }
  const open = () =>
    routing.openAsPrimary(io, change => {
      stamp.setAddedLocalAgent({ fallback: '' })

      return change()
    })
  const remove = (fallback: string) => {
    stamp.setAddedLocalAgent(null)

    return routing.leaveRemoved(io, fallback)
  }
  const start = (prepare: () => { kind: string } = () => ({ kind: 'python' })) =>
    runPrimaryBackendStartup({
      assertCurrentAttempt: () => undefined,
      connectRemote: async id => id,
      ensureLocalRuntime: async backend => (backend.kind === 'python' ? 'runtime' : backend.kind),
      prepareLocalBackend: prepare,
      resolveRemote: async () => io.route(routes.availableConnections(disk.registry))?.connectionId ?? null,
      waitForDecision: gate.wait,
      waitForLocalStart: async () => undefined
    })

  return { add, boots, disk, gate, hideChoice, io, open, remove, routes, stamp, start }
}

test('adding from Settings keeps the remote in front without rewriting the shared list', async () => {
  const app = await light('local')
  app.disk.registry = { ...app.disk.registry, launchMode: 'last-used', lastUsed: 'home' }
  const before = app.disk.registry

  expect(app.add()).toBe('home')
  expect(app.boots()).toBe('home')
  expect(app.disk.registry).toBe(before)
  expect(app.routes.availableConnections(before).connections.map(row => row.id)).toContain('local')
  expect(app.stamp.installShape()).toBe('bundled')
})

test('opening setup’s new agent continues the waiting boot and hides setup', async () => {
  const app = await light('local', [])
  const boot = app.start()
  await vi.waitFor(() => expect(app.gate.hasWaiter()).toBe(true))
  app.add()
  await app.open()

  await expect(boot).resolves.toEqual({ kind: 'local', backend: 'runtime' })
  expect(app.hideChoice).toHaveBeenCalledOnce()
  expect(app.io.teardownPrimary).not.toHaveBeenCalled()
})

test('opening as primary outranks a saved route, and removing returns to a saved remote', async () => {
  const app = await light('lab')
  app.disk.config = { mode: 'remote', remote: { url: 'https://lab.example', authMode: 'token' } }
  app.add()
  await app.open()

  expect(app.boots()).toBe('local')
  expect(app.io.teardownPrimary).toHaveBeenCalledWith({ soft: true })
  expect(app.io.applyPrimary).toHaveBeenCalledOnce()

  await app.remove('')
  expect(app.boots()).toBe('lab')
  expect(app.io.resetPrimary).toHaveBeenCalledOnce()
  expect([...app.io.pool.keys()]).toEqual(['conn:lab::work'])
  expect(app.io.announce).toHaveBeenLastCalledWith({ connectionId: 'local', reason: 'removed' })
})

test('removing an agent that was never primary leaves the live remote alone', async () => {
  const app = await light('local')
  await app.remove(app.add())

  expect(app.io.resetPrimary).not.toHaveBeenCalled()
  expect(app.boots(app.routes.availableConnections(app.disk.registry))).toBe('lab')
})

test('removing an agent Light never made primary leaves full Desktop’s choice alone', async () => {
  const app = await light('local')
  const before = app.disk.registry
  app.disk.config = { mode: 'remote', remote: { url: 'https://home.example', authMode: 'token' } }
  await app.remove(app.add())
  await app.remove('')
  expect(app.disk.registry).toBe(before)
  expect(app.io.route(before)).toMatchObject({ url: 'https://home.example' })

  app.disk.config = { mode: 'local' }
  app.add()
  await app.remove('home')
  expect(app.disk.registry).toBe(before)
  expect(app.boots(app.routes.availableConnections(before))).toBe('home')
})

test('windows leave a removed agent even when its replacement cannot be saved', async () => {
  const app = await light('local')
  app.io.writeRegistry = () => {
    throw new Error('disk full')
  }

  await expect(app.remove('')).rejects.toThrow('disk full')
  expect([...app.io.pool.keys()]).toEqual(['conn:lab::work'])
  expect(app.io.resetPrimary).toHaveBeenCalledOnce()
  expect(app.io.announce).toHaveBeenLastCalledWith({ connectionId: 'local', reason: 'removed' })
})

test('setup starts the agent that replaced a lost install while it waited', async () => {
  const app = await light('local', [])
  app.add()
  let kind = 'bootstrap-needed'
  const boot = app.start(() => ({ kind }))
  await vi.waitFor(() => expect(app.gate.hasWaiter()).toBe(true))
  kind = 'python'
  await app.open()

  await expect(boot).resolves.toEqual({ kind: 'local', backend: 'runtime' })
})

test('local preferences made after adding count, inherited ones do not', async () => {
  const app = await light('local')
  const { createDesktopProfilePreferences } = await import('../desktop-profile')
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'local-agent-prefs-'))
  const file = path.join(dir, 'prefs.json')
  const local = { connectionId: 'local', profile: 'work' }
  fs.writeFileSync(file, JSON.stringify({ defaultRoute: local }))
  const fallback = app.add()
  const prefs = createDesktopProfilePreferences(file, {
    onLocalDefaultChosen: () => app.stamp.setAddedLocalAgent({ fallback, chosen: ['default'] })
  })

  try {
    expect(prefs.getDefault()).toBeNull()
    expect(app.routes.availableConnections(app.disk.registry).lastUsed).toBe('lab')

    prefs.setDefault(local)
    expect(prefs.getDefault()).toEqual(local)
    expect(app.routes.availableConnections(app.disk.registry).lastUsed).toBe('lab')

    app.stamp.setAddedLocalAgent({ fallback, chosen: ['lastUsed'] })
    expect(app.routes.availableConnections(app.disk.registry)).toMatchObject({ primary: 'lab', lastUsed: 'local' })
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test('an inherited local last use does not outrank a remote primary', async () => {
  const app = await light('lab')
  app.disk.registry = { ...app.disk.registry, launchMode: 'last-used', lastUsed: 'local' }
  const fallback = app.add()
  const view = () => app.routes.availableConnections(app.disk.registry)

  expect(view()).toMatchObject({ primary: 'lab', lastUsed: 'lab' })
  app.stamp.setAddedLocalAgent({ fallback, chosen: ['lastUsed'] })
  expect(view()).toMatchObject({ primary: 'lab', lastUsed: 'local' })
})

test('removing the primary remote keeps a local last use that Light recognised', async () => {
  const app = await light('lab')
  const { removeSavedConnection } = await import('../connection-registry-remove')
  const registry = { ...app.disk.registry, launchMode: 'last-used' as const, lastUsed: 'local' }
  const remove = () => removeSavedConnection('lab', registry, {}, { writeConfig: vi.fn(), writeRegistry: vi.fn() })
  const fallback = app.add()

  expect(await remove()).toMatchObject({ primary: 'home', lastUsed: 'home' })
  app.stamp.setAddedLocalAgent({ fallback, chosen: ['lastUsed'] })
  expect(await remove()).toMatchObject({ primary: 'home', lastUsed: 'local' })
  app.stamp.setAddedLocalAgent({ fallback: '' })
  expect(await remove()).toMatchObject({ primary: 'home', lastUsed: 'local' })
})
