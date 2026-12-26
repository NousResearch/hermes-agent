import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, expect, test, vi } from 'vitest'

import type { InstallStamp } from './install-stamp'

// Load the same baked artifact policy in the primary, gate and profile pool.
async function artifact(payload: InstallStamp['payload'], updateMechanism: InstallStamp['updateMechanism']) {
  vi.stubGlobal('__HERMES_INSTALL_STAMP__', { payload, updateMechanism })
  const { createFirstRunSetupGate } = await import('./first-run-setup-gate')
  const { runPrimaryBackendStartup } = await import('./primary-backend-startup')
  const { createLaunchedProfileHost } = await import('./launched-profile-host')
  const host = createLaunchedProfileHost({
    ensureProfileBackend: vi.fn(),
    fetchJson: vi.fn(),
    hermesHome: os.tmpdir(),
    isProfileName: () => true,
    primaryProfile: () => 'default',
    readConfig: () => ({}),
    startPrimary: vi.fn()
  })
  const gate = createFirstRunSetupGate({ stuckAfterMs: 0 })
  const options = {
    assertCurrentAttempt: () => {},
    attachHostBackend: vi.fn(async () => null),
    connectRemote: vi.fn(async (url: string) => url),
    ensureLocalRuntime: vi.fn(async () => 'runtime'),
    prepareLocalBackend: vi.fn(() => ({ kind: 'python' })),
    resolveRemote: vi.fn(async (): Promise<string | null> => null),
    waitForDecision: gate.wait,
    waitForLocalStart: vi.fn(async () => {})
  }

  return { gate, host, options, start: () => runPrimaryBackendStartup(options) }
}

afterEach(() => {
  vi.unstubAllGlobals()
  vi.resetModules()
})

test('Light waits for remote Apply without probing an installed agent or accepting local consent', async () => {
  const { gate, options, start } = await artifact('light', 'electron-updater')
  const pending = start()

  await vi.waitFor(() => expect(gate.hasWaiter()).toBe(true))
  expect(() => gate.continueLocal()).toThrow(/remote-only/)
  expect(gate.isLocalBootstrapConfirmed()).toBe(false)
  options.resolveRemote.mockResolvedValue('https://gateway.example')
  expect(gate.abandonForRemoteApply()).toBe(true)
  await expect(pending).resolves.toEqual({ connection: 'https://gateway.example', kind: 'remote' })
  expect(options.waitForLocalStart).not.toHaveBeenCalled()
  expect(options.attachHostBackend).not.toHaveBeenCalled()
  expect(options.prepareLocalBackend).not.toHaveBeenCalled()
  expect(options.ensureLocalRuntime).not.toHaveBeenCalled()
})

test.each([
  ['light', { dismissed: true, log: false, 'setup-choice': true }],
  ['bundled', { dismissed: true, log: false, 'setup-choice': false }]
] as const)('setup shown in a second %s window follows the first one', async (payload, reaches) => {
  await artifact(payload, 'electron-updater')
  const { reachesEveryWindow } = await import('./first-run-setup-gate')
  expect(Object.fromEntries(Object.keys(reaches).map(type => [type, reachesEveryWindow(type)]))).toEqual(reaches)
})

test('Light refuses secondary gateway ensure even after a failed primary dial', async () => {
  const { host, options, start } = await artifact('light', 'electron-updater')
  options.resolveRemote.mockResolvedValue('https://gateway.example')
  options.connectRemote.mockRejectedValue(new Error('offline'))
  await expect(start()).rejects.toThrow('offline')
  const ensureGateway = vi.fn()
  await expect(host.startLocally('work', ensureGateway)).rejects.toThrow(/remote-only/)
  expect(ensureGateway).not.toHaveBeenCalled()
  expect(options.prepareLocalBackend).not.toHaveBeenCalled()
})

test('Light leaves an env route unqualified and restores a saved last-used remote without editing the store', async () => {
  await artifact('light', 'electron-updater')
  const { normalizeRegistry } = await import('./connection-registry')
  const { availableConnections, requestedConnectionMode, resolveDesktopRemoteRoute } =
    await import('./desktop-remote-route')
  expect(() => requestedConnectionMode('local')).toThrow(/remote-only/)
  expect(() => requestedConnectionMode(undefined)).toThrow(/remote-only/)
  expect(['remote', 'cloud', 'ssh'].map(requestedConnectionMode)).toEqual(['remote', 'cloud', 'ssh'])
  const fresh = availableConnections(normalizeRegistry(null))
  const env = { url: 'https://gateway.example', token: 'test' }
  expect(fresh.connections).toEqual([])
  expect(fresh.primary).toBe('')
  expect(resolveDesktopRemoteRoute({ config: {}, env, registry: fresh })).not.toHaveProperty('connectionId')

  const registry = normalizeRegistry({
    version: 2,
    primary: 'local',
    launchMode: 'last-used',
    lastUsed: 'lab',
    connections: [
      { id: 'local', kind: 'local', label: 'This device' },
      { id: 'lab', kind: 'remote', label: 'Lab', url: 'https://gateway.example' }
    ]
  })
  const view = availableConnections(registry)
  expect(view.connections.map(row => row.id)).toEqual(['lab'])
  expect(resolveDesktopRemoteRoute({ config: {}, registry: view })?.connectionId).toBe('lab')
  expect(registry.primary).toBe('local')
  expect(registry.connections).toHaveLength(2)
})

test('Light keeps the second Cloud pick on disconnect and cold launch', async ({ onTestFinished }) => {
  await artifact('light', 'external')
  const { removeSavedConnection } = await import('./connection-registry-remove')
  const { availableConnections, resolveDesktopRemoteRoute } = await import('./desktop-remote-route')
  const { createDesktopGatewayConnectionsStore } = await import('./gateway-connections-store')
  const { prepareCloudSelection } = await import('./light-cloud-selection')
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'light-disconnect-'))
  onTestFinished(() => fs.rmSync(root, { recursive: true, force: true }))
  const userData = path.join(root, 'desktop')
  fs.mkdirSync(userData)
  const file = path.join(userData, 'connection.json')
  const readV1Config = () => JSON.parse(fs.readFileSync(file, 'utf8'))
  const writeConfig = (value: unknown) => fs.writeFileSync(file, JSON.stringify(value))
  const launch = () => createDesktopGatewayConnectionsStore({ root, userData, readV1Config, decrypt: () => '' })
  writeConfig({ mode: 'local' })
  const store = launch()
  const cloudSelection = ['east', 'west', 'north'].map(id => ({ id, name: id, dashboardUrl: `https://${id}.example` }))
  const remoteUrl = cloudSelection[0].dashboardUrl
  const apply = await prepareCloudSelection(
    { mode: 'cloud', remoteAuthMode: 'oauth', cloudName: 'east', remoteUrl, cloudSelection },
    (url, id) => url === `https://${id}.example`,
    async () => ({ ok: true })
  )
  store.write(apply(store.read()))
  writeConfig({ mode: 'cloud', remote: { url: remoteUrl, authMode: 'oauth' } })
  expect
    .soft(availableConnections(launch().read()).connections.map(row => row.url))
    .toEqual(cloudSelection.map(agent => agent.dashboardUrl))

  const disconnect = async () => {
    const current = launch()
    const registry = current.read()
    const next = await removeSavedConnection(availableConnections(registry).primary, registry, readV1Config(), {
      writeConfig,
      writeRegistry: current.write
    })

    return availableConnections(next)
  }

  const remaining = await disconnect()
  const west = remaining.connections.find(row => row.url === 'https://west.example')!
  expect(remaining.primary).toBe(west.id)
  const registry = availableConnections(launch().read())
  expect(registry.lastUsed).toBe(west.id)
  expect(resolveDesktopRemoteRoute({ config: readV1Config(), registry })).toMatchObject({
    connectionId: west.id,
    kind: 'cloud',
    url: west.url
  })
  expect((await disconnect()).connections.map(row => row.url)).toEqual(['https://north.example'])
  expect(await disconnect()).toMatchObject({ primary: '', connections: [] })
  expect(
    resolveDesktopRemoteRoute({ config: readV1Config(), registry: availableConnections(launch().read()) })
  ).toBeNull()
})

test('Light prefers a surviving last-used agent without changing a shared local primary', async () => {
  await artifact('light', 'external')
  const { normalizeRegistry } = await import('./connection-registry')
  const { removeSavedConnection } = await import('./connection-registry-remove')
  const { availableConnections } = await import('./desktop-remote-route')
  const registry = normalizeRegistry({
    primary: 'east',
    launchMode: 'last-used',
    lastUsed: 'west',
    connections: ['east', 'north', 'west'].map(id => ({ id, kind: 'cloud', label: id, url: `https://${id}.example` }))
  })
  const writers = { writeConfig: vi.fn(), writeRegistry: vi.fn() }
  const after = await removeSavedConnection('east', registry, {}, writers)
  expect(after).toMatchObject({ primary: 'west', lastUsed: 'west' })
  const shared = { ...after, primary: 'local' }
  const next = await removeSavedConnection('west', shared, {}, writers)
  expect(writers.writeRegistry).toHaveBeenLastCalledWith(next)
  expect(next).toMatchObject({ primary: 'local', lastUsed: 'north' })
  expect(availableConnections(next).primary).toBe('north')
  expect(writers.writeConfig).not.toHaveBeenCalled()
})

test('Light stays with a saved gateway when full Desktop makes its own agent primary', async () => {
  await artifact('light', 'external')
  const { normalizeRegistry } = await import('./connection-registry')
  const { availableConnections, keepLightPrimary } = await import('./desktop-remote-route')
  const list = (primary: string, ids: string[]) =>
    normalizeRegistry({
      primary,
      connections: ids.map(id => ({ id, kind: 'remote', label: id, url: `https://${id}.example` }))
    })
  const gone: boolean[] = []
  // One list after another, as full Desktop saves them while Light runs.
  const primaries = (...lists: ReturnType<typeof list>[]) =>
    lists.map((next, i) => {
      if (i) {
        gone.push(keepLightPrimary(lists[i - 1], next))
      }
      return availableConnections(next).primary
    })

  // Saved gateways alone connect nothing: the user has not picked one here yet.
  expect(primaries(list('local', ['east', 'west']), list('local', ['west']))).toEqual(['', ''])
  expect(
    primaries(
      list('east', ['north', 'east', 'west']),
      list('local', ['north', 'east', 'west']),
      list('local', ['north', 'west']),
      list('west', ['north', 'west']),
      list('local', ['north', 'west']),
      list('local', ['north']),
      list('local', []),
      // The same id again is a new gateway, not the one that was removed.
      list('local', ['north'])
    )
  ).toEqual(['east', 'east', 'north', 'west', 'west', 'north', '', ''])
  // Only where Light's own primary went is there a dialed gateway to forget.
  expect(gone).toEqual([false, false, true, false, false, true, true, false])
})

test('Light never falls back to a tool-only machine', async () => {
  await artifact('light', 'external')
  const { normalizeRegistry } = await import('./connection-registry')
  const { availableConnections, keepLightPrimary } = await import('./desktop-remote-route')
  const tool = { id: 'tool', kind: 'ssh', label: 'Tool', host: 'tool.example', agentToolsOnly: true }
  const remote = { id: 'east', kind: 'remote', label: 'East', url: 'https://east.example' }
  const before = normalizeRegistry({ primary: 'east', connections: [tool, remote] })
  const after = normalizeRegistry({ primary: 'local', connections: [tool] })

  expect(keepLightPrimary(before, after)).toBe(true)
  const view = availableConnections(after)
  expect(view.primary).toBe('')
  expect(view.connections.map(connection => connection.id)).toContain('tool')
})

test('only Light clears a saved default gateway that left the list while closed', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'light-default-'))
  const file = path.join(dir, 'active-profile.json')
  const writeConfig = vi.fn()
  const logs: string[] = []
  const ioBase = {
    readConfig: () => ({ mode: 'local', remote: {} }),
    writeConfig,
    log: (line: string) => logs.push(line)
  }

  try {
    await artifact('light', 'external')
    const { normalizeRegistry } = await import('./connection-registry')
    const { forgetRemovedGlobalRoute } = await import('./connection-registry-remove')
    const { createDesktopProfilePreferences } = await import('./desktop-profile')
    const registry = normalizeRegistry({
      connections: [
        { id: 'local', kind: 'local', label: 'This device' },
        { id: 'kept', kind: 'remote', label: 'Kept', url: 'https://kept.example' }
      ]
    })

    const lightPrefs = createDesktopProfilePreferences(file)
    lightPrefs.setDefault({ connectionId: 'gone', profile: 'work' })
    lightPrefs.rememberConnectionProfile('gone', 'work')
    lightPrefs.rememberConnectionProfile('kept', 'work')
    expect(forgetRemovedGlobalRoute(registry, { ...ioBase, profiles: lightPrefs })).toBe(true)
    expect(writeConfig).not.toHaveBeenCalled()
    expect(createDesktopProfilePreferences(file).getDefault()).toBeNull()
    expect(createDesktopProfilePreferences(file).connectionProfile('gone')).toBeNull()
    expect(createDesktopProfilePreferences(file).connectionProfile('kept')).toBe('work')
    expect(logs.join('\n')).toContain('gone')
    expect(forgetRemovedGlobalRoute(registry, { ...ioBase, profiles: lightPrefs })).toBe(false)

    for (const route of [
      { connectionId: 'kept', profile: 'work' },
      { connectionId: null, profile: 'work' }
    ]) {
      lightPrefs.setDefault(route)
      expect(forgetRemovedGlobalRoute(registry, { ...ioBase, profiles: lightPrefs })).toBe(false)
      expect(lightPrefs.getDefault()).toEqual(route)
    }

    vi.resetModules()
    await artifact('bundled', 'electron-updater')
    const bundled = await import('./connection-registry-remove')
    const bundledPrefs = (await import('./desktop-profile')).createDesktopProfilePreferences(file)
    bundledPrefs.setDefault({ connectionId: 'gone', profile: 'work' })
    expect(bundled.forgetRemovedGlobalRoute(registry, { ...ioBase, profiles: bundledPrefs })).toBe(false)
    expect(bundledPrefs.getDefault()).toEqual({ connectionId: 'gone', profile: 'work' })

    bundledPrefs.setDefault({ connectionId: 'local', profile: 'work' })
    vi.resetModules()
    await artifact('light', 'external')
    const lightAgain = await import('./connection-registry-remove')
    const lightPrefsAgain = (await import('./desktop-profile')).createDesktopProfilePreferences(file)
    expect(lightAgain.forgetRemovedGlobalRoute(registry, { ...ioBase, profiles: lightPrefsAgain })).toBe(false)
    vi.resetModules()
    await artifact('bundled', 'electron-updater')
    expect((await import('./desktop-profile')).createDesktopProfilePreferences(file).getDefault()).toEqual({
      connectionId: 'local',
      profile: 'work'
    })
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test('Light rejects This device before it can join an in-flight remote dial for the same profile', async () => {
  await artifact('light', 'electron-updater')
  const { BackendDialClaims } = await import('./backend-dial-claim')
  const { backendDialKey } = await import('./desktop-remote-route')
  const claims = new BackendDialClaims()
  const dial = async (id: string | null) => claims.run(backendDialKey(id, 'work'), () => 'remote')
  const pending = dial(null)
  await expect(dial('local')).rejects.toThrow(/remote-only/)
  await expect(pending).resolves.toBe('remote')
})

test.each(['electron-updater', 'microsoft-store'] as const)(
  'bundled %s still starts local profiles',
  async mechanism => {
    const { host, options, start } = await artifact('bundled', mechanism)
    const { availableConnections, backendDialKey, requestedConnectionMode } = await import('./desktop-remote-route')
    const { normalizeRegistry } = await import('./connection-registry')
    expect(requestedConnectionMode(undefined)).toBe('local')
    expect(availableConnections(normalizeRegistry(null)).primary).toBe('local')
    expect(backendDialKey('local', 'work')).toBe('work')
    await expect(start()).resolves.toEqual({ backend: 'runtime', kind: 'local' })
    expect(options.ensureLocalRuntime).toHaveBeenCalledWith({ kind: 'python' })
    await expect(host.startLocally('work', () => 'gateway')).resolves.toBe('gateway')
  }
)

test('only Light treats a rejected token on a protected route as a failed boot after public health passed', async () => {
  const remote = { baseUrl: 'https://gateway.example', token: 'fixture', wsUrl: 'wss://gateway.example/api/ws' }
  const options = {
    profile: 'default',
    restoreRememberedProfile: () => false,
    assertCurrentAttempt: vi.fn(),
    advanceBootProgress: vi.fn(async () => {}),
    waitForRemote: vi.fn(async () => {}),
    readProfiles: vi.fn().mockRejectedValue(new Error('401: rejected')),
    onProfileRestored: vi.fn(),
    updateBootProgress: vi.fn(),
    logs: () => [],
    windowState: () => ({})
  }

  await artifact('light', 'electron-updater')
  const light = await import('./primary-remote-startup')
  await expect(light.connectPrimaryRemote(remote, options)).rejects.toMatchObject({ isReauthRequired: true })
  expect(options.updateBootProgress).not.toHaveBeenCalled()
  options.readProfiles.mockRejectedValueOnce(new Error('404: unsupported'))
  await expect(light.connectPrimaryRemote(remote, options)).resolves.toMatchObject({ mode: 'remote' })

  vi.resetModules()
  await artifact('bundled', 'electron-updater')
  const full = await import('./primary-remote-startup')
  await expect(full.connectPrimaryRemote(remote, options)).resolves.toMatchObject({ mode: 'remote' })
  expect(options.readProfiles).toHaveBeenCalledTimes(2)
})
