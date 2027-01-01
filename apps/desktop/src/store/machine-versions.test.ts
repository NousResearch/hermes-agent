import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopRegistryConnection, DesktopUpdateStatus } from '@/global'
import type { BackendUpdateCheckResponse } from '@/types/hermes'

const checkHermesUpdate = vi.fn<(force: boolean, owner?: { connectionId: null | string }) => Promise<unknown>>()

vi.mock('@/api/system', () => ({ checkHermesUpdate: (...args: [boolean, never]) => checkHermesUpdate(...args) }))

const { $connectionsRegistry } = await import('@/store/connection-registry-state')
const { $connectionSockets } = await import('@/store/connection-sockets')

const {
  $machinesBehind,
  $machineVersions,
  machineVersionFrom,
  PROBE_ATTEMPTS,
  probeMachineVersion,
  refreshMachineVersion,
  startMachineVersionWatch,
  stopMachineVersionWatch,
  updateAllPlan
} = await import('./machine-versions')

const { mapBackendCheck } = await import('./updates-backend-check')

const check = (over: Partial<BackendUpdateCheckResponse> = {}): BackendUpdateCheckResponse => ({
  behind: 0,
  can_apply: true,
  current_version: '1.0.3',
  install_method: 'git',
  message: null,
  source_version: '1.0.3',
  update_available: false,
  update_command: 'hermes update',
  ...over
})

const BEHIND = check({ behind: -1, current_version: '1.0.2', update_available: true })

const row = (id: string, over: Partial<DesktopRegistryConnection> = {}): DesktopRegistryConnection => ({
  id,
  kind: 'remote',
  label: id,
  tokenPreview: null,
  tokenSet: true,
  url: `http://127.0.0.1/${id}`,
  ...over
})

const noSleep = () => Promise.resolve()

beforeEach(() => {
  checkHermesUpdate.mockReset()
  $machineVersions.set({})
  $connectionsRegistry.set(null)
  $connectionSockets.set({})
})

afterEach(() => {
  stopMachineVersionWatch()
  vi.useRealTimers()
})

describe('each machine reports its own version', () => {
  it('names both ends of a waiting update, and never calls a move back or a held release behind', () => {
    expect(machineVersionFrom(mapBackendCheck(BEHIND), false)).toMatchObject({
      behind: true,
      current: '1.0.2',
      target: '1.0.3',
      updatable: true
    })
    expect(
      machineVersionFrom(mapBackendCheck(check({ rollback_to: '1.0.1', update_available: true })), false).behind
    ).toBe(false)
    expect(
      machineVersionFrom(mapBackendCheck(check({ held: 'downgrade', update_available: true })), false).behind
    ).toBe(false)
    // A check that could not run is not "up to date" and not "behind": it names no target.
    expect(machineVersionFrom(mapBackendCheck(check({ behind: null })), false)).toMatchObject({
      behind: false,
      checked: false,
      target: null
    })
  })

  it('a Hermes Cloud machine shows its version but is never updatable from the app', () => {
    expect(machineVersionFrom(mapBackendCheck(BEHIND), true)).toMatchObject({
      cloud: true,
      current: '1.0.2',
      updatable: false
    })
  })

  it.each(['managed-runtime', 'docker'])('knows a container (%s) only while its own backend says so', async install_method => {
    checkHermesUpdate.mockResolvedValueOnce(check({ behind: null, can_apply: false, install_method }))
    await expect(refreshMachineVersion(row(install_method), { sleep: noSleep })).resolves.toMatchObject({
      behind: false,
      checked: false,
      unchecked: 'container',
      updatable: false
    })

    for (const other of [
      check({ behind: null }),
      check({ behind: null, can_apply: false, install_method: 'apt' }),
      check({ behind: null, can_apply: false, install_method: undefined }),
      check()
    ]) {
      checkHermesUpdate.mockResolvedValueOnce(other)
      await refreshMachineVersion(row(install_method), { sleep: noSleep })
      expect($machineVersions.get()[install_method]).not.toHaveProperty('unchecked')
    }
  })

  it('asks the machine itself, through its own connection, and degrades to unknown after bounded retries', async () => {
    checkHermesUpdate.mockRejectedValue(new Error('offline'))

    await expect(probeMachineVersion('studio', false, { sleep: noSleep })).resolves.toEqual({ state: 'unknown' })
    expect(checkHermesUpdate).toHaveBeenCalledTimes(PROBE_ATTEMPTS)
    expect(checkHermesUpdate.mock.calls.every(([, owner]) => owner?.connectionId === 'studio')).toBe(true)
  })

  it('a slower, older probe never overwrites a newer answer', async () => {
    let finishOld: (value: unknown) => void = () => undefined
    checkHermesUpdate
      .mockImplementationOnce(() => new Promise(resolve => (finishOld = resolve)))
      .mockResolvedValueOnce(check())

    const older = refreshMachineVersion(row('cloudy'), { sleep: noSleep })
    await refreshMachineVersion(row('cloudy'), { sleep: noSleep })
    finishOld(BEHIND)
    await older

    expect($machineVersions.get().cloudy).toMatchObject({ behind: false, current: '1.0.3' })
  })

  it('lists only machines the app can update as behind', () => {
    $connectionsRegistry.set({
      connections: [row('cloudy'), row('cloud-hosted', { kind: 'cloud' }), row('studio')],
      launchMode: 'primary',
      primary: 'local',
      version: 2
    } as never)
    $machineVersions.set({
      cloudy: machineVersionFrom(mapBackendCheck(BEHIND), false),
      'cloud-hosted': machineVersionFrom(mapBackendCheck(BEHIND), true),
      studio: machineVersionFrom(mapBackendCheck(check()), false)
    })

    expect($machinesBehind.get()).toEqual([{ current: '1.0.2', id: 'cloudy', label: 'cloudy', target: '1.0.3' }])
  })

  it('keeps the installed version when a check the user asked for times out', async () => {
    const local = row('local', { kind: 'local', url: undefined })
    const clientStatus = atom<DesktopUpdateStatus | null>({ behind: 0, supported: true, updateAvailable: false })
    checkHermesUpdate.mockResolvedValue(check({ current_version: '1.0.5' }))
    startMachineVersionWatch({ backendStatus: atom<DesktopUpdateStatus | null>(null), clientStatus })
    $connectionsRegistry.set({ connections: [local], launchMode: 'primary', primary: 'local', version: 2 } as never)
    await vi.waitFor(() => expect($machineVersions.get().local).toMatchObject({ current: '1.0.5' }))

    checkHermesUpdate.mockRejectedValue(new Error('Timed out connecting to Hermes backend after 8000ms'))
    const answer = await refreshMachineVersion(local, { force: true, interactive: true })

    expect(answer).toMatchObject({ state: 'known', current: '1.0.5' })
    expect($machineVersions.get().local).toMatchObject({ state: 'known', current: '1.0.5', viaApp: true })
  })

  it('names this device once its slow first start is over, with no socket opening', async () => {
    vi.useFakeTimers()
    const local = row('local', { kind: 'local', url: undefined })
    const clientStatus = atom<DesktopUpdateStatus | null>({ behind: 0, supported: true, updateAvailable: false })
    let ready = false
    checkHermesUpdate.mockImplementation(async () => {
      if (!ready) {
        throw new Error('Timed out connecting to Hermes backend after 8000ms')
      }

      return check({ current_version: '1.0.5' })
    })
    startMachineVersionWatch({ backendStatus: atom<DesktopUpdateStatus | null>(null), clientStatus })
    $connectionsRegistry.set({ connections: [local], launchMode: 'primary', primary: 'studio', version: 2 } as never)
    await vi.runAllTimersAsync()

    await refreshMachineVersion(local, { force: true, interactive: true })
    expect($machineVersions.get().local).toMatchObject({ current: null })

    // Still starting at the first recheck, answering by a later one.
    await vi.advanceTimersByTimeAsync(10_000)
    ready = true
    await vi.runAllTimersAsync()
    expect($machineVersions.get().local).toMatchObject({ state: 'known', current: '1.0.5', viaApp: true })

    // A backend that never answers is not asked forever.
    ready = false
    $machineVersions.set({})
    checkHermesUpdate.mockClear()
    await refreshMachineVersion(local, { interactive: true })
    await vi.runAllTimersAsync()
    expect(checkHermesUpdate).toHaveBeenCalledTimes(1 + 4 * PROBE_ATTEMPTS)
  })

  it('asks why an SSH machine is refused only once its own answer proves it is connected', async () => {
    const mini = row('mini', { kind: 'ssh' })
    const blocker = { message: 'Skipped', reason: 'remote-gateway-attached' }
    let connected = false
    vi.stubGlobal('window', {
      hermesDesktop: { connections: { updateBlockers: async () => (connected ? { mini: blocker } : {}) } }
    })
    checkHermesUpdate.mockImplementation(async () => {
      connected = true

      return BEHIND
    })
    $connectionsRegistry.set({ connections: [mini], launchMode: 'primary', primary: 'local', version: 2 } as never)

    try {
      const version = await refreshMachineVersion(mini, { interactive: true, sleep: noSleep })

      expect(version).toMatchObject({ behind: true, blocker })
      expect(updateAllPlan([mini], { mini: version }).run).toEqual([])
      // The update is still news: the sidebar leads to the row that says how to install it.
      expect($machinesBehind.get().map(machine => machine.id)).toEqual(['mini'])
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it('this device is behind when the app’s own updater says so, though its bundled backend cannot self-update', async () => {
    const local = row('local', { kind: 'local', url: undefined })
    const clientStatus = atom<DesktopUpdateStatus | null>({ behind: 2, supported: true, updateAvailable: true })

    $connectionsRegistry.set({ connections: [local], launchMode: 'primary', primary: 'local', version: 2 } as never)
    checkHermesUpdate.mockResolvedValue(check({ behind: null, can_apply: false, current_version: '1.0.2' }))
    startMachineVersionWatch({ backendStatus: atom<DesktopUpdateStatus | null>(null), clientStatus })
    await refreshMachineVersion(local, { sleep: noSleep })

    expect($machineVersions.get().local).toMatchObject({ behind: true, current: '1.0.2', updatable: true })
    expect(updateAllPlan([local], $machineVersions.get()).run).toEqual([local])

    // Still behind, for its own Update, but a version that did not start is in no bulk update and not news.
    clientStatus.set({ behind: 2, failedStart: true, supported: true, updateAvailable: true })
    expect($machineVersions.get().local).toMatchObject({ behind: true, updatable: true })
    expect(updateAllPlan([local], $machineVersions.get()).run).toEqual([])
    expect($machinesBehind.get()).toEqual([])
  })

  it('recovers the installed version when a socket opens after the app updater answered without one', async () => {
    vi.useFakeTimers()
    const local = row('local', { kind: 'local', url: undefined })
    const clientStatus = atom<DesktopUpdateStatus | null>({ behind: 0, supported: true, updateAvailable: false })
    $connectionsRegistry.set({ connections: [local], launchMode: 'primary', primary: 'local', version: 2 } as never)
    checkHermesUpdate.mockRejectedValue(new Error('offline'))

    startMachineVersionWatch({ backendStatus: atom<DesktopUpdateStatus | null>(null), clientStatus })
    await vi.runAllTimersAsync()
    expect($machineVersions.get().local).toMatchObject({ state: 'known', current: null, viaApp: true })
    expect(checkHermesUpdate).toHaveBeenCalledTimes(PROBE_ATTEMPTS)

    checkHermesUpdate.mockResolvedValue(check({ current_version: '1.0.5', source_version: '1.0.6' }))
    $connectionSockets.set({ local: 'open' })
    await vi.runAllTimersAsync()
    expect($machineVersions.get().local).toMatchObject({ state: 'known', current: '1.0.5', viaApp: true })
    expect(checkHermesUpdate).toHaveBeenCalledTimes(PROBE_ATTEMPTS + 1)

    $connectionSockets.set({ local: 'closed' })
    $connectionSockets.set({ local: 'open' })
    await vi.runAllTimersAsync()
    expect(checkHermesUpdate).toHaveBeenCalledTimes(PROBE_ATTEMPTS + 1)
  })

  it('an answer for where a row led before an edit is never that row’s, and a removed row’s answer goes', async () => {
    const before = row('studio', { url: 'http://old.lan:9119' })
    const after = row('studio', { url: 'http://new.lan:9119' })
    let finishOld: (value: unknown) => void = () => undefined
    const registry = (connections: DesktopRegistryConnection[]) =>
      ({ connections, launchMode: 'primary', primary: 'local', version: 2 }) as never

    checkHermesUpdate.mockImplementationOnce(() => new Promise(resolve => (finishOld = resolve)))
    checkHermesUpdate.mockResolvedValue(check())
    $connectionsRegistry.set(registry([before]))
    const old = refreshMachineVersion(before, { sleep: noSleep })

    // The row is edited to lead elsewhere while the old machine's answer is still on its way.
    $connectionsRegistry.set(registry([after]))
    finishOld(BEHIND)
    await old
    expect($machineVersions.get().studio).toEqual({ state: 'checking' })

    await refreshMachineVersion(after, { sleep: noSleep })
    expect($machineVersions.get().studio).toMatchObject({ behind: false, current: '1.0.3' })

    startMachineVersionWatch({
      backendStatus: atom<DesktopUpdateStatus | null>(null),
      clientStatus: atom<DesktopUpdateStatus | null>(null)
    })
    $connectionsRegistry.set(registry([row('cloudy')]))
    expect($machineVersions.get()).not.toHaveProperty('studio')
  })
})
