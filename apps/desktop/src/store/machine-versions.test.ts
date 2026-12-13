import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopRegistryConnection } from '@/global'
import type { BackendUpdateCheckResponse } from '@/types/hermes'

const checkHermesUpdate = vi.fn<(force: boolean, owner?: { connectionId: null | string }) => Promise<unknown>>()

vi.mock('@/api/system', () => ({ checkHermesUpdate: (...args: [boolean, never]) => checkHermesUpdate(...args) }))

const { $connectionsRegistry } = await import('@/store/connection-registry-state')

const {
  $machinesBehind,
  $machineVersions,
  machineVersionFrom,
  PROBE_ATTEMPTS,
  probeMachineVersion,
  refreshMachineVersion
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
})

afterEach(() => vi.useRealTimers())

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
})
