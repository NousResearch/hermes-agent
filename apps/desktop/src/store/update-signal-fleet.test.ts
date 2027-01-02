// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { machineUpdatePlanLine } from '@/app/settings/machine-version'
import { machineVersionCopy } from '@/app/settings/machine-version-copy'
import type { DesktopRegistryConnection } from '@/global'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import {
  beginMachineUpdate,
  failMachineUpdate,
  stopMachineUpdateFollowing
} from '@/store/machine-update-progress'
import { $machineVersions, type MachineVersion, updateAllPlan } from '@/store/machine-versions'
import { $connection } from '@/store/session'
import { $updateSignal } from '@/store/update-signal'

const row = (id: string, over: Partial<DesktopRegistryConnection> = {}): DesktopRegistryConnection => ({
  id,
  kind: 'remote',
  label: id === 'cloudy' ? 'Cloud box' : id,
  tokenPreview: null,
  tokenSet: true,
  url: `http://127.0.0.1/${id}`,
  ...over
})

const behind: MachineVersion = {
  behind: true,
  checked: true,
  cloud: false,
  current: '1.0.2',
  state: 'known',
  target: '1.0.3',
  updatable: true
}
const current: MachineVersion = {
  behind: false,
  checked: true,
  cloud: false,
  current: '1.0.3',
  state: 'known',
  target: null,
  updatable: true
}

const fleet = [row('local', { kind: 'local', url: undefined }), row('cloudy'), row('studio')]

beforeEach(() => {
  localStorage.clear()
  $connectionsRegistry.set({ connections: fleet, launchMode: 'primary', primary: 'local', version: 2 } as never)
  $connection.set(null)
  $machineVersions.set({ cloudy: behind, local: current, studio: current })
})

afterEach(stopMachineUpdateFollowing)

describe('the update indicator speaks for the whole fleet', () => {
  it('names another machine an update waits on while the window is on This device', () => {
    expect($updateSignal.get()).toMatchObject({
      machines: [{ id: 'cloudy', label: 'Cloud box', target: '1.0.3' }],
      phase: 'available',
      target: 'machines'
    })
  })

  it('leaves the window’s own machine to its own update check', () => {
    $connection.set({ baseUrl: 'http://127.0.0.1/cloudy', connectionId: 'cloudy', mode: 'remote' } as never)

    expect($updateSignal.get()).toBeNull()
  })
})

describe('a machine already being updated', () => {
  it('is not offered again until it fails', () => {
    const runId = beginMachineUpdate(fleet[1]!)
    expect($updateSignal.get()).toBeNull()

    failMachineUpdate(runId, 'refused', 'busy')
    expect($updateSignal.get()).toMatchObject({ phase: 'available', target: 'machines' })
  })
})

describe('Update all updates only the machines that are behind', () => {
  it('lists every machine but runs only the behind, app-updatable ones', () => {
    const cloud = row('hosted', { kind: 'cloud' })
    const plan = updateAllPlan([...fleet, cloud, row('dark')], {
      ...$machineVersions.get(),
      dark: { state: 'unknown' },
      hosted: { ...behind, cloud: true, updatable: false }
    })

    expect(plan.rows.map(({ connection }) => connection.id)).toEqual(['local', 'cloudy', 'studio', 'hosted', 'dark'])
    expect(plan.run.map(connection => connection.id)).toEqual(['cloudy'])
  })
})

describe('a machine whose update check could not run', () => {
  it('is never called up to date', () => {
    const copy = machineVersionCopy('en')
    const line = machineUpdatePlanLine({ ...current, checked: false }, copy)

    expect(line).not.toContain(copy.upToDate)
    expect(line).toContain(copy.updateAllUnknown)
  })

  it.each(['en', 'de'] as const)('says how to update one that runs in a container (%s)', locale => {
    const copy = machineVersionCopy(locale)
    const container: MachineVersion = { ...current, checked: false, unchecked: 'container', updatable: false }

    expect(machineUpdatePlanLine(container, copy)).toBe(`v1.0.3 · ${copy.updateInContainer}`)
    expect(machineUpdatePlanLine({ ...container, current: null }, copy)).toBe(copy.updateInContainer)
    expect(machineUpdatePlanLine({ ...container, cloud: true }, copy)).toBe(copy.cloudManaged)
  })
})
