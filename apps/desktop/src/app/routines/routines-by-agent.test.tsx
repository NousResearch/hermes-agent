// @vitest-environment jsdom
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import type { DesktopConnectionsRegistry, HermesApiRequest } from '@/global'
import type { CronJob } from '@/hermes'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { _resetFleetRosterForTests } from '@/store/fleet-roster'
import { $shellChoice } from '@/store/shell-variant'

import { $machineRoutines, _resetMachineRoutinesForTests, readOtherMachines } from './routine-machines'
import { useAgentRoutinesState } from './routines-by-agent'

/** The list reads still out, answered by hand. */
let reads: ((jobs: Partial<CronJob>[]) => Promise<void>)[]

const saveStudioAt = (url: string) =>
  $connectionsRegistry.set({
    connections: [
      { id: 'local', kind: 'local', label: 'This device', tokenPreview: null, tokenSet: false },
      { id: 'studio', kind: 'remote', label: 'Studio', tokenPreview: null, tokenSet: true, url }
    ],
    primary: 'local',
    secureTokenStorage: true,
    version: 2
  } as DesktopConnectionsRegistry)

beforeEach(() => {
  reads = []
  vi.stubGlobal('hermesDesktop', {
    api: (request: HermesApiRequest) =>
      new Promise(resolve => {
        expect(request.connectionId).toBe('studio')
        reads.push(jobs => act(async () => resolve({ errors: [], jobs })))
      }),
    getAgentRoster: async () => ({ agents: [], sources: [] })
  })
  saveStudioAt('http://old')
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $shellChoice.set(true)
})

afterEach(() => {
  cleanup()
  $connectionsRegistry.set(null)
  $apiRequestScope.set({ connectionId: null, profile: null })
  $shellChoice.set(null)
  _resetFleetRosterForTests()
  _resetMachineRoutinesForTests()
  vi.unstubAllGlobals()
})

const studioAgent = () =>
  renderHook(() => useAgentRoutinesState({ connectionId: 'studio', profile: 'default' })).result

const names = (jobs: readonly CronJob[]) => jobs.map(job => job.name)

it('drops the old machine’s routines once its saved address changes, and reads the new one', async () => {
  const state = studioAgent()
  expect(state.current).toMatchObject({ jobs: [], loading: true })
  await reads[0]([{ id: 'brief', name: 'Old brief', profile: 'default' }])
  expect(names(state.current.jobs)).toEqual(['Old brief'])

  act(() => saveStudioAt('http://new'))
  // Its buttons would now address the new machine with the old machine's routine.
  expect(state.current).toMatchObject({ jobs: [], loading: true })
  await waitFor(() => expect(reads).toHaveLength(2))
  await reads[1]([{ id: 'brief', name: 'New brief', profile: 'default' }])
  expect(state.current).toMatchObject({ loading: false })
  expect(names(state.current.jobs)).toEqual(['New brief'])
})

it('shows the list asked for after a change, not one that was already out', async () => {
  void readOtherMachines()
  void readOtherMachines()
  expect(reads).toHaveLength(1)

  void readOtherMachines({ fresh: true })
  expect(reads).toHaveLength(2)
  await reads[1]([])
  await reads[0]([{ id: 'brief', name: 'Deleted meanwhile', profile: 'default' }])
  expect($machineRoutines.get().studio.jobs).toEqual([])
})
