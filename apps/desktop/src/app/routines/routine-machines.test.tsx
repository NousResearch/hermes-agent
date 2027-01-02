// @vitest-environment jsdom
import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import type { DesktopAgentRoster, DesktopConnectionsRegistry, HermesApiRequest } from '@/global'
import type { CronJob, ProfileInfo } from '@/hermes'
import { en } from '@/i18n/en'
import { queryClient } from '@/lib/query-client'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { setCronJobs } from '@/store/cron'
import { _resetFleetRosterForTests } from '@/store/fleet-roster'
import { $profiles } from '@/store/profile'
import { $shellChoice } from '@/store/shell-variant'

import { $heldRoutine } from './routine-held-delete'
import { _resetMachineRoutinesForTests } from './routine-machines'
import { routinesCopy } from './routines-copy'
import { RoutinesPage } from './routines-page'
import { selectRoutine } from './routines-store'

const copy = routinesCopy('en')

const job = (id: string, name: string, profile: string) =>
  ({
    deliver: 'local',
    enabled: true,
    id,
    name,
    next_run_at: '2099-01-01T07:00:00Z',
    profile,
    prompt: 'Go',
    schedule: { expr: '0 7 * * *', kind: 'cron' },
    state: 'scheduled'
  }) as CronJob

/** Two agents on each of two machines; `brief` of the default agent exists on both. */
let stores: Record<string, CronJob[]>
/** How a machine that does not answer fails. */
let down: Record<string, string>
let requests: HermesApiRequest[]

async function api(request: HermesApiRequest): Promise<unknown> {
  requests.push(request)
  const machine = request.connectionId ?? 'local'
  const url = new URL(request.path, 'http://hermes.local')
  const profile = url.searchParams.get('profile')

  if (down[machine] && !(machine === 'studio' && down.studio === 'asleep' && !request.passive)) {
    throw new Error(down[machine])
  }

  if (url.pathname === '/api/cron/jobs') {
    return { errors: [], jobs: stores[machine] }
  }

  if (url.pathname.endsWith('/runs')) {
    return { runs: [] }
  }

  const [, id] = /jobs\/([^/]+)/.exec(url.pathname) ?? []
  const target = stores[machine].find(row => row.id === id && row.profile === profile)

  if (!target) {
    throw new Error('404: Job not found')
  }

  return url.pathname.endsWith('/cancel') ? { cancelled: true, job_id: id } : target
}

const writes = () =>
  requests
    .filter(request => (request.method ?? 'GET') !== 'GET')
    .map(request => `${request.connectionId} ${request.method} ${request.path}`)

const roster = (studio: Partial<DesktopAgentRoster['sources'][number]> = {}): DesktopAgentRoster => ({
  agents: [],
  sources: [
    { connectionId: 'local', kind: 'local', label: 'This device', reachable: true },
    { connectionId: 'studio', kind: 'remote', label: 'Studio', reachable: true, ...studio }
  ]
})

let answer: DesktopAgentRoster

beforeEach(() => {
  requests = []
  down = {}
  answer = roster()
  stores = {
    local: [job('brief', 'Morning brief', 'default'), job('papers', 'Paper roundup', 'research')],
    studio: [job('brief', 'Backup check', 'default'), job('market', 'Market report', 'research')]
  }
  vi.stubGlobal('hermesDesktop', { api, getAgentRoster: async () => answer })
  $connectionsRegistry.set({
    connections: [
      { id: 'local', kind: 'local', label: 'This device', tokenPreview: null, tokenSet: false },
      { id: 'studio', kind: 'remote', label: 'Studio', tokenPreview: null, tokenSet: true, url: 'http://studio' }
    ],
    primary: 'local',
    secureTokenStorage: true,
    version: 2
  } as DesktopConnectionsRegistry)
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $profiles.set([{ name: 'default' }, { name: 'research' }] as ProfileInfo[])
  $shellChoice.set(true)
  setCronJobs([])
})

afterEach(() => {
  cleanup()
  queryClient.clear()
  selectRoutine(null)
  $heldRoutine.set(null)
  $connectionsRegistry.set(null)
  $apiRequestScope.set({ connectionId: null, profile: null })
  $shellChoice.set(null)
  _resetFleetRosterForTests()
  _resetMachineRoutinesForTests()
  localStorage.clear()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

const renderPage = () =>
  render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>
        <RoutinesPage onClose={vi.fn()} />
      </MemoryRouter>
    </QueryClientProvider>
  )

it('lists every machine’s routines and sends each action to the routine’s own machine and agent', async () => {
  renderPage()

  expect(await screen.findByRole('button', { name: /Backup check.*Hermes · Studio/ })).toBeTruthy()
  expect(screen.getByRole('button', { name: /Morning brief.*Hermes · This device/ })).toBeTruthy()
  expect(screen.getByRole('button', { name: /Paper roundup.*This device/ })).toBeTruthy()

  // Studio's default agent has the same name and the same job id as this device's.
  fireEvent.click(screen.getByRole('button', { name: /Backup check/ }))
  await waitFor(() => expect(requests.at(-1)).toMatchObject({ connectionId: 'studio' }))
  expect(requests.at(-1)?.path).toBe('/api/cron/jobs/brief/runs?limit=20&profile=default&exact_profile=true')

  await act(async () => fireEvent.click(screen.getByRole('button', { name: copy.actions.runNow })))
  await act(async () => fireEvent.click(screen.getByRole('button', { name: en.cron.pause })))
  fireEvent.click(screen.getByRole('button', { name: en.cron.edit }))
  fireEvent.click(await screen.findByRole('button', { name: copy.deleteRoutine }))
  await act(async () => fireEvent.click(screen.getByRole('button', { name: en.common.delete })))
  expect(screen.queryByRole('button', { name: /Backup check/ })).toBeNull()
  await act(async () => fireEvent.click(screen.getByRole('button', { name: copy.actions.undo })))

  expect(writes()).toEqual([
    'studio POST /api/cron/jobs/brief/trigger?profile=default&exact_profile=true',
    'studio POST /api/cron/jobs/brief/pause?profile=default&exact_profile=true',
    'studio POST /api/cron/jobs/brief/pause?profile=default&exact_profile=true',
    'studio POST /api/cron/jobs/brief/resume?profile=default&exact_profile=true'
  ])
  expect(screen.getByRole('heading', { level: 1 }).textContent).toBe('Backup check')
})

it('names a machine that does not answer, keeps the others’ routines, and connects it only when asked', async () => {
  $connectionsRegistry.set({
    ...$connectionsRegistry.get()!,
    connections: $connectionsRegistry
      .get()!
      .connections.map(row => (row.id === 'studio' ? { ...row, kind: 'ssh' } : row))
  })
  down.studio = 'asleep'
  answer = roster({ error: 'connect-on-demand', reachable: false })
  renderPage()

  expect(await screen.findByText(copy.missing.notConnected('Studio'))).toBeTruthy()
  expect(screen.getByRole('button', { name: /Morning brief/ })).toBeTruthy()
  expect(requests.filter(request => request.connectionId === 'studio').every(request => request.passive)).toBe(true)

  await act(async () => fireEvent.click(screen.getByRole('button', { name: en.common.connect })))

  expect(await screen.findByRole('button', { name: /Market report/ })).toBeTruthy()
  expect(screen.queryByText(copy.missing.notConnected('Studio'))).toBeNull()
})

const studioLists = () =>
  requests.filter(request => request.connectionId === 'studio' && request.path.startsWith('/api/cron/jobs?'))

const pass = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms))

it('settles a run on a machine slower than the poll, and leaves one that went off to the slow poll', async () => {
  vi.useFakeTimers()
  let hang = false

  const run = (status: string) => ({ latest_execution: { id: 'e1', status } }) as Partial<CronJob>
  stores.studio = [{ ...job('brief', 'Backup check', 'default'), ...run('running') }]
  vi.stubGlobal('hermesDesktop', {
    api: async (request: HermesApiRequest) => {
      const answered = api(request)
      answered.catch(() => undefined)

      if (hang && request.connectionId === 'studio') {
        return new Promise(() => undefined)
      }

      await new Promise(resolve => setTimeout(resolve, request.connectionId === 'studio' ? 3000 : 0))

      return answered
    },
    getAgentRoster: async () => answer
  })
  renderPage()
  await pass(3100)
  const row = () => screen.getByRole('button', { name: /Backup check/ }).textContent
  expect(row()).toContain(copy.status.running)

  stores.studio = [{ ...job('brief', 'Backup check', 'default'), ...run('completed') }]
  await pass(9000)
  expect(row()).not.toContain(copy.status.running)

  // Running again, and the machine goes off: one failed read, then only the 30 s ones.
  stores.studio = [{ ...job('brief', 'Backup check', 'default'), ...run('running') }]
  await pass(33_000)
  expect(row()).toContain(copy.status.running)
  down.studio = 'connect ECONNREFUSED'
  await pass(6000)
  const asked = studioLists().length
  await pass(90_000)
  expect(studioLists().length - asked).toBeLessThanOrEqual(3)
  expect(screen.getByText(copy.missing.outdated('Studio'))).toBeTruthy()

  // Back, then gone in a way that never answers: it says so instead of showing an old run as current.
  delete down.studio
  await pass(40_000)
  expect(screen.queryByText(copy.missing.outdated('Studio'))).toBeNull()
  hang = true
  const heldFrom = studioLists().length
  await pass(60_000)
  expect(screen.getByText(copy.missing.outdated('Studio'))).toBeTruthy()
  expect(studioLists().length - heldFrom).toBeLessThanOrEqual(1)
})

it('never dials a Cloud machine the roster still calls reachable, and still shows a connected one', async () => {
  $connectionsRegistry.set({
    ...$connectionsRegistry.get()!,
    connections: $connectionsRegistry
      .get()!
      .connections.map(row => (row.id === 'studio' ? { ...row, cloudAccountId: 'a', cloudMachineId: 'm' } : row))
  })
  renderPage()

  // Connected: the open connection answers the passive read, its run history too.
  fireEvent.click(await screen.findByRole('button', { name: /Backup check/ }))
  await waitFor(() => expect(requests.at(-1)?.path).toContain('/runs?'))
  expect(requests.filter(request => request.connectionId === 'studio' && !request.passive)).toEqual([])

  // Only the person's own Retry may dial it.
  cleanup()
  _resetMachineRoutinesForTests()
  selectRoutine(null)
  down.studio = 'asleep'
  renderPage()
  fireEvent.click(await screen.findByRole('button', { name: en.common.connect }))
  expect(await screen.findByRole('button', { name: /Market report/ })).toBeTruthy()
  expect(studioLists().filter(request => !request.passive)).toHaveLength(1)
})

it('names a machine the roster could not reach while its own read is still out', async () => {
  answer = roster({ error: 'roster enumeration timed out', reachable: false })
  vi.stubGlobal('hermesDesktop', {
    api: (request: HermesApiRequest) => (request.connectionId === 'studio' ? new Promise(() => {}) : api(request)),
    getAgentRoster: async () => answer
  })
  renderPage()

  expect(await screen.findByText(copy.missing.failed('Studio'))).toBeTruthy()
  expect(screen.getByRole('button', { name: /Morning brief/ })).toBeTruthy()
})
