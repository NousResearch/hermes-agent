// @vitest-environment jsdom
import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/api/client'
import type { DesktopRegistryConnection, HermesApiRequest } from '@/global'
import {
  cancelCronJobRun,
  type CronJob,
  type CronOwnerScope,
  deleteCronJob,
  getCronJobRuns,
  getCronJobs,
  pauseCronJob,
  resumeCronJob,
  triggerCronJob,
  updateCronJob
} from '@/hermes'
import { en } from '@/i18n/en'
import { queryClient } from '@/lib/query-client'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { setCronFocusJobId, setCronJobs } from '@/store/cron'
import { $shellChoice } from '@/store/shell-variant'

import { SidebarCronJobsSection } from '../chat/sidebar/cron-jobs-section'
import { scopeFor } from '../routines/routine-source'

import { triggerAndRefreshCronJobs } from './cron-actions'

import { CronView } from './index'

vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

// Electron's own routing, loaded by name: the renderer's stricter type check does not cover its files.
interface ElectronRouting {
  apiRequestRegistryConnectionId: (request: HermesApiRequest) => null | string
  pathForRegistryBackendRequest: (path: string, profile: unknown, backend: unknown, method?: string) => string
  resolveProfileApiRequest: (profile: unknown, path: string, options: object) => { requestPath: string }
}

const { apiRequestRegistryConnectionId, pathForRegistryBackendRequest, resolveProfileApiRequest } =
  await vi.importActual<ElectronRouting>('../../../electron/connection-config')

/** One way a window reaches its machine, down to Electron's own routing functions. */
interface Route {
  /** The window's registry connection; null on the legacy route, which names none. */
  connectionId: null | string
  row?: Partial<DesktopRegistryConnection>
  /** The descriptor Electron holds for that connection. */
  backend?: object
  /** Electron's profile route options. */
  legacy?: object
  /** A gateway from before `exact_profile`: the name is a hint, any agent holding the id answers. */
  older?: true
}

const ROUTES: Record<string, Route> = {
  'pinned SSH connection': {
    backend: { mode: 'remote', remoteKind: 'ssh', remoteProfile: 'pin' },
    connectionId: 'box',
    row: { kind: 'ssh', remoteProfile: 'pin' }
  },
  'pinned SSH connection, saved connections not loaded': {
    backend: { mode: 'remote', remoteKind: 'ssh', remoteProfile: 'pin' },
    connectionId: 'box'
  },
  'legacy pinned SSH': {
    connectionId: null,
    legacy: { backendProfile: 'pin', primaryRemoteActive: true, profileRemoteOverride: true }
  },
  'legacy pinned SSH on an older gateway': {
    connectionId: null,
    legacy: { backendProfile: 'pin', primaryRemoteActive: true, profileRemoteOverride: true },
    older: true
  },
  'unpinned SSH connection': {
    backend: { mode: 'remote', remoteKind: 'ssh', remoteProfile: '' },
    connectionId: 'box',
    row: { kind: 'ssh' }
  },
  'remote URL': { backend: { mode: 'remote', sharedRemote: true }, connectionId: 'box', row: { kind: 'remote' } },
  'this device': { connectionId: null, legacy: { primaryProfile: 'other' } }
}

const brief = (profile: string) =>
  ({
    deliver: 'local',
    enabled: true,
    id: 'brief',
    name: `Brief of ${profile}`,
    profile,
    prompt: 'Go',
    schedule: { expr: '0 7 * * *', kind: 'cron' },
    schedule_display: '0 7 * * *',
    state: 'scheduled'
  }) as CronJob

let route: Route
/** Two agents of one machine, each with its own `brief`. */
let stores: Record<string, CronJob[]>
/** What Electron sent, as `METHOD path`, and the store that answered it. */
let sent: { connectionId?: null | string; profile?: null | string; store?: string; url: string }[]

/** The path `hermes:api` puts on the wire for a request (main.ts::forwardHermesApiRequest). */
function electronPath(request: HermesApiRequest): string {
  if (apiRequestRegistryConnectionId(request)) {
    return pathForRegistryBackendRequest(request.path, request.profile, route.backend, request.method)
  }

  return resolveProfileApiRequest(request.profile, request.path, { ...route.legacy, requestMethod: request.method })
    .requestPath
}

async function api(request: HermesApiRequest): Promise<unknown> {
  const method = request.method ?? 'GET'
  const path = electronPath(request)
  const url = new URL(path, 'http://hermes.local')
  const named = url.searchParams.get('profile') ?? ''
  const [, id, verb] = /^\/api\/cron\/jobs\/([^/]+)(?:\/(\w+))?$/.exec(url.pathname) ?? []

  if (!id) {
    // The classic list has one row per id; the page under test opened the other agent's.
    return url.pathname === '/api/cron/jobs' ? stores.other : {}
  }

  const holds = (profile: string) => stores[profile]?.some(job => job.id === id)
  const lenient = route.older || url.searchParams.get('exact_profile') !== 'true'
  const store = holds(named) ? named : lenient ? Object.keys(stores).find(holds) : undefined
  sent.push({ connectionId: request.connectionId, profile: request.profile, store, url: `${method} ${path}` })

  if (verb === 'runs') {
    return { runs: [] }
  }

  if (!store) {
    throw new Error('404: Job not found')
  }

  if (method === 'DELETE') {
    stores[store] = stores[store].filter(job => job.id !== id)

    return { ok: true }
  }

  const state = verb === 'pause' ? 'paused' : verb === 'cancel' ? 'cancelled' : 'touched'
  stores[store] = stores[store].map(job => (job.id === id ? { ...job, state } : job))

  return verb === 'cancel' ? { cancelled: true, job_id: id } : stores[store].find(job => job.id === id)
}

function use(name: string) {
  route = ROUTES[name]
  setApiRequestProfile('other')
  setApiRequestConnection(route.connectionId)
  $connectionsRegistry.set(
    route.row
      ? {
          connections: [
            { id: 'box', label: 'Box', tokenPreview: null, tokenSet: false, ...route.row } as DesktopRegistryConnection
          ],
          primary: 'box',
          secureTokenStorage: true,
          version: 2
        }
      : null
  )
}

beforeAll(() => {
  HTMLElement.prototype.scrollIntoView ??= () => undefined
  vi.stubGlobal('CSS', { escape: (value: string) => value })
})

beforeEach(() => {
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = { api }
  stores = { other: [brief('other')], pin: [brief('pin')] }
  sent = []
  $shellChoice.set(false)
  setCronJobs(stores.other)
  setCronFocusJobId(null)
})

afterEach(() => {
  cleanup()
  queryClient.clear()
  setCronJobs([])
  setApiRequestProfile(null)
  setApiRequestConnection(null)
  $connectionsRegistry.set(null)
  $shellChoice.set(null)
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

const sidebar = () =>
  render(
    <SidebarCronJobsSection
      jobs={stores.other}
      label="Cron jobs"
      onManageJob={vi.fn()}
      onOpenRun={vi.fn()}
      onToggle={vi.fn()}
      onTriggerJob={async (id, owner) => void (await triggerAndRefreshCronJobs(id, 'all', owner))}
      open
    />
  )

const page = () =>
  render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>
        <CronView onClose={vi.fn()} />
      </MemoryRouter>
    </QueryClientProvider>
  )

describe.each(Object.keys(ROUTES))('a classic row of the agent the window shows, on %s', name => {
  beforeEach(() => use(name))

  it('acts on that agent’s copy from the sidebar and the page, never on the pinned agent’s', async () => {
    sidebar()
    fireEvent.click(screen.getByRole('button', { name: en.cron.showRuns }))
    fireEvent.click(screen.getByRole('button', { name: en.cron.triggerNow }))
    await waitFor(() => expect(stores.other[0].state).toBe('touched'))
    cleanup()

    setCronJobs(stores.other)
    await act(async () => void page())
    fireEvent.click(await screen.findByRole('button', { name: en.cron.pauseTitle }))
    await waitFor(() => expect(stores.other[0].state).toBe('paused'))

    expect(sent.some(call => call.url.includes('/runs'))).toBe(true)
    expect(sent.map(call => call.store)).toEqual(sent.map(() => 'other'))
    expect(stores.pin).toEqual([brief('pin')])
  })
})

/** Every call the classic and the redesigned surfaces make about one listed job. */
const calls: Record<string, (job: CronJob, scope: CronOwnerScope) => Promise<unknown>> = {
  cancel: (job, scope) => cancelCronJobRun(job.id, scope),
  delete: (job, scope) => deleteCronJob(job.id, scope),
  edit: (job, scope) => updateCronJob(job.id, { name: 'New' }, scope),
  pause: (job, scope) => pauseCronJob(job.id, scope),
  resume: (job, scope) => resumeCronJob(job.id, scope),
  runs: (job, scope) => getCronJobRuns(job.id, 5, scope),
  trigger: (job, scope) => triggerCronJob(job.id, scope)
}

it.each(Object.keys(ROUTES).flatMap(name => Object.keys(calls).map(call => [call, name] as const)))(
  '%s from Routines reaches the listed agent alone on %s',
  async (call, name) => {
    use(name)
    const [job] = await getCronJobs('other')
    await calls[call](job, scopeFor(job))

    expect(sent).toHaveLength(1)
    expect(sent[0]).toMatchObject({ store: 'other', url: expect.stringContaining('profile=other') })
    expect(stores.pin).toEqual([brief('pin')])
  }
)

it('answers 404 for a job the listed agent no longer has, and leaves the other agent’s copy alone', async () => {
  use('legacy pinned SSH')
  const [job] = stores.other
  await deleteCronJob(job.id, scopeFor(job))

  await expect(deleteCronJob(job.id, scopeFor(job))).rejects.toThrow('Job not found')
  expect(stores).toEqual({ other: [], pin: [brief('pin')] })
})

it('asks the backend that listed the job, not one of the listed agent’s own', async () => {
  use('this device')
  setApiRequestProfile('window')
  await pauseCronJob('brief', scopeFor(brief('other')))

  // As the route, an agent with its own remote connection would be asked there instead.
  expect(sent[0]).toMatchObject({ profile: 'window', store: 'other' })

  // A delete held in one window agent's list and finished after it moved on still goes where the list came from.
  const held = scopeFor(brief('other'))
  setApiRequestProfile('elsewhere')
  setApiRequestConnection('box')
  await deleteCronJob('brief', held)
  expect(sent[1]).toMatchObject({ connectionId: undefined, profile: 'window', store: 'other' })
})
