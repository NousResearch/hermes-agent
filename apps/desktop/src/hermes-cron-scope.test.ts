// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestLocalMode } from './api/client'
import {
  createCronJob,
  createPausedCronJob,
  deleteCronJob,
  getCronJob,
  getCronJobRuns,
  getCronJobs,
  pauseCronJob,
  pinCronOwner,
  resumeCronJob,
  setApiRequestConnection,
  setApiRequestProfile,
  triggerCronJob,
  updateCronJob
} from './hermes'
import { deferred } from './test/deferred'

// Contract: every cron helper must carry the active gateway profile, so a
// multi-profile / remote user's cron list, runs, and mutations hit the backend
// they're actually on — not the primary/default. Without it, selecting a remote
// profile still showed the local primary's jobs (the "remote cron jobs don't
// show up" bug), the counterpart to the backend-action-helper fix in
// hermes-profile-scope.test.ts.
describe('cron helpers are profile-scoped', () => {
  const api = vi.fn(async (_req: { path: string; profile?: string }) => ({}) as never)

  beforeEach(() => {
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = { api }
    api.mockClear()
  })

  afterEach(() => {
    setApiRequestProfile(null)
    setApiRequestConnection(null)
    delete (window as { hermesDesktop?: unknown }).hermesDesktop
  })

  const lastProfile = () => api.mock.calls.at(-1)?.[0].profile

  it('omits profile when none is active (single-profile users unaffected)', () => {
    void getCronJobs()
    expect(lastProfile()).toBeUndefined()
  })

  it('forwards the active profile to every cron helper', () => {
    setApiRequestProfile('coder')

    void getCronJobs()
    void getCronJob('job-1')
    void getCronJobRuns('job-1')
    void createCronJob({ name: 'nightly', prompt: 'run', schedule: '0 3 * * *' } as never)
    void updateCronJob('job-1', { enabled: false } as never)
    void pauseCronJob('job-1')
    void resumeCronJob('job-1')
    void triggerCronJob('job-1')
    void deleteCronJob('job-1')

    for (const call of api.mock.calls) {
      expect(call[0].profile).toBe('coder')
    }
  })

  it('omits connectionId when the local pool serves the active gateway', () => {
    void getCronJobRuns('job-1')
    expect(api.mock.calls.at(-1)?.[0]).not.toHaveProperty('connectionId')
  })

  // Contract: with a registered gateway connection active, cron run sessions
  // live in THAT gateway's state.db — not in any local profile's. Every cron
  // helper must tag the owning connection so the main process routes the REST
  // call to the same backend the job list (and its runs) actually live on.
  // Without it, run history read a local state.db with zero cron rows and
  // every job showed "No runs yet" (#87882).
  it('forwards the active registry connection to every cron helper', () => {
    setApiRequestProfile('research')
    setApiRequestConnection('gw-tailscale')

    void getCronJobs('research')
    void getCronJob('job-1')
    void getCronJobRuns('job-1')
    void createCronJob({ name: 'nightly', prompt: 'run', schedule: '0 3 * * *' } as never)
    void updateCronJob('job-1', { enabled: false } as never)
    void pauseCronJob('job-1')
    void resumeCronJob('job-1')
    void triggerCronJob('job-1')
    void deleteCronJob('job-1')

    for (const call of api.mock.calls) {
      expect((call[0] as { connectionId?: string }).connectionId).toBe('gw-tailscale')
      expect(call[0].profile).toBe('research')
    }
  })

  it('never retries a paused save against the ordinary create route on an older machine', async () => {
    setApiRequestProfile('default')
    setApiRequestConnection('other')
    const body = { prompt: 'Check mail', schedule: 'every 1h' }
    const owner = { connectionId: 'studio', profile: 'ops' }
    api.mockRejectedValueOnce(new Error('404 Not Found'))
    await expect(createPausedCronJob('draft', body, owner, { install_id: 'machine', profile: 'ops' })).rejects.toThrow('404 Not Found')
    expect(api).toHaveBeenCalledTimes(1)
    expect(api.mock.calls[0][0]).toMatchObject({
      ...owner,
      body: { ...body, paused: true },
      method: 'POST',
      path: '/api/cron/jobs/paused/draft?profile=ops&expected_install=machine&expected_profile=ops'
    })
  })

  it('list accepts an explicit ?profile= for endpoint-level filtering', () => {
    // profileScoped() routes the backend process; the list endpoint ALSO
    // aggregates 'all' by default, so callers pass an explicit profile to
    // filter what the endpoint returns (sidebar / cron overlay scoping).
    void getCronJobs('worker_alpha')
    expect(api.mock.calls.at(-1)?.[0].path).toBe('/api/cron/jobs?profile=worker_alpha')

    void getCronJobs('all')
    expect(api.mock.calls.at(-1)?.[0].path).toBe('/api/cron/jobs?profile=all')

    // Omitting the arg keeps the legacy unfiltered path.
    void getCronJobs()
    expect(api.mock.calls.at(-1)?.[0].path).toBe('/api/cron/jobs')
  })
})

// Contract (#82527): the run rows a cron job returns are sessions like any
// other backend page, so they must carry the same ownership tag the session
// lists do — the registry connection that served them. Clicking a run then
// hands the open path a row whose (connection, profile) names the backend
// that actually holds it, instead of the ambient one a bare id resolves to.
describe('cron run rows carry their owning connection', () => {
  const run: { connection_id?: string; id: string; profile: string; source: string } = {
    id: 'cron-nightly-1',
    profile: 'research',
    source: 'cron'
  }

  const api = vi.fn(async () => ({ runs: [{ ...run }] }))

  beforeEach(() => {
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = { api }
    api.mockClear()
  })

  afterEach(() => {
    setApiRequestProfile(null)
    setApiRequestConnection(null)
    delete (window as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('stamps the active registry connection onto every run row', async () => {
    setApiRequestProfile('research')
    setApiRequestConnection('gw-tailscale')

    const rows = await getCronJobRuns('job-1')

    expect(rows[0].connection_id).toBe('gw-tailscale')
    // The backend's owning profile is preserved, not overwritten.
    expect(rows[0].profile).toBe('research')
  })

  it('leaves connectionless legacy primary rows on the profile-only route', async () => {
    const rows = await getCronJobRuns('job-1')

    expect(rows[0].connection_id).toBeUndefined()
  })

  it('leaves delayed local-primary runs on the profile door after selecting a remote gateway', async () => {
    // The ambient local door can resolve a profile to its legacy remote
    // override; a `local` tag would pin those runs back to this machine.
    setApiRequestLocalMode(true)
    const pending = deferred<{ runs: typeof run[] }>()
    api.mockReturnValueOnce(pending.promise)
    const request = getCronJobRuns('job-1')
    setApiRequestConnection('gw-tailscale')
    pending.resolve({ runs: [{ ...run }] })
    expect((await request)[0].connection_id).toBeUndefined()
    setApiRequestLocalMode(false)
  })

  it('stamps runs fetched through an explicit local pin with that pin', async () => {
    setApiRequestConnection('gw-tailscale')

    const rows = await getCronJobRuns('job-1', 20, { connectionId: 'local', profile: 'research' })

    expect(rows[0]).toMatchObject({ connection_id: 'local', profile: 'research' })
  })

  it('never clobbers an owner a row already names', async () => {
    setApiRequestConnection('gw-tailscale')
    api.mockResolvedValueOnce({ runs: [{ ...run, connection_id: 'gw-homelab' }] })

    const rows = await getCronJobRuns('job-1')

    expect(rows[0].connection_id).toBe('gw-homelab')
  })
})

describe('a create owner pinned before its await', () => {
  const api = vi.fn(async (_req: { connectionId?: string; path: string; profile?: string }) => ({}) as never)

  beforeEach(() => {
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = { api }
    api.mockClear()
  })

  afterEach(() => {
    setApiRequestConnection(null)
    setApiRequestLocalMode(false)
    delete (window as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('sends the cleanup to the gateway the create went to after a switch', () => {
    setApiRequestConnection('studio')
    const owner = pinCronOwner({ profile: 'ops' })
    void createCronJob({ prompt: 'run', schedule: '0 9 * * *' } as never, owner())

    setApiRequestConnection('homelab')
    void deleteCronJob('job-1', owner())

    expect(api.mock.calls.map(call => call[0].connectionId)).toEqual(['studio', 'studio'])
    expect(api.mock.calls.at(-1)?.[0].profile).toBe('ops')
  })

  it('pins the local pool once the window moved off it, and stays untagged while it did not', () => {
    setApiRequestLocalMode(true)
    const owner = pinCronOwner({ profile: 'ops' })
    void deleteCronJob('job-1', owner())
    expect(api.mock.calls.at(-1)?.[0]).not.toHaveProperty('connectionId')

    setApiRequestConnection('homelab')
    void deleteCronJob('job-1', owner())
    expect(api.mock.calls.at(-1)?.[0].connectionId).toBe('local')
  })
})
