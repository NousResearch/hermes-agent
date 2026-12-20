// @vitest-environment jsdom
import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { StrictMode } from 'react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import type * as HermesApi from '@/hermes'
import type { AutomationBlueprint, CronJob, ProfileInfo } from '@/hermes'
import { en } from '@/i18n/en'
import { requestModelOptions } from '@/lib/model-options'
import { queryClient } from '@/lib/query-client'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $cronJobs, setCronFocusJobId, setCronJobs } from '@/store/cron'
import { bindDesktopMetrics, captureDesktopMetricsGate, resetDesktopMetricsForTests } from '@/store/desktop-metrics'
import {
  immediateMetricsLocks,
  setMetricsGate,
  settleMetrics,
  storedMetricsRecords
} from '@/store/desktop-metrics-test-locks'
import { $fleetRoster } from '@/store/fleet-roster'
import { registerGatewayReconnect } from '@/store/gateway-reconnect'
import { setInterfaceMode } from '@/store/interface-mode'
import { notify, notifyError } from '@/store/notifications'
import { $profiles } from '@/store/profile'
import { $shellChoice } from '@/store/shell-variant'
import { deferred } from '@/test/deferred'

import { SimplifiedGlobalNav } from '../chat/sidebar/simplified-global-nav'

import { $heldRoutine } from './routine-held-delete'
import { RUNS_BATCH } from './routine-runs'
import { routinesByAgent } from './routines-by-agent'
import { routinesCopy } from './routines-copy'
import { RoutinesPage } from './routines-page'
import { $routineSelection, $routineSheet, closeRoutineSheet, openRoutineSheet, selectRoutine } from './routines-store'

const api = vi.hoisted(() => ({
  createCronJob: vi.fn(),
  createPausedCronJob: vi.fn(),
  deleteCronJob: vi.fn(),
  getAutomationBlueprints: vi.fn(),
  getCronJobRuns: vi.fn(),
  getCronJobs: vi.fn(),
  getGlobalModelOptions: vi.fn(),
  getOwnerCronDeliveryTargets: vi.fn(),
  getPausedCronTarget: vi.fn(),
  getSkills: vi.fn(),
  pauseCronJob: vi.fn(),
  resumeCronJob: vi.fn(),
  triggerCronJob: vi.fn(),
  updateCronJob: vi.fn()
}))

vi.mock('@/hermes', async importOriginal => ({ ...(await importOriginal<typeof HermesApi>()), ...api }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('@/lib/model-options', () => ({ requestModelOptions: vi.fn(async () => ({ providers: [] })) }))

const copy = routinesCopy('en')

const brief = {
  deliver: 'local',
  enabled: true,
  id: 'job-brief',
  name: 'Daily brief',
  next_run_at: '2099-01-01T07:00:00Z',
  profile: 'default',
  prompt: 'Brief me',
  schedule: { expr: '0 7 * * *', kind: 'cron' },
  state: 'scheduled'
} as CronJob

const review = { ...brief, id: 'job-review', name: 'Weekly review' } as CronJob

const failing = {
  ...brief,
  failure_streak: 1,
  id: 'job-flights',
  last_error: 'RuntimeError: The request timed out. Retry later.',
  last_run_at: new Date(Date.now() - 86_400_000).toISOString(),
  latest_execution: { id: 'e1', status: 'failed' },
  name: 'Flight price monitor',
  profile: 'ops'
} as CronJob

const paused = { ...brief, enabled: false, id: 'job-follow', name: 'Candidate follow-ups', state: 'paused' } as CronJob

const workday: AutomationBlueprint = {
  appUrl: '',
  category: 'daily',
  command: '/blueprint workday-start',
  description: 'A weekday nudge with your agenda.',
  fields: [],
  key: 'workday-start',
  prefill: {
    deliver: 'origin',
    name: 'Workday start reminder',
    prompt: 'Give the user a brief weekday start-of-day nudge.',
    schedule: '0 9 * * 1-5',
    skills: ['google-workspace']
  },
  tags: [],
  title: 'Workday start reminder'
}

const inbox: AutomationBlueprint = {
  ...workday,
  category: 'email',
  description: 'Ping only about mail that needs attention.',
  key: 'important-mail',
  prefill: null,
  title: 'Important-mail monitor'
}

function LocationProbe() {
  const location = useLocation()

  return <span data-testid="location">{`${location.pathname}${location.search}`}</span>
}

function renderPage(path = '/cron', { strict = false } = {}) {
  const page = (
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={[path]}>
        <RoutinesPage onClose={vi.fn()} />
        <LocationProbe />
      </MemoryRouter>
    </QueryClientProvider>
  )

  return render(strict ? <StrictMode>{page}</StrictMode> : page)
}

const heading = () => screen.getByRole('heading', { level: 1 })
const sheet = () => screen.getByRole('dialog')

async function openNewRoutine() {
  fireEvent.click(screen.getByRole('button', { name: en.cron.newCron }))

  return screen.findByRole('dialog', { name: copy.createTitle })
}

/** Focus `element` as Tab does: keyboard focus is what opens a tooltip (jsdom has no :focus-visible). */
function keyboardFocus(element: HTMLElement) {
  const matches = Element.prototype.matches

  vi.spyOn(Element.prototype, 'matches').mockImplementation(function (this: Element, selector: string) {
    return selector === ':focus-visible' ? this === element : matches.call(this, selector)
  })
  act(() => element.focus())
  vi.mocked(Element.prototype.matches).mockRestore()
}

/** IntersectionObserver for the run history's "load more" edge: a test reaches it by hand. */
let reachEnd: () => void = () => undefined

beforeAll(() => {
  HTMLElement.prototype.scrollIntoView ??= () => undefined
  HTMLElement.prototype.hasPointerCapture ??= () => false
  HTMLElement.prototype.releasePointerCapture ??= () => undefined
  vi.stubGlobal(
    'IntersectionObserver',
    class {
      constructor(callback: IntersectionObserverCallback) {
        reachEnd = () => callback([{ isIntersecting: true } as IntersectionObserverEntry], this as never)
      }

      observe() {}

      disconnect() {}
    }
  )
})

beforeEach(() => {
  localStorage.clear()
  $shellChoice.set(true)
  $profiles.set([{ name: 'default' }, { name: 'ops' }] as ProfileInfo[])
  setCronJobs([brief, failing, paused])
  api.getCronJobs.mockResolvedValue([brief, failing, paused])
  api.getCronJobRuns.mockResolvedValue([])
  api.getAutomationBlueprints.mockResolvedValue({ blueprints: [workday, inbox] })
  api.getOwnerCronDeliveryTargets.mockResolvedValue([
    { home_env_var: null, home_target_set: true, id: 'local', name: 'Local (save only)' },
    { home_env_var: null, home_target_set: true, id: 'bot-chat:default', name: 'Bot Chat (default)' }
  ])
  api.pauseCronJob.mockResolvedValue(brief)
  api.resumeCronJob.mockResolvedValue(brief)
  api.deleteCronJob.mockResolvedValue({ ok: true })
})

afterEach(() => {
  cleanup()
  queryClient.clear()
  closeRoutineSheet()
  selectRoutine(null)
  $heldRoutine.set(null)
  setCronFocusJobId(null)
  setCronJobs([])
  setInterfaceMode('advanced')
  $shellChoice.set(null)
  vi.clearAllMocks()
})

describe('the first routine saved', () => {
  const realNavigator = globalThis.navigator

  beforeEach(() => {
    immediateMetricsLocks()
    resetDesktopMetricsForTests()
    $apiRequestScope.set({ connectionId: 'gateway', profile: 'default' })
    bindDesktopMetrics(null, 'gateway|default')
    api.createCronJob.mockResolvedValue({ ...brief, id: 'job-new', name: 'Inbox sweep' })
  })

  afterEach(() => {
    resetDesktopMetricsForTests()
    // Only the metrics lock stub: the page's IntersectionObserver stub stays for the other tests.
    vi.stubGlobal('navigator', realNavigator)
  })

  async function createOne() {
    const created = await openNewRoutine()
    fireEvent.click(within(created).getByRole('radio', { name: new RegExp(copy.blank) }))
    fireEvent.change(within(created).getByLabelText(new RegExp(`^${copy.name}`)), { target: { value: 'Inbox sweep' } })
    fireEvent.change(within(created).getByLabelText(copy.instruction), { target: { value: 'Summarize my inbox' } })
    fireEvent.click(within(created).getByRole('combobox', { name: copy.frequency }))
    fireEvent.click(await screen.findByRole('option', { name: copy.frequencies.daily }))
    await act(async () => fireEvent.click(screen.getByRole('button', { name: en.cron.createAction })))
    await waitFor(() => expect(api.createCronJob).toHaveBeenCalled())
    await settleMetrics()
  }

  const sticking = () =>
    Object.fromEntries(
      storedMetricsRecords()
        .flatMap(record => Object.entries(record.today?.actions ?? {}))
        .filter(([key]) => key.startsWith('ia.sticking.'))
    )

  it('counts a routine created where the list had none, once', async () => {
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    setCronJobs([])
    api.getCronJobs.mockResolvedValue([])
    renderPage()
    await screen.findByText(en.cron.emptyTitleNew)
    await createOne()

    expect(sticking()).toEqual({ 'ia.sticking.first_routine|click': 1 })
    expect(JSON.stringify(storedMetricsRecords())).not.toMatch(/Inbox sweep|Summarize/)
  })

  it('is not the first when routines already exist', async () => {
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    renderPage()
    await createOne()

    expect(sticking()).toEqual({})
  })

  it('does not count a save started while consent was off that lands after opt-in', async () => {
    await setMetricsGate(captureDesktopMetricsGate, 'off')
    setCronJobs([])
    api.getCronJobs.mockResolvedValue([])

    let land: (job: CronJob) => void = () => undefined

    api.createCronJob.mockImplementationOnce(() => new Promise<CronJob>(resolve => (land = resolve)))
    renderPage()
    await screen.findByText(en.cron.emptyTitleNew)
    await createOne()

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    await act(async () => land({ ...brief, id: 'job-new', name: 'Inbox sweep' }))
    await settleMetrics()

    expect(sticking()).toEqual({})
  })

  it('records nothing while consent is off', async () => {
    await setMetricsGate(captureDesktopMetricsGate, 'off')
    setCronJobs([])
    api.getCronJobs.mockResolvedValue([])
    renderPage()
    await screen.findByText(en.cron.emptyTitleNew)
    await createOne()

    expect(storedMetricsRecords()).toEqual([])
  })
})

describe('the Routines page', () => {
  it('lands on the full-page Routines list by state, and opens detail with a Routines breadcrumb', async () => {
    renderPage()

    expect(screen.queryByRole('complementary')).toBeNull()
    expect(screen.getByRole('heading', { level: 2, name: copy.groups.attention })).toBeTruthy()
    expect(screen.getByRole('heading', { level: 2, name: copy.groups.scheduled })).toBeTruthy()
    expect(screen.getByRole('heading', { level: 2, name: copy.groups.paused })).toBeTruthy()
    expect(heading().textContent).toContain(en.cron.title)

    fireEvent.click(screen.getByRole('button', { name: /Flight price monitor/ }))
    expect(heading().textContent).toContain('Flight price monitor')
    fireEvent.click(screen.getByRole('button', { name: en.cron.title }))
    expect(heading().textContent).toContain(en.cron.title)
  })

  it('opens the routine a link picked, and lands on the list when Routines is visited again later', async () => {
    // A link selects its routine before navigating; React's development remount check keeps it.
    selectRoutine({ id: brief.id, profile: 'default' })
    const { unmount } = renderPage('/cron', { strict: true })
    expect(heading().textContent).toContain('Daily brief')
    unmount()
    await act(() => new Promise(resolve => setTimeout(resolve)))

    renderPage()

    expect(heading().textContent).toContain(en.cron.title)
    expect(screen.getByRole('heading', { level: 2, name: copy.groups.scheduled })).toBeTruthy()
  })

  it('says there are no routines yet, with New routine, when there are none', async () => {
    setCronJobs([])
    api.getCronJobs.mockResolvedValue([])
    renderPage()

    expect(await screen.findByText(en.cron.emptyTitleNew)).toBeTruthy()
    expect(screen.getByText(copy.emptyDescription)).toBeTruthy()
  })

  it('surfaces a 401 on /api/cron/jobs with Reconnect instead of the empty state, then reloads', async () => {
    setCronJobs([])
    api.getCronJobs.mockRejectedValueOnce(new Error('401: {"detail":"Unauthorized"}'))
    const reconnect = vi.fn(async () => undefined)
    const offReconnect = registerGatewayReconnect(reconnect)

    try {
      renderPage()

      expect(await screen.findByText(en.boot.failure.remoteTitle)).toBeTruthy()
      expect(screen.queryByText(en.cron.emptyTitleNew)).toBeNull()

      api.getCronJobs.mockResolvedValueOnce([brief])
      fireEvent.click(screen.getByRole('button', { name: en.prompts.reconnect }))

      await waitFor(() => expect(reconnect).toHaveBeenCalledWith({ forceRevalidate: true }))
      expect(await screen.findByText('Daily brief')).toBeTruthy()
    } finally {
      offReconnect()
    }
  })

  it('replaces an older page-local 503 error with a newer background 401 Reconnect action', async () => {
    setCronJobs([])
    api.getCronJobs.mockRejectedValueOnce(new Error('503: unavailable'))
    renderPage()

    expect(await screen.findByRole('button', { name: en.common.retry })).toBeTruthy()

    const { refreshCronJobs } = await import('../cron/cron-actions')
    const { $sessionListProfileScope, sidebarProfileForScope } = await import('@/store/profile')

    api.getCronJobs.mockRejectedValueOnce(new Error('401: Unauthorized'))
    await act(async () => {
      await refreshCronJobs(sidebarProfileForScope($sessionListProfileScope.get()))
    })

    expect(screen.getByText(en.boot.failure.remoteTitle)).toBeTruthy()
    expect(screen.getByRole('button', { name: en.prompts.reconnect })).toBeTruthy()
    expect(screen.queryByRole('button', { name: en.common.retry })).toBeNull()
  })

  it('keeps a known 401 visible while a later background poll is still in flight', async () => {
    setCronJobs([])
    api.getCronJobs.mockResolvedValueOnce([])
    renderPage()

    expect(await screen.findByText(en.cron.emptyTitleNew)).toBeTruthy()

    const { refreshCronJobs } = await import('../cron/cron-actions')
    const { $sessionListProfileScope, sidebarProfileForScope } = await import('@/store/profile')
    const poll = () => refreshCronJobs(sidebarProfileForScope($sessionListProfileScope.get()))

    api.getCronJobs.mockRejectedValueOnce(new Error('401: Unauthorized'))
    await act(async () => {
      await poll()
    })
    expect(screen.getByRole('button', { name: en.prompts.reconnect })).toBeTruthy()

    let answer: (jobs: CronJob[]) => void = () => undefined
    api.getCronJobs.mockReturnValueOnce(new Promise<CronJob[]>(resolve => (answer = resolve)))
    let pending: Promise<unknown> = Promise.resolve()
    await act(async () => {
      pending = poll()
    })

    expect(screen.getByRole('button', { name: en.prompts.reconnect })).toBeTruthy()
    expect(screen.queryByText(en.cron.emptyTitleNew)).toBeNull()

    await act(async () => {
      answer([brief])
      await pending
    })
    expect(await screen.findByText('Daily brief')).toBeTruthy()
  })

  it('surfaces a non-auth cron load failure with Retry instead of the empty state', async () => {
    setCronJobs([])
    api.getCronJobs.mockRejectedValueOnce(new Error('backend unavailable'))
    renderPage()

    expect(await screen.findByText(en.cron.failedLoad)).toBeTruthy()
    expect(screen.queryByText(en.cron.emptyTitleNew)).toBeNull()

    api.getCronJobs.mockResolvedValueOnce([brief])
    fireEvent.click(screen.getByRole('button', { name: en.common.retry }))
    expect(await screen.findByText('Daily brief')).toBeTruthy()
  })

  it('offers Run now and Pause on a routine that is on, Run routine and Resume on a paused one', async () => {
    selectRoutine({ id: brief.id, profile: 'default' })
    const { unmount } = renderPage()

    expect(screen.getByRole('button', { name: copy.actions.runNow })).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: en.cron.pause }))
    await waitFor(() => expect(api.pauseCronJob).toHaveBeenCalledWith(brief.id, { profile: 'default' }))
    unmount()

    selectRoutine({ id: paused.id, profile: 'default' })
    renderPage()

    expect(screen.getByRole('button', { name: copy.actions.runRoutine })).toBeTruthy()
    expect(screen.queryByRole('button', { name: en.cron.pause })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: en.cron.resume }))
    await waitFor(() => expect(api.resumeCronJob).toHaveBeenCalledWith(paused.id, { profile: 'default' }))
  })

  it('offers neither Pause nor Resume on a routine that has finished its runs', () => {
    const finished = { ...brief, enabled: false, id: 'job-done', name: 'One-off report', state: 'completed' } as CronJob
    setCronJobs([brief, finished])
    selectRoutine({ id: finished.id, profile: 'default' })
    renderPage()

    expect(screen.getByRole('button', { name: en.cron.edit })).toBeTruthy()
    expect(screen.queryByRole('button', { name: en.cron.pause })).toBeNull()
    expect(screen.queryByRole('button', { name: en.cron.resume })).toBeNull()
  })

  // A one-off whose run failed has no run left either, and the backend refuses to pause it; a
  // recurring routine in the same state still has its schedule.
  it('offers Pause on a failed routine only while it still has runs to come', () => {
    const failed = { ...brief, id: 'job-failed', name: 'One-off import', state: 'error' } as CronJob
    setCronJobs([
      { ...failed, schedule: { kind: 'once' } },
      { ...failed, id: 'job-stuck', schedule: { kind: 'cron' } }
    ])
    selectRoutine({ id: 'job-failed', profile: 'default' })
    const view = renderPage()
    expect(screen.queryByRole('button', { name: en.cron.pause })).toBeNull()
    view.unmount()

    selectRoutine({ id: 'job-stuck', profile: 'default' })
    renderPage()
    expect(screen.getByRole('button', { name: en.cron.pause })).toBeTruthy()
  })

  it('explains each header action in a tooltip that keyboard focus opens too', async () => {
    selectRoutine({ id: brief.id, profile: 'default' })
    renderPage()

    const tips: [string, string][] = [
      [copy.actions.runNow, copy.actions.runNowHint],
      [en.cron.pause, en.cron.pause],
      [en.cron.edit, en.cron.edit]
    ]

    for (const [name, tip] of tips) {
      keyboardFocus(screen.getByRole('button', { name }))
      expect((await screen.findByRole('tooltip')).textContent).toBe(tip)
      act(() => screen.getByRole('button', { name }).blur())
      await waitFor(() => expect(screen.queryByRole('tooltip')).toBeNull())
    }
  })

  it('says which run failed and why, and retries it', async () => {
    api.triggerCronJob.mockResolvedValue(failing)
    selectRoutine({ id: failing.id, profile: 'ops' })
    renderPage()

    expect(screen.getByText(copy.banner.failed.yesterday(''))).toBeTruthy()
    expect(screen.getByText(/^The request timed out\./)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: copy.actions.retry }))
    await waitFor(() => expect(api.triggerCronJob).toHaveBeenCalledWith(failing.id, { profile: 'ops' }))
  })

  it('shows what the routine does beside when it runs and where results go', async () => {
    selectRoutine({ id: brief.id, profile: 'default' })
    renderPage()
    const summary = screen.getByRole('region', { name: 'Daily brief' })

    expect(within(summary).getByText('Brief me')).toBeTruthy()
    expect(within(summary).getByText(copy.frequency)).toBeTruthy()
    expect(within(summary).getByText(copy.lastRan)).toBeTruthy()
    expect(within(summary).getByText(copy.notRunYet)).toBeTruthy()
    expect(within(summary).getByText(copy.keptInRuns)).toBeTruthy()
  })

  it('keeps the status chip beside the H1, out of the heading’s own name', () => {
    selectRoutine({ id: brief.id, profile: 'default' })
    renderPage()

    // PageHeader's badge (DESIGN.md §Page header): the chip shares the H1's row, never its name.
    const name = heading().parentElement as HTMLElement

    expect(name.className).toContain('portal-page-header-name')
    expect(heading().textContent).toBe('Daily brief')
    expect(within(name).getByText(copy.status.on)).toBeTruthy()
  })
})

describe('the run history', () => {
  const run = (id: string, patch: Record<string, unknown> = {}) => ({
    ended_at: 1_700_000_052,
    id,
    source: 'cron',
    started_at: 1_700_000_000,
    ...patch
  })

  it('offers each run’s View in the row, and says what went wrong in place for a run with no chat', async () => {
    api.getCronJobRuns.mockResolvedValue([
      run('cron_job-brief_1'),
      {
        id: 'cron_output:job-brief:1',
        source: 'cron_output',
        started_at: 1_699_990_000,
        title: 'FAILED · Script exited 1'
      }
    ])
    selectRoutine({ id: brief.id, profile: 'default' })
    render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter>
          <RoutinesPage onClose={vi.fn()} onOpenSession={vi.fn()} />
        </MemoryRouter>
      </QueryClientProvider>
    )
    const table = await screen.findByRole('table')
    const [, first, second] = within(table).getAllByRole('row')

    expect(within(first).getByText('52s')).toBeTruthy()
    expect(within(first).getByRole('button', { name: copy.actions.view })).toBeTruthy()
    expect(within(second).getByText(copy.runChips.failed)).toBeTruthy()
    fireEvent.click(within(second).getByRole('button', { name: copy.actions.viewError }))
    expect(screen.getByText('Script exited 1')).toBeTruthy()
  })

  it('draws the history on the shared card-table hook, so its rows fill the card', async () => {
    api.getCronJobRuns.mockResolvedValue([run('cron_job-brief_1')])
    selectRoutine({ id: brief.id, profile: 'default' })
    renderPage()

    const table = await screen.findByRole('table')

    // The card gives its whole bleed to the rows (page-section.css card-table): a row's fill and the
    // hairline above it run to the card's edges, never an inset box inside it.
    expect(table.parentElement?.getAttribute('data-card')).toBe('table')
  })

  it('loads the next batch as the end of the history scrolls into view', async () => {
    api.getCronJobRuns.mockImplementation(async (_id: string, limit: number) =>
      Array.from({ length: limit }, (_, index) => run(`cron_job-brief_${index}`, { started_at: 1_700_000_000 - index }))
    )
    selectRoutine({ id: brief.id, profile: 'default' })
    renderPage()
    await screen.findByRole('table')

    expect(api.getCronJobRuns).toHaveBeenLastCalledWith(brief.id, RUNS_BATCH, { profile: 'default' })
    act(() => reachEnd())
    await waitFor(() =>
      expect(api.getCronJobRuns).toHaveBeenLastCalledWith(brief.id, 2 * RUNS_BATCH, { profile: 'default' })
    )
    await waitFor(() => expect(within(screen.getByRole('table')).getAllByRole('row')).toHaveLength(2 * RUNS_BATCH + 1))
  })
})

describe('creating a routine', () => {
  it('shows nothing but where to start until a start is picked', async () => {
    renderPage()
    const created = await openNewRoutine()

    expect(within(created).getByLabelText(copy.agent)).toBeTruthy()
    expect(within(created).getByRole('radio', { name: new RegExp(copy.blank) })).toBeTruthy()
    expect(within(created).queryByLabelText(copy.instruction)).toBeNull()
    expect(within(created).queryByText(/^First run/)).toBeNull()
  })

  it('offers Create only once the new routine has a start', async () => {
    renderPage()
    const created = await openNewRoutine()
    const create = () => screen.getByRole<HTMLButtonElement>('button', { name: en.cron.createAction })

    // Nothing to create yet: a submit could only fail on fields the sheet has not shown.
    expect(create().disabled).toBe(true)

    fireEvent.click(within(created).getByRole('radio', { name: new RegExp(copy.blank) }))
    expect(create().disabled).toBe(false)
  })

  it('needs no agent choice with only one agent', async () => {
    $profiles.set([{ name: 'default' }] as ProfileInfo[])
    renderPage()
    const created = await openNewRoutine()

    expect(within(created).queryByLabelText(copy.agent)).toBeNull()
  })

  it('asks for a frequency, then says when it first runs, and creates it in its agent', async () => {
    api.createCronJob.mockResolvedValue({ ...brief, id: 'job-new', name: 'Inbox sweep' })
    renderPage()
    const created = await openNewRoutine()
    fireEvent.click(within(created).getByRole('radio', { name: new RegExp(copy.blank) }))
    fireEvent.change(within(created).getByLabelText(new RegExp(`^${copy.name}`)), { target: { value: 'Inbox sweep' } })
    fireEvent.change(within(created).getByLabelText(copy.instruction), { target: { value: 'Summarize my inbox' } })

    // No frequency yet: no read-back and no first run, and Create asks for one.
    expect(screen.queryByText(/^First run/)).toBeNull()
    await act(async () => fireEvent.click(screen.getByRole('button', { name: en.cron.createAction })))
    expect(within(created).getByText(copy.scheduleRequired)).toBeTruthy()
    expect(api.createCronJob).not.toHaveBeenCalled()

    fireEvent.click(within(created).getByRole('combobox', { name: copy.frequency }))
    fireEvent.click(await screen.findByRole('option', { name: copy.frequencies.daily }))
    expect(within(created).getByText('Every day at 9:00 AM')).toBeTruthy()
    expect(screen.getByText(/^First run: (today|tomorrow), 9:00 AM$/)).toBeTruthy()

    await act(async () => fireEvent.click(screen.getByRole('button', { name: en.cron.createAction })))

    expect(api.createCronJob).toHaveBeenCalledWith(
      { deliver: 'local', name: 'Inbox sweep', prompt: 'Summarize my inbox', schedule: '0 9 * * *' },
      { profile: 'default' }
    )
    expect(vi.mocked(notify)).toHaveBeenCalledWith(expect.objectContaining({ kind: 'success', title: en.cron.created }))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    expect($routineSelection.get()).toEqual({ id: 'job-new', profile: 'default' })
  })

  it('starts from a template: searched by category, everything it can fill already filled', async () => {
    api.createCronJob.mockResolvedValue({ ...brief, id: 'job-workday', name: 'Workday start reminder' })
    renderPage()
    const created = await openNewRoutine()
    fireEvent.click(within(created).getByRole('radio', { name: new RegExp(copy.template) }))

    expect(await within(created).findByRole('region', { name: copy.templateCategories.daily })).toBeTruthy()
    expect(within(created).getByRole('region', { name: copy.templateCategories.email })).toBeTruthy()
    fireEvent.change(within(created).getByPlaceholderText(copy.searchTemplates), { target: { value: 'weekday' } })
    expect(within(created).queryByRole('region', { name: copy.templateCategories.email })).toBeNull()
    fireEvent.click(within(created).getByRole('button', { name: /Workday start reminder/ }))

    expect((within(created).getByLabelText(new RegExp(`^${copy.name}`)) as HTMLInputElement).value).toBe(
      'Workday start reminder'
    )
    expect((within(created).getByLabelText(copy.instruction) as HTMLTextAreaElement).value).toBe(
      'Give the user a brief weekday start-of-day nudge.'
    )
    expect(within(created).getByText('Monday to Friday at 9:00 AM')).toBeTruthy()
    expect(screen.getByText(/^First run: /)).toBeTruthy()

    await act(async () => fireEvent.click(screen.getByRole('button', { name: en.cron.createAction })))

    expect(api.createCronJob).toHaveBeenCalledWith(
      expect.objectContaining({ deliver: 'local', schedule: '0 9 * * 1-5', skills: ['google-workspace'] }),
      { profile: 'default' }
    )
  })

  it.each(['resolve', 'reject', 'replace'])('ignores a delayed paused lookup after opening another sheet (%s)', async outcome => {
    const lookup = deferred<{ install_id: string; profile: string }>()
    api.getPausedCronTarget.mockReturnValueOnce(lookup.promise)
    api.createPausedCronJob.mockResolvedValue({ ...paused, id: 'old', profile: 'default', next_run_at: null })
    const first = renderPage()
    const created = await openNewRoutine()
    fireEvent.click(within(created).getByRole('radio', { name: new RegExp(copy.blank) }))
    fireEvent.change(within(created).getByLabelText(copy.instruction), { target: { value: 'Old draft' } })
    fireEvent.click(within(created).getByRole('combobox', { name: copy.frequency }))
    fireEvent.click(await screen.findByRole('option', { name: copy.frequencies.daily }))
    fireEvent.click(screen.getByRole('button', { name: copy.savePaused }))
    expect(api.getPausedCronTarget).toHaveBeenCalledTimes(1)

    if (outcome !== 'replace') {
      first.unmount()
      await waitFor(() => expect($routineSheet.get().mode).toBe('closed'))
    }
    const selection = { id: failing.id, profile: 'ops' }
    act(() => {
      selectRoutine(selection)
      openRoutineSheet({ mode: 'edit', ref: selection })
    })
    if (outcome !== 'replace') {
      renderPage()
    }

    const next = await screen.findByRole('dialog', { name: copy.editTitle('Flight price monitor') })
    await act(async () => {
      if (outcome !== 'reject') {
        lookup.resolve({ install_id: 'machine', profile: 'default' })
      } else {
        lookup.reject(new Error('old request failed'))
      }
    })
    expect.soft($routineSelection.get()).toEqual(selection)
    expect.soft($routineSheet.get()).toEqual({ mode: 'edit', ref: selection })
    expect.soft(next.isConnected).toBe(true)
    expect.soft(api.createPausedCronJob).not.toHaveBeenCalled()
    expect.soft(notify).not.toHaveBeenCalled()
    expect(notifyError).not.toHaveBeenCalled()
  })

  it('saves a new routine paused in its one create request, then opens it to inspect before it is armed', async () => {
    const target = { install_id: 'machine', profile: 'main-ops' }
    const lookup = deferred<typeof target>()
    api.getPausedCronTarget.mockReturnValueOnce(lookup.promise)
    api.createPausedCronJob.mockResolvedValue({ ...paused, next_run_at: null, id: 'job-staged', name: 'Inbox sweep', profile: target.profile })
    openRoutineSheet({ mode: 'create', profile: 'ops' })
    renderPage()
    const created = await screen.findByRole('dialog', { name: copy.createTitle })
    fireEvent.click(within(created).getByRole('radio', { name: new RegExp(copy.blank) }))
    fireEvent.change(within(created).getByLabelText(new RegExp(`^${copy.name}`)), { target: { value: 'Inbox sweep' } })
    fireEvent.change(within(created).getByLabelText(copy.instruction), { target: { value: 'Summarize my inbox' } })
    fireEvent.click(within(created).getByRole('combobox', { name: copy.frequency }))
    fireEvent.click(await screen.findByRole('option', { name: copy.frequencies.daily }))

    fireEvent.click(screen.getByRole('button', { name: copy.savePaused }))
    expect(api.createPausedCronJob).not.toHaveBeenCalled()
    await act(async () => lookup.resolve(target))

    // Paused at birth: the scheduler never holds an armed copy, so no later request can lose the pause.
    expect(api.createPausedCronJob).toHaveBeenCalledTimes(1)
    expect(api.createPausedCronJob).toHaveBeenCalledWith(
      expect.any(String),
      { deliver: 'local', name: 'Inbox sweep', prompt: 'Summarize my inbox', schedule: '0 9 * * *' },
      { profile: 'ops' },
      target
    )
    expect(api.pauseCronJob).not.toHaveBeenCalled()
    expect(api.resumeCronJob).not.toHaveBeenCalled()
    expect(vi.mocked(notify)).toHaveBeenCalledWith(
      expect.objectContaining({ message: `Inbox sweep · ${copy.savedPaused}`, title: en.cron.created })
    )
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    expect($routineSelection.get()).toEqual({ id: 'job-staged', profile: target.profile })
  })

  it('keeps the paused draft in its sheet when the save fails, and never sends an armed copy', async ({ onTestFinished }) => {
    const before = $apiRequestScope.get()
    onTestFinished(() => $apiRequestScope.set(before))
    $apiRequestScope.set({ ...before, connectionId: 'gateway' })
    const target = { install_id: 'machine', profile: 'default' }
    api.getPausedCronTarget.mockResolvedValue(target)
    api.createPausedCronJob.mockRejectedValue(new Error('network down'))
    renderPage()
    const created = await openNewRoutine()
    fireEvent.click(within(created).getByRole('radio', { name: new RegExp(copy.blank) }))
    fireEvent.change(within(created).getByLabelText(copy.instruction), { target: { value: 'Summarize my inbox' } })
    fireEvent.click(within(created).getByRole('combobox', { name: copy.frequency }))
    fireEvent.click(await screen.findByRole('option', { name: copy.frequencies.daily }))

    await act(async () => fireEvent.click(screen.getByRole('button', { name: copy.savePaused })))

    expect(api.createPausedCronJob).toHaveBeenCalledTimes(1)
    const [key, payload, owner] = api.createPausedCronJob.mock.calls[0]
    expect(key).toBeTruthy()
    expect(screen.getByRole('dialog', { name: copy.createTitle })).toBeTruthy()
    const instruction = within(created).getByLabelText(copy.instruction) as HTMLTextAreaElement
    expect(instruction.value).toBe('Summarize my inbox')
    fireEvent.change(instruction, { target: { value: 'Updated draft' } })
    const form = within(created).getByLabelText(copy.instruction).closest('form')
    if (!form) {
      throw new Error('Missing routine form')
    }

    await act(async () => fireEvent.submit(form))
    expect(api.createPausedCronJob).toHaveBeenLastCalledWith(key, { ...payload, prompt: 'Updated draft' }, owner, target)
    for (const change of [{ profile: 'remapped' }, { install_id: 'different' }]) {
      api.getPausedCronTarget.mockResolvedValueOnce({ ...target, ...change })
      await act(async () => fireEvent.submit(form))
    }
    expect(api.createPausedCronJob).toHaveBeenCalledTimes(2)
    const original = $apiRequestScope.get()
    const registry = $connectionsRegistry.get()
    try {
      act(() => $apiRequestScope.set({ ...original, connectionId: 'another-machine' }))
      await act(async () => fireEvent.submit(form))
      expect(api.createPausedCronJob).toHaveBeenCalledTimes(2)
      act(() => {
        $apiRequestScope.set(original)
        const id = original.connectionId || 'local'
        $connectionsRegistry.set({
          connections: [
            { id, kind: 'ssh', label: 'Work', remoteProfile: 'retargeted', tokenPreview: null, tokenSet: false }
          ],
          primary: id,
          secureTokenStorage: true,
          version: 2
        })
      })
      await act(async () => fireEvent.submit(form))
      expect(api.createPausedCronJob).toHaveBeenCalledTimes(2)
    } finally {
      act(() => {
        $connectionsRegistry.set(registry)
        $apiRequestScope.set(original)
      })
    }
    api.createPausedCronJob.mockResolvedValueOnce({ ...brief, profile: owner.profile })
    await act(async () => fireEvent.click(screen.getByRole('button', { name: copy.savePaused })))
    expect(api.createPausedCronJob).toHaveBeenCalledTimes(3)
    expect(screen.getByRole('dialog', { name: copy.createTitle })).toBeTruthy()
    api.createPausedCronJob.mockResolvedValueOnce({ ...paused, next_run_at: null, profile: 'somewhere-else' })
    await act(async () => fireEvent.submit(form))
    expect(screen.getByRole('dialog', { name: copy.createTitle })).toBeTruthy()
    expect(api.createCronJob).not.toHaveBeenCalled()
    expect(screen.queryByRole('button', { name: en.cron.createAction })).toBeNull()
  })

  it('opens for the agent an agent’s page asked for', async () => {
    openRoutineSheet({ mode: 'create', profile: 'ops' })
    renderPage('/cron', { strict: true })
    const created = await screen.findByRole('dialog', { name: copy.createTitle })

    expect(within(created).getByRole('combobox', { name: copy.agent }).textContent).toBe('ops')
  })

  it('leaves newer link state alone when the previous page resets before the next mount', async () => {
    const first = renderPage()
    await openNewRoutine()
    first.unmount()
    const selection = { id: failing.id, profile: 'ops' }
    selectRoutine(selection)
    openRoutineSheet({ mode: 'edit', ref: selection })
    await act(() => new Promise(resolve => setTimeout(resolve)))
    expect($routineSelection.get()).toEqual(selection)
    expect($routineSheet.get()).toEqual({ mode: 'edit', ref: selection })
  })

  it('closes the sheet when the page goes away, so coming back starts clean', async () => {
    const { unmount } = renderPage('/cron', { strict: true })
    await openNewRoutine()
    expect($routineSheet.get()).toEqual({ mode: 'create', profile: null })

    unmount()
    await act(() => new Promise(resolve => setTimeout(resolve)))

    expect($routineSheet.get()).toEqual({ mode: 'closed' })
  })
})

describe('editing a routine', () => {
  it('opens its sheet from the pencil, keeps the agent fixed, and saves to its owner', async () => {
    api.updateCronJob.mockResolvedValue({ ...failing, name: 'Flights' })
    selectRoutine({ id: failing.id, profile: 'ops' })
    renderPage()
    fireEvent.click(screen.getByRole('button', { name: en.cron.edit }))
    const edit = await screen.findByRole('dialog', { name: copy.editTitle('Flight price monitor') })
    const agent = within(edit).getByLabelText(copy.agent) as HTMLInputElement
    expect(agent.readOnly && agent.getAttribute('aria-disabled')).toBe('true')
    keyboardFocus(agent)
    // The sheet is modal, so everything outside it (the tooltip's portal too) is aria-hidden.
    expect((await screen.findByRole('tooltip', { hidden: true })).textContent).toBe(copy.agentLocked)

    fireEvent.change(within(edit).getByLabelText(new RegExp(`^${copy.name}`)), { target: { value: 'Flights' } })
    await act(async () => fireEvent.click(screen.getByRole('button', { name: copy.saveRoutine })))

    expect(api.updateCronJob).toHaveBeenCalledWith(failing.id, expect.objectContaining({ name: 'Flights' }), {
      profile: 'ops'
    })
    expect(vi.mocked(notify)).toHaveBeenCalledWith(expect.objectContaining({ title: en.cron.updated }))
  })
})

describe('choosing the machine a routine runs on', () => {
  beforeEach(() => {
    // This window shows the Studio machine's routines.
    $apiRequestScope.set({ connectionId: 'studio', profile: 'default' })
    $fleetRoster.set({
      agents: [
        { connectionId: 'studio', connectionKind: 'local', connectionLabel: 'Studio', handle: 'default', profile: 'default' },
        { connectionId: 'cloud', connectionKind: 'url', connectionLabel: 'Cloud box', handle: 'default', profile: 'default' },
        { connectionId: 'away', connectionKind: 'url', connectionLabel: 'Away box', handle: 'default', profile: 'default' }
      ],
      primaryConnectionId: 'studio',
      sources: [
        { connectionId: 'studio', kind: 'local', label: 'Studio', reachable: true },
        { connectionId: 'cloud', kind: 'url', label: 'Cloud box', reachable: true },
        { connectionId: 'away', kind: 'url', label: 'Away box', needsSignIn: true, reachable: true }
      ]
    } as never)
    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [{ authenticated: true, models: ['llama-3'], name: 'Local LLM', slug: 'custom:local-llm' }]
    } as never)
    // The cloud machine has no google-workspace skill and no local-llm provider.
    api.getSkills.mockResolvedValue([{ name: 'web-research' }])
    api.getGlobalModelOptions.mockResolvedValue({
      providers: [{ authenticated: true, models: ['big-model'], name: 'Cloud AI', slug: 'cloud-ai' }]
    })
  })

  afterEach(() => {
    $fleetRoster.set(null)
    $apiRequestScope.set({ connectionId: null, profile: null })
  })

  it('keeps the template catalog and create request on the original machine after a window switch', async () => {
    api.createCronJob.mockResolvedValue(brief)
    renderPage()
    const fields = within(await openNewRoutine())
    await act(async () => $apiRequestScope.set({ connectionId: 'cloud', profile: 'default' }))
    fireEvent.click(fields.getByRole('radio', { name: new RegExp(copy.template) }))
    await fields.findByRole('button', { name: /Workday start reminder/ })
    expect(api.getAutomationBlueprints).toHaveBeenLastCalledWith('default', 'studio')
    fireEvent.click(fields.getByRole('radio', { name: new RegExp(copy.blank) }))
    fireEvent.change(fields.getByLabelText(copy.instruction), { target: { value: 'Stay on Studio' } })
    fireEvent.click(fields.getByRole('combobox', { name: copy.frequency }))
    fireEvent.click(await screen.findByRole('option', { name: copy.frequencies.daily }))
    await act(async () => fireEvent.click(screen.getByRole('button', { name: en.cron.createAction })))
    expect(api.createCronJob).toHaveBeenCalledWith(expect.anything(), { connectionId: 'studio', profile: 'default' })
  })

  it('offers this machine and the signed-in others, and blocks Create until what the chosen one lacks is corrected', async () => {
    api.createCronJob.mockResolvedValue({ ...brief, id: 'job-remote', name: 'Workday start reminder' })
    renderPage()
    const created = await openNewRoutine()
    const runOn = within(created).getByRole('combobox', { name: copy.runOn })
    expect(runOn.textContent).toBe('Studio')

    // Set up on this machine first: a template (with its skill) and this machine's local model.
    fireEvent.click(within(created).getByRole('radio', { name: new RegExp(copy.template) }))
    fireEvent.click(await within(created).findByRole('button', { name: /Workday start reminder/ }))
    fireEvent.click(within(created).getByRole('combobox', { name: copy.model }))
    fireEvent.click(await screen.findByRole('option', { name: 'llama-3' }))

    fireEvent.click(runOn)
    const choices = (await screen.findAllByRole('option')).map((option: HTMLElement) => option.textContent)
    // A machine waiting on a sign-in is not authorized yet, so it is not offered.
    expect(choices).toEqual(['Studio', 'Cloud box'])
    fireEvent.click(screen.getByRole('option', { name: 'Cloud box' }))
    const create = () => screen.getByRole<HTMLButtonElement>('button', { name: en.cron.createAction })

    expect(await within(created).findByText(copy.hostLacksModel('llama-3 (custom:local-llm)', 'Cloud box'))).toBeTruthy()
    expect(within(created).getByText(copy.hostLacksSkills('google-workspace', 'Cloud box'))).toBeTruthy()
    expect(create().disabled).toBe(true)

    // Correct one: still blocked by the other.
    fireEvent.click(within(created).getByRole('button', { name: copy.useDefaultModel }))
    expect(create().disabled).toBe(true)
    fireEvent.click(within(created).getByRole('button', { name: copy.runWithoutSkills }))
    await waitFor(() => expect(create().disabled).toBe(false))

    await act(async () => fireEvent.click(create()))

    expect(api.createCronJob).toHaveBeenCalledWith(
      expect.not.objectContaining({ model: expect.anything(), skills: expect.anything() }),
      { connectionId: 'cloud', profile: 'default' }
    )
    expect(vi.mocked(notify)).toHaveBeenCalledWith(
      expect.objectContaining({ message: expect.stringContaining(copy.createdOn('Cloud box')) })
    )
  })

  it.each(['template first', 'machine first'])('keeps destination fixes local: %s', async order => {
    const roster = $fleetRoster.get()!
    $fleetRoster.set({
      ...roster,
      agents: [...roster.agents, { ...roster.agents[1], connectionId: 'lab', connectionLabel: 'Lab box' }],
      sources: [...roster.sources, { ...roster.sources[1], connectionId: 'lab', label: 'Lab box' }]
    })
    api.getSkills.mockImplementation(async (scope: { connectionId: string }) =>
      scope.connectionId === 'lab' ? [{ name: 'google-workspace' }] : [])
    api.createCronJob.mockResolvedValue(brief)
    renderPage()
    const fields = within(await openNewRoutine())
    const choose = async (name: string) => {
      fireEvent.click(fields.getByRole('combobox', { name: copy.runOn }))
      fireEvent.click(await screen.findByRole('option', { name }))
    }
    if (order === 'machine first') {
      await choose('Cloud box')
    }
    fireEvent.click(fields.getByRole('radio', { name: new RegExp(copy.template) }))
    fireEvent.click(await fields.findByRole('button', { name: /Workday start reminder/ }))
    if (order === 'template first') {
      await choose('Cloud box')
    }
    fireEvent.click(await fields.findByRole('button', { name: copy.runWithoutSkills }))
    await choose('Lab box')
    const create = screen.getByRole<HTMLButtonElement>('button', { name: en.cron.createAction })
    await waitFor(() => expect(create.disabled).toBe(false))
    await act(async () => fireEvent.click(create))
    expect(api.createCronJob).toHaveBeenCalledWith(
      expect.objectContaining({ skills: ['google-workspace'] }), { connectionId: 'lab', profile: 'default' }
    )
  })

  it('does not bind a paused attempt before validation or erase the original model on return', async () => {
    renderPage()
    const created = await openNewRoutine()
    const fields = within(created)
    const picker = fields.getByRole<HTMLButtonElement>('combobox', { name: copy.runOn })
    fireEvent.click(fields.getByRole('radio', { name: new RegExp(copy.blank) }))
    fireEvent.click(screen.getByRole('button', { name: copy.savePaused }))
    expect(picker.disabled).toBe(false)
    expect(api.getPausedCronTarget).not.toHaveBeenCalled()
    fireEvent.click(fields.getByRole('combobox', { name: copy.model }))
    fireEvent.click(await screen.findByRole('option', { name: 'llama-3' }))
    fireEvent.click(picker)
    fireEvent.click(await screen.findByRole('option', { name: 'Cloud box' }))
    fireEvent.click(await fields.findByRole('button', { name: copy.useDefaultModel }))
    fireEvent.click(picker)
    fireEvent.click(await screen.findByRole('option', { name: 'Studio' }))
    api.createCronJob.mockResolvedValue(brief)
    fireEvent.change(fields.getByLabelText(copy.instruction), { target: { value: 'Test locally' } })
    fireEvent.click(fields.getByRole('combobox', { name: copy.frequency }))
    fireEvent.click(await screen.findByRole('option', { name: copy.frequencies.daily }))
    await act(async () => fireEvent.click(screen.getByRole('button', { name: en.cron.createAction })))
    expect(api.createCronJob).toHaveBeenCalledWith(
      expect.objectContaining({ model: 'llama-3', provider: 'custom:local-llm' }),
      expect.objectContaining({ profile: 'default' })
    )
  })

  it('keeps Create blocked when the chosen machine cannot be checked', async () => {
    api.getSkills.mockRejectedValue(new Error('offline'))
    renderPage()
    const created = await openNewRoutine()
    fireEvent.click(within(created).getByRole('combobox', { name: copy.runOn }))
    fireEvent.click(await screen.findByRole('option', { name: 'Cloud box' }))
    fireEvent.click(within(created).getByRole('radio', { name: new RegExp(copy.template) }))
    fireEvent.click(await within(created).findByRole('button', { name: /Workday start reminder/ }))

    expect(api.getAutomationBlueprints).toHaveBeenCalledWith('default', 'cloud')
    expect(await within(created).findByText(copy.hostCheckFailed('Cloud box'))).toBeTruthy()
    expect(screen.getByRole<HTMLButtonElement>('button', { name: en.cron.createAction }).disabled).toBe(true)
  })

  it('copies an existing routine to another machine as one paused routine, retrying the same draft there', async () => {
    const target = { install_id: 'cloud-install', profile: 'default' }
    const cloud = { connectionId: 'cloud', profile: 'default' }
    api.getPausedCronTarget.mockResolvedValue(target)
    api.createPausedCronJob
      .mockRejectedValueOnce(new Error('response lost'))
      .mockResolvedValueOnce({ ...brief, enabled: false, id: 'job-copy', next_run_at: null, state: 'paused' })
    selectRoutine({ id: brief.id, profile: 'default' })
    renderPage()
    fireEvent.click(screen.getByRole('button', { name: en.cron.edit }))
    const edit = await screen.findByRole('dialog', { name: copy.editTitle('Daily brief') })
    fireEvent.click(within(edit).getByRole('combobox', { name: copy.runOn }))
    fireEvent.click(await screen.findByRole('option', { name: 'Cloud box' }))

    expect(within(edit).getByText(copy.copyNote('Cloud box'))).toBeTruthy()
    await act(async () => fireEvent.click(screen.getByRole('button', { name: copy.copyPaused })))
    await waitFor(() => expect(notifyError).toHaveBeenCalled())

    // A lost response keeps the attempt bound to Cloud box: the machine can no longer be switched,
    // and the retry reuses the draft id, so the server cannot arm a second copy.
    expect((within(edit).getByRole('combobox', { name: copy.runOn }) as HTMLButtonElement).disabled).toBe(true)
    await act(async () => fireEvent.click(screen.getByRole('button', { name: copy.copyPaused })))
    await waitFor(() => expect(api.createPausedCronJob).toHaveBeenCalledTimes(2))

    const [[firstId, body, scope, expected], [retryId]] = api.createPausedCronJob.mock.calls
    expect(retryId).toBe(firstId)
    expect(body).toEqual(expect.objectContaining({ prompt: 'Brief me', schedule: '0 7 * * *' }))
    expect(scope).toEqual(cloud)
    expect(expected).toEqual(target)
    expect(api.getPausedCronTarget).toHaveBeenCalledWith(firstId, cloud)
    expect(api.updateCronJob).not.toHaveBeenCalled()
    expect(api.createCronJob).not.toHaveBeenCalled()
    expect(api.pauseCronJob).not.toHaveBeenCalled()
  })

  it.each([{ script: 'collect.py' }, { monitor_script: 'watch.py' }, { monitor_url: 'https://example.test' }])(
    'keeps machine-specific routines on their host: %o',
    async fields => {
      const scripted = { ...brief, ...fields } as CronJob
      setCronJobs([scripted])
      api.getCronJobs.mockResolvedValue([scripted])
      selectRoutine({ id: brief.id, profile: 'default' })
      renderPage()
      fireEvent.click(screen.getByRole('button', { name: en.cron.edit }))
      const edit = await screen.findByRole('dialog', { name: copy.editTitle('Daily brief') })

      expect(within(edit).queryByRole('combobox', { name: copy.runOn })).toBeNull()
      expect(within(edit).getByText(copy.scriptStaysHere('Studio'))).toBeTruthy()
    }
  )
})

describe('deleting a routine', () => {
  async function confirmDelete(name: string) {
    fireEvent.click(screen.getByRole('button', { name: en.cron.edit }))
    const edit = await screen.findByRole('dialog', { name: copy.editTitle(name) })
    fireEvent.click(within(edit).getByRole('button', { name: copy.deleteRoutine }))

    return edit
  }

  it('asks in the footer first, and Keep it changes nothing', async () => {
    selectRoutine({ id: brief.id, profile: 'default' })
    renderPage()
    const edit = await confirmDelete('Daily brief')

    expect(within(edit).getByText(copy.deleteConfirm)).toBeTruthy()
    expect(within(edit).getByText(copy.deleteConfirmHint)).toBeTruthy()
    expect(edit.ownerDocument.activeElement).toBe(within(edit).getByRole('button', { name: copy.keepIt }))
    fireEvent.click(within(edit).getByRole('button', { name: copy.keepIt }))
    expect(within(edit).getByRole('button', { name: copy.deleteRoutine })).toBeTruthy()
    expect(api.pauseCronJob).not.toHaveBeenCalled()
  })

  it('holds it paused and out of the list, lands on the next routine, and Undo brings it back as it was', async () => {
    setCronJobs([brief, review, paused])
    api.getCronJobs.mockResolvedValue([brief, review, paused])
    selectRoutine({ id: brief.id, profile: 'default' })
    renderPage()
    const edit = await confirmDelete('Daily brief')
    await act(async () => fireEvent.click(within(edit).getByRole('button', { name: copy.actions.delete })))

    // Every hold call reaches the routine's owner: its agent, on this window's machine.
    expect(api.pauseCronJob).toHaveBeenCalledWith(brief.id, { connectionId: null, profile: 'default' })
    expect(api.deleteCronJob).not.toHaveBeenCalled()
    expect(heading().textContent).toContain('Weekly review')
    expect(screen.getByText(copy.deleted('Daily brief'))).toBeTruthy()
    await act(async () => fireEvent.click(screen.getByRole('button', { name: copy.actions.undo })))

    expect(api.resumeCronJob).toHaveBeenCalledWith(brief.id, { connectionId: null, profile: 'default' })
    expect(api.deleteCronJob).not.toHaveBeenCalled()
    expect(heading().textContent).toContain('Daily brief')
    expect(screen.queryByText(copy.deleted('Daily brief'))).toBeNull()
  })

  it('makes it final when the banner is dismissed, or the page left', async () => {
    selectRoutine({ id: paused.id, profile: 'default' })
    const { unmount } = renderPage()
    let edit = await confirmDelete('Candidate follow-ups')
    await act(async () => fireEvent.click(within(edit).getByRole('button', { name: copy.actions.delete })))

    // It was already paused: nothing to pause, and nothing to resume later.
    expect(api.pauseCronJob).not.toHaveBeenCalled()
    await act(async () => fireEvent.click(screen.getByRole('button', { name: en.common.close })))
    expect(api.deleteCronJob).toHaveBeenCalledWith(paused.id, { connectionId: null, profile: 'default' })

    selectRoutine({ id: brief.id, profile: 'default' })
    edit = await confirmDelete('Daily brief')
    await act(async () => fireEvent.click(within(edit).getByRole('button', { name: copy.actions.delete })))
    await act(async () => unmount())

    expect(api.deleteCronJob).toHaveBeenLastCalledWith(brief.id, { connectionId: null, profile: 'default' })
  })
})

describe('an agent’s routines for its chats', () => {
  it('groups the snapshot’s routines by agent in the page’s order, and says nothing without a scope', () => {
    const byAgent = routinesByAgent([failing, brief, { ...failing, id: 'x', name: 'Alpha' }], '\u0000all')

    expect(byAgent.get(agentSidebarKey({ connectionId: null, profile: 'default' }))?.map(job => job.id)).toEqual([
      brief.id
    ])
    expect(byAgent.get(agentSidebarKey({ connectionId: null, profile: 'ops' }))?.map(job => job.id)).toEqual([
      'x',
      'job-flights'
    ])
    expect(routinesByAgent([brief], '').size).toBe(0)
  })
})

describe('the rail’s Routines destination', () => {
  function renderRail() {
    return render(
      <MemoryRouter>
        <SimplifiedGlobalNav onNavigate={vi.fn()} />
      </MemoryRouter>
    )
  }

  it('carries a failure dot while a routine needs attention, and nothing when all is well', () => {
    $cronJobs.set([brief, failing])
    const { container, unmount } = renderRail()
    const button = screen.getByRole('button', { name: en.cron.title })

    expect(container.querySelector('[data-slot="rail-alert"]')).toBeTruthy()
    expect(button.getAttribute('aria-description')).toBe(copy.railAttention(1))
    unmount()

    $cronJobs.set([brief, paused])
    const quiet = renderRail()

    expect(quiet.container.querySelector('[data-slot="rail-alert"]')).toBeNull()
  })
})

it('keeps the sheet closed until something opens it', () => {
  expect($routineSheet.get()).toEqual({ mode: 'closed' })
})
