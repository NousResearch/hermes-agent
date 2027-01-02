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
import { queryClient } from '@/lib/query-client'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $hermesQuestions } from '@/store/ask-hermes'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $cronJobs, setCronFocusJobId, setCronJobs } from '@/store/cron'
import { bindDesktopMetrics, captureDesktopMetricsGate, resetDesktopMetricsForTests } from '@/store/desktop-metrics'
import {
  immediateMetricsLocks,
  setMetricsGate,
  settleMetrics,
  storedMetricsRecords
} from '@/store/desktop-metrics-test-locks'
import { $dismissedRoutineRuns } from '@/store/dismissed-routine-runs'
import { registerGatewayReconnect } from '@/store/gateway-reconnect'
import { setInterfaceMode } from '@/store/interface-mode'
import { notify, notifyError } from '@/store/notifications'
import { $desktopOnboarding } from '@/store/onboarding'
import { $profiles } from '@/store/profile'
import { $gatewayState } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { deferred } from '@/test/deferred'

import { SimplifiedGlobalNav } from '../chat/sidebar/simplified-global-nav'
import { refreshCronJobs } from '../cron/cron-actions'

import { $heldRoutine } from './routine-held-delete'
import { RUNS_BATCH } from './routine-runs'
import { routinesByAgent } from './routines-by-agent'
import { routinesCopy } from './routines-copy'
import { RoutinesPage } from './routines-page'
import { $routineSelection, $routineSheet, closeRoutineSheet, openRoutineSheet, refOf, selectRoutine } from './routines-store'

const api = vi.hoisted(() => ({
  createCronJob: vi.fn(),
  createPausedCronJob: vi.fn(),
  deleteCronJob: vi.fn(),
  getAutomationBlueprints: vi.fn(),
  getCronJobRuns: vi.fn(),
  getCronJobs: vi.fn(),
  getOwnerCronDeliveryTargets: vi.fn(),
  getOwnerCronJobs: vi.fn(),
  getPausedCronTarget: vi.fn(),
  pauseCronJob: vi.fn(),
  resumeCronJob: vi.fn(),
  triggerCronJob: vi.fn(),
  updateCronJob: vi.fn()
}))

vi.mock('@/hermes', async importOriginal => ({ ...(await importOriginal<typeof HermesApi>()), ...api }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('@/lib/model-options', () => ({ requestModelOptions: vi.fn(async () => ({ providers: [] })) }))

const copy = routinesCopy('en')

/** The scope of a job this window's own list named `profile`'s. */
const listedBy = (profile: string) => ({ listed: true, profile, routeProfile: null })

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

/** Run now, waited out until the trigger, the list refresh and any toast are through. */
async function runNowAndSettle() {
  const refreshes = api.getCronJobs.mock.calls.length

  fireEvent.click(screen.getByRole('button', { name: copy.actions.runNow }))
  await waitFor(() => expect(api.getCronJobs.mock.calls.length).toBeGreaterThan(refreshes))
  await act(() => new Promise(resolve => setTimeout(resolve, 0)))
}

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
  $dismissedRoutineRuns.set({})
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
  api.getOwnerCronJobs.mockResolvedValue([brief, review, paused])
})

afterEach(() => {
  cleanup()
  queryClient.clear()
  closeRoutineSheet()
  selectRoutine(null)
  $heldRoutine.set(null)
  setCronFocusJobId(null)
  $hermesQuestions.set([])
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
    $apiRequestScope.set({ connectionId: null, profile: null })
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

    fireEvent.click(screen.getByRole('button', { name: /^Flight price monitor/ }))
    expect(heading().textContent).toContain('Flight price monitor')
    fireEvent.click(screen.getByRole('button', { name: en.cron.title }))
    expect(heading().textContent).toContain(en.cron.title)
  })

  it.each([true, false])('only suggests a stopped local ticker for local overdue jobs (external: %s)', external => {
    setCronJobs([{ ...brief, external_scheduler: external, next_run_at: '2020-01-01T07:00:00Z' }])
    renderPage()
    fireEvent.click(screen.getByRole('button', { name: /Daily brief/ }))
    expect(screen.queryAllByText(copy.banner.overdueHint)).toHaveLength(external ? 0 : 1)
    expect(screen.queryAllByText(copy.externalSchedulerHint)).toHaveLength(external ? 1 : 0)
  })

  it('groups a routine configured for an external scheduler apart, with no warning, and explains it in detail', () => {
    setCronJobs([review, { ...brief, external_scheduler: true }])
    renderPage()

    const section = screen.getByRole('heading', { level: 2, name: copy.groups.external }).closest('section')
    expect(section?.textContent).toContain('Daily brief')
    expect(section?.textContent).not.toContain('Weekly review')
    expect(screen.queryByRole('heading', { level: 2, name: copy.groups.attention })).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: /Daily brief/ }))
    expect(screen.getByText(copy.externalSchedulerHint)).toBeTruthy()
    expect(screen.queryByRole('status')).toBeNull()
  })

  it.each([
    ['keeps the external scheduler line on a failed routine with a next run', failing.next_run_at, 1],
    ['drops it when a failed routine has no next run', null, 0]
  ])('%s', (_name, next_run_at, lines) => {
    setCronJobs([{ ...failing, external_scheduler: true, next_run_at }])
    renderPage()
    fireEvent.click(screen.getByRole('button', { name: /^Flight price monitor/ }))

    expect(screen.queryAllByText(copy.externalSchedulerHint)).toHaveLength(lines)
    expect(screen.queryByText(/will try again/i)).toBeNull()
  })

  it('opens the routine a link picked, and lands on the list when Routines is visited again later', async () => {
    // A link selects its routine before navigating; React's development remount check keeps it.
    selectRoutine(refOf({ id: brief.id, profile: 'default' }))
    const { unmount } = renderPage('/cron', { strict: true })
    expect(heading().textContent).toContain('Daily brief')
    unmount()
    await act(() => new Promise(resolve => setTimeout(resolve)))

    renderPage()

    expect(heading().textContent).toContain(en.cron.title)
    expect(screen.getByRole('heading', { level: 2, name: copy.groups.scheduled })).toBeTruthy()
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
    selectRoutine(refOf({ id: brief.id, profile: 'default' }))
    const { unmount } = renderPage()

    expect(screen.getByRole('button', { name: copy.actions.runNow })).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: en.cron.pause }))
    await waitFor(() => expect(api.pauseCronJob).toHaveBeenCalledWith(brief.id, listedBy('default')))
    unmount()

    selectRoutine(refOf({ id: paused.id, profile: 'default' }))
    renderPage()

    expect(screen.getByRole('button', { name: copy.actions.runRoutine })).toBeTruthy()
    expect(screen.queryByRole('button', { name: en.cron.pause })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: en.cron.resume }))
    await waitFor(() => expect(api.resumeCronJob).toHaveBeenCalledWith(paused.id, listedBy('default')))
  })

  it('replaces a finished routine’s cadence with its run count and last run in the list and detail', async () => {
    const done: CronJob = {
      ...review,
      enabled: false,
      last_run_at: '2025-12-26T14:00:00',
      next_run_at: null,
      repeat: { completed: 4, times: 4 },
      schedule: { expr: '0 14 * * 5', kind: 'cron' },
      state: 'completed'
    }
    const legacy = { ...done, id: 'legacy', name: 'Legacy report', repeat: { times: 4 } }
    setCronJobs([])
    api.getCronJobs.mockResolvedValueOnce([done, legacy])
    renderPage()

    const row = await screen.findByRole('button', { name: /Weekly review/ })
    expect(row.textContent).not.toContain('Every Friday')
    expect(row.textContent).toMatch(/4 of 4 runs.*Dec 26/)
    expect(screen.getByRole('button', { name: /Legacy report/ }).textContent).toContain('Run limit 4')
    fireEvent.click(row)

    const summary = screen.getByRole('region', { name: 'Weekly review' })
    expect(summary.textContent).not.toContain('Every Friday')
    expect(within(summary).getByText('4 of 4 runs')).toBeTruthy()
    expect(within(summary).getAllByText(/Dec 26/)).toHaveLength(1)
    expect(within(summary).getByText(copy.notScheduled)).toBeTruthy()
  })

  it('keeps the cadence and shows runs left only for an active limited recurring routine', async () => {
    const limited = { ...brief, repeat: { completed: 2, times: 4 } }
    const disabled = { ...limited, enabled: false, id: 'disabled', name: 'Disabled brief' }
    const unlimited = { ...review, repeat: { completed: 2, times: null } }
    const once: CronJob = {
      ...brief,
      id: 'once',
      name: 'Launch reminder',
      repeat: { completed: 0, times: 1 },
      schedule: { kind: 'once', run_at: '2099-01-01T07:00:00' }
    }
    setCronJobs([])
    api.getCronJobs.mockResolvedValueOnce([
      limited,
      unlimited,
      once,
      { ...paused, repeat: limited.repeat },
      disabled,
      { ...disabled, id: 'error', name: 'Failed brief', next_run_at: null, state: 'error' },
      { ...limited, id: 'held', name: 'Held brief', paused_at: '2026-12-25T14:00:00Z' }
    ])
    renderPage()

    const row = await screen.findByRole('button', { name: /Daily brief/ })
    expect(row.textContent).toMatch(/Every day.*2 runs left/)
    expect(screen.getByRole('button', { name: /runs? left/ })).toBe(row)
    expect(screen.getByRole('button', { name: /Launch reminder/ }).textContent).toContain('Jan 1, 2099')
    fireEvent.click(row)

    const summary = screen.getByRole('region', { name: 'Daily brief' })
    expect(within(summary).getByText(/Every day.*2 runs left/)).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: en.cron.title }))
    fireEvent.click(screen.getByRole('button', { name: /Disabled brief/ }))
    const off = screen.getByRole('region', { name: 'Disabled brief' })
    expect(within(off).getByText(/Every day/).textContent).not.toContain('runs left')
  })

  it('offers neither Pause nor Resume on a routine that has finished its runs', () => {
    const finished = { ...brief, enabled: false, id: 'job-done', name: 'One-off report', state: 'completed' } as CronJob
    setCronJobs([brief, finished])
    selectRoutine(refOf({ id: finished.id, profile: 'default' }))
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
    selectRoutine(refOf({ id: 'job-failed', profile: 'default' }))
    const view = renderPage()
    expect(screen.queryByRole('button', { name: en.cron.pause })).toBeNull()
    view.unmount()

    selectRoutine(refOf({ id: 'job-stuck', profile: 'default' }))
    renderPage()
    expect(screen.getByRole('button', { name: en.cron.pause })).toBeTruthy()
  })

  it('explains each header action in a tooltip that keyboard focus opens too', async () => {
    selectRoutine(refOf({ id: brief.id, profile: 'default' }))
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
    selectRoutine(refOf({ id: failing.id, profile: 'ops' }))
    renderPage()

    expect(screen.getByText(copy.banner.failed.yesterday(''))).toBeTruthy()
    expect(screen.getByText(/^The request timed out\./)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: copy.actions.retry }))
    await waitFor(() => expect(api.triggerCronJob).toHaveBeenCalledWith(failing.id, listedBy('ops')))
  })

  it.each([
    ['says nothing more once Stop already cancelled the run', { last_run_at: 'now', last_status: 'cancelled' }, false],
    ['confirms a run that finished', { last_run_at: 'now', last_status: 'ok' }, true],
    ['confirms a run with no outcome yet, though the one before it was stopped', {}, true]
  ])('%s after Run now', async (_name, outcome, confirmed) => {
    const before = { ...brief, last_run_at: 'before', last_status: 'cancelled' } as CronJob

    // The list never learns the outcome, as when another refresh overtakes this one.
    $cronJobs.set([before, failing, paused])
    api.getCronJobs.mockResolvedValue([before, failing, paused])
    api.triggerCronJob.mockResolvedValue({ ...before, ...outcome })
    selectRoutine(refOf({ id: brief.id, profile: 'default' }))
    renderPage()
    await runNowAndSettle()

    expect(vi.mocked(notify).mock.calls.some(([toast]) => toast.title === en.cron.triggered)).toBe(confirmed)
  })

  it('shows what the routine does beside when it runs and where results go', async () => {
    selectRoutine(refOf({ id: brief.id, profile: 'default' }))
    renderPage()
    const summary = screen.getByRole('region', { name: 'Daily brief' })

    expect(within(summary).getByText('Brief me')).toBeTruthy()
    expect(within(summary).getByText(copy.frequency)).toBeTruthy()
    expect(within(summary).getByText(copy.lastRan)).toBeTruthy()
    expect(within(summary).getByText(copy.notRunYet)).toBeTruthy()
    expect(within(summary).getByText(copy.keptInRuns)).toBeTruthy()
  })

  it('keeps the status chip beside the H1, out of the heading’s own name', () => {
    selectRoutine(refOf({ id: brief.id, profile: 'default' }))
    renderPage()

    // PageHeader's badge (DESIGN.md §Page header): the chip shares the H1's row, never its name.
    const name = heading().parentElement as HTMLElement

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
    selectRoutine(refOf({ id: brief.id, profile: 'default' }))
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

  it('loads the next batch as the end of the history scrolls into view', async () => {
    api.getCronJobRuns.mockImplementation(async (_id: string, limit: number) =>
      Array.from({ length: limit }, (_, index) => run(`cron_job-brief_${index}`, { started_at: 1_700_000_000 - index }))
    )
    selectRoutine(refOf({ id: brief.id, profile: 'default' }))
    renderPage()
    await screen.findByRole('table')

    expect(api.getCronJobRuns).toHaveBeenLastCalledWith(brief.id, RUNS_BATCH, listedBy('default'))
    act(() => reachEnd())
    await waitFor(() =>
      expect(api.getCronJobRuns).toHaveBeenLastCalledWith(brief.id, 2 * RUNS_BATCH, listedBy('default'))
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

  it('shows the model, missed runs, run limit and remember options without a fold', async () => {
    renderPage()
    const created = await openNewRoutine()

    fireEvent.click(within(created).getByRole('radio', { name: new RegExp(copy.blank) }))

    expect(within(created).getByText(copy.model)).toBeTruthy()
    expect(within(created).getByText(copy.runLimit)).toBeTruthy()
    expect(within(created).getByText(copy.rememberLastRun)).toBeTruthy()
    expect(created.querySelector('details')).toBeNull()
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
    expect($routineSelection.get()).toEqual(refOf({ id: 'job-new', profile: 'default' }))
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
    const selection = refOf({ id: failing.id, profile: 'ops' })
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
    expect($routineSelection.get()).toEqual(refOf({ id: 'job-staged', profile: target.profile }))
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
    const selection = refOf({ id: failing.id, profile: 'ops' })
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
    selectRoutine(refOf({ id: failing.id, profile: 'ops' }))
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

    expect(api.updateCronJob).toHaveBeenCalledWith(failing.id, expect.objectContaining({ name: 'Flights' }), listedBy('ops'))
    expect(vi.mocked(notify)).toHaveBeenCalledWith(expect.objectContaining({ title: en.cron.updated }))
  })
})

describe('asking the agent to edit a routine', () => {
  it('opens a chat with that routine’s own agent, its draft naming that job and unsent', async () => {
    // Two agents each have a routine with the same name: the one open on the stage is the one asked about.
    const twin = { ...failing, id: 'job-twin', profile: 'default' } as CronJob
    setCronJobs([twin, failing])
    api.getCronJobs.mockResolvedValue([twin, failing])
    selectRoutine(refOf({ id: failing.id, profile: 'ops' }))
    renderPage()

    fireEvent.click(screen.getByRole('button', { name: 'Ask agent to edit' }))

    // One new chat with the routine's agent, the words in its message box and nothing sent.
    expect($hermesQuestions.get()).toEqual([
      {
        owner: { connectionId: null, profile: 'ops' },
        text: copy.editInChatPrompt('Flight price monitor', failing.id),
        unsent: true
      }
    ])
    expect(api.updateCronJob).not.toHaveBeenCalled()
  })
})

describe('asking for a routine in words', () => {
  it('sends what was typed to the agent in use on Enter, and keeps it while nobody can answer', async () => {
    const words = 'every weekday at 8, send me a summary of my unread mail'
    renderPage()
    const field = await screen.findByRole<HTMLTextAreaElement>('textbox', { name: 'Describe a routine' })
    fireEvent.change(field, { target: { value: words } })

    $gatewayState.set('closed')
    await waitFor(() => expect(screen.getByRole('status').textContent).toContain('is not connected'))
    fireEvent.keyDown(field, { key: 'Enter' })
    $gatewayState.set('open')
    $desktopOnboarding.set({ ...$desktopOnboarding.get(), configured: false })
    await waitFor(() => expect(screen.getByRole('button', { name: 'Connect a model' })).toBeTruthy())
    fireEvent.keyDown(field, { key: 'Enter' })
    expect([$hermesQuestions.get(), field.value]).toEqual([[], words])

    act(() => $desktopOnboarding.set({ ...$desktopOnboarding.get(), configured: true }))
    fireEvent.keyDown(field, { isComposing: true, key: 'Enter' })
    expect($hermesQuestions.get()).toEqual([])
    fireEvent.keyDown(field, { key: 'Enter' })
    expect($hermesQuestions.get()).toEqual([
      { owner: expect.objectContaining({ profile: 'default' }), text: `Set up a routine: ${words}` }
    ])
    expect(field.value).toBe('')
    expect(api.createCronJob).not.toHaveBeenCalled()
  })
})

describe('sending a routine to the Inbox', () => {
  const sweep = { ...brief, deliver: 'local', id: 'job-sweep', name: 'Disk sweep', no_agent: true, prompt: '', script: 'sweep.sh' } as CronJob

  beforeEach(() => {
    api.getOwnerCronDeliveryTargets.mockResolvedValue([
      { home_env_var: null, home_target_set: true, id: 'local', name: 'Local (save only)' },
      { home_env_var: null, home_target_set: true, id: 'inbox', name: 'Inbox' },
      { home_env_var: null, home_target_set: true, id: 'bot-chat:default', name: 'Bot Chat (default)' }
    ])
  })

  async function editSheet(job: CronJob) {
    setCronJobs([job])
    api.getCronJobs.mockResolvedValue([job])
    selectRoutine(refOf({ id: job.id, profile: 'default' }))
    renderPage()
    fireEvent.click(screen.getByRole('button', { name: en.cron.edit }))

    return screen.findByRole('dialog', { name: copy.editTitle(job.name as string) })
  }

  it('offers the Inbox to an agent routine and saves it', async () => {
    api.updateCronJob.mockResolvedValue({ ...brief, deliver: 'inbox' })
    const edit = await editSheet(brief)
    fireEvent.click(await within(edit).findByRole('checkbox', { name: 'Inbox' }))
    await act(async () => fireEvent.click(screen.getByRole('button', { name: copy.saveRoutine })))

    expect(api.updateCronJob).toHaveBeenCalledWith(brief.id, expect.objectContaining({ deliver: 'inbox' }), listedBy('default'))
  })

  it('still says no channel is connected when the Inbox is the only place besides the agent’s chat', async () => {
    const edit = await editSheet(brief)
    await within(edit).findByRole('checkbox', { name: 'Inbox' })

    expect(within(edit).getByText(copy.noChannels)).toBeTruthy()
  })

  it('keeps a saved Inbox route ticked through an unrelated edit when an older gateway does not list it', async () => {
    api.getOwnerCronDeliveryTargets.mockResolvedValue([
      { home_env_var: null, home_target_set: true, id: 'local', name: 'Local (save only)' },
      { home_env_var: null, home_target_set: true, id: 'telegram', name: 'Telegram' }
    ])
    api.updateCronJob.mockResolvedValue(brief)
    const edit = await editSheet({ ...brief, deliver: 'inbox,telegram' })
    await within(edit).findByRole('checkbox', { name: 'Telegram' })
    expect(within(edit).getByRole('checkbox', { name: 'Inbox' }).getAttribute('aria-checked')).toBe('true')

    fireEvent.change(within(edit).getByLabelText(new RegExp(`^${copy.name}`)), { target: { value: 'Digest' } })
    await act(async () => fireEvent.click(screen.getByRole('button', { name: copy.saveRoutine })))

    expect(api.updateCronJob).toHaveBeenCalledWith(
      brief.id,
      expect.objectContaining({ deliver: 'inbox,telegram', name: 'Digest' }),
      listedBy('default')
    )
  })

  it('does not offer the Inbox to a script-only routine', async () => {
    const edit = await editSheet(sweep)
    // The sheet lists its targets once they load; the agent's own chat is always one of them.
    await waitFor(() => expect(within(edit).getAllByRole('checkbox').length).toBeGreaterThan(0))

    expect(within(edit).queryByRole('checkbox', { name: 'Inbox' })).toBeNull()
  })
})

describe('deleting a routine', () => {
  async function confirmDelete(name: string) {
    fireEvent.click(screen.getByRole('button', { name: en.cron.edit }))
    const edit = await screen.findByRole('dialog', { name: copy.editTitle(name) })
    fireEvent.click(within(edit).getByRole('button', { name: copy.deleteRoutine }))

    return edit
  }

  it('asks in the footer first, and Keep it changes nothing', async () => {
    selectRoutine(refOf({ id: brief.id, profile: 'default' }))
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
    selectRoutine(refOf({ id: brief.id, profile: 'default' }))
    renderPage()
    const edit = await confirmDelete('Daily brief')
    await act(async () => fireEvent.click(within(edit).getByRole('button', { name: copy.actions.delete })))

    // Every hold call reaches the routine's owner: its agent, on this window's machine.
    expect(api.pauseCronJob).toHaveBeenCalledWith(brief.id, { connectionId: null, ...listedBy('default') })
    expect(api.deleteCronJob).not.toHaveBeenCalled()
    expect(heading().textContent).toContain('Weekly review')
    expect(screen.getByText(copy.deleted('Daily brief'))).toBeTruthy()
    await act(async () => fireEvent.click(screen.getByRole('button', { name: copy.actions.undo })))

    expect(api.resumeCronJob).toHaveBeenCalledWith(brief.id, { connectionId: null, ...listedBy('default') })
    expect(api.deleteCronJob).not.toHaveBeenCalled()
    expect(heading().textContent).toContain('Daily brief')
    expect(screen.queryByText(copy.deleted('Daily brief'))).toBeNull()
  })

  it('makes it final when the banner is dismissed, or the page left', async () => {
    selectRoutine(refOf({ id: paused.id, profile: 'default' }))
    const { unmount } = renderPage()
    let edit = await confirmDelete('Candidate follow-ups')
    await act(async () => fireEvent.click(within(edit).getByRole('button', { name: copy.actions.delete })))

    // It was already paused: nothing to pause, and nothing to resume later.
    expect(api.pauseCronJob).not.toHaveBeenCalled()
    await act(async () => fireEvent.click(screen.getByRole('button', { name: en.common.close })))
    expect(api.deleteCronJob).toHaveBeenCalledWith(paused.id, { connectionId: null, ...listedBy('default') })

    selectRoutine(refOf({ id: brief.id, profile: 'default' }))
    edit = await confirmDelete('Daily brief')
    await act(async () => fireEvent.click(within(edit).getByRole('button', { name: copy.actions.delete })))
    await act(async () => unmount())

    expect(api.deleteCronJob).toHaveBeenLastCalledWith(brief.id, { connectionId: null, ...listedBy('default') })
  })
})

describe('dismissing a failure', () => {
  const inAttention = () =>
    screen.queryByRole('heading', { level: 2, name: copy.groups.attention })?.closest('section')?.textContent ?? ''

  const dismiss = (name: string) =>
    fireEvent.click(screen.getByRole('button', { name: `${copy.actions.dismiss}: ${name}` }))

  it('takes that run out of Needs attention only, keeps the routine listed, and brings back the next failure', () => {
    const other = { ...failing, id: 'job-mail', latest_execution: { id: 'm1', status: 'failed' }, name: 'Mail sweep' }
    setCronJobs([failing, other])
    renderPage()
    dismiss('Flight price monitor')

    expect(inAttention()).toContain('Mail sweep')
    expect(inAttention()).not.toContain('Flight price monitor')
    expect(screen.getByRole('heading', { level: 2, name: copy.groups.scheduled }).closest('section')?.textContent).toContain(
      'Flight price monitor'
    )

    // The dismissed routine opens without its banner; nothing was written to the backend.
    fireEvent.click(screen.getByRole('button', { name: /^Flight price monitor/ }))
    expect(screen.queryByRole('button', { name: copy.actions.retry })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: en.cron.title }))
    const writes = [api.updateCronJob, api.pauseCronJob, api.resumeCronJob, api.triggerCronJob, api.deleteCronJob]
    expect(writes.flatMap(call => call.mock.calls)).toEqual([])

    act(() => setCronJobs([{ ...failing, latest_execution: { id: 'e2', status: 'failed' } }, other]))
    expect(inAttention()).toContain('Flight price monitor')
  })

  it('dismisses from the banner too, and offers nothing to dismiss on an overdue routine', () => {
    setCronJobs([failing, { ...brief, next_run_at: '2020-01-01T07:00:00Z' }])
    renderPage()
    expect(screen.queryByRole('button', { name: `${copy.actions.dismiss}: Daily brief` })).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: /^Flight price monitor/ }))
    fireEvent.click(screen.getByRole('button', { name: copy.actions.dismiss }))
    expect(screen.queryByRole('button', { name: copy.actions.retry })).toBeNull()
  })

  it('clears an undismissed failure by itself when a refresh of the open page reads a later success', async () => {
    api.getCronJobs.mockResolvedValue([failing])
    setCronJobs([failing])
    renderPage()
    await waitFor(() => expect(inAttention()).toContain('Flight price monitor'))

    const ok = { ...failing, failure_streak: 0, last_error: null, latest_execution: { id: 'e2', status: 'completed' } }
    api.getCronJobs.mockResolvedValue([ok])
    await act(async () => void (await refreshCronJobs('all')))

    expect(inAttention()).toBe('')
    expect($dismissedRoutineRuns.get()).toEqual({})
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
