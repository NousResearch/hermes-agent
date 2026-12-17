// @vitest-environment jsdom
import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import type { CronJob, SessionInfo } from '@/hermes'
import { en } from '@/i18n/en'
import { queryClient } from '@/lib/query-client'
import { $cronFocusJobId, $cronJobs, $cronJobsFailedScope, beginCronJobsRequest, setCronFocusJobId, setCronJobs } from '@/store/cron'
import { $cronChangeTick, notifyCronChanged, setChangeEventsAvailable } from '@/store/live-sync'
import { $shellChoice } from '@/store/shell-variant'

import { routinesCopy } from '../routines/routines-copy'

import { CronView } from './index'

const getCronJobRuns = vi.fn()
const getCronJobs = vi.fn()
const triggerCronJob = vi.fn()

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getCronJobRuns: (jobId: string) => getCronJobRuns(jobId),
  getCronJobs: (profile?: string) => getCronJobs(profile),
  triggerCronJob: (jobId: string) => triggerCronJob(jobId)
}))

vi.mock('@/store/notifications', () => ({
  notify: vi.fn(),
  notifyError: vi.fn()
}))

// No runs yet: the queued trigger row must carry the Run History section on
// its own, which is exactly the gap the issue reports (#70826).
const job: CronJob = {
  deliver: 'local',
  enabled: true,
  id: 'job-1',
  name: 'Status report',
  next_run_at: '2026-10-06T12:00:00Z',
  prompt: 'Prepare a status report',
  schedule: { expr: '*/5 * * * *', kind: 'cron' },
  schedule_display: 'Every 5 minutes',
  state: 'scheduled'
} as CronJob

const queuedRow = () => window.document.querySelector('[data-slot="cron-run-pending"]')

async function renderCron() {
  let result!: ReturnType<typeof render>

  await act(async () => {
    result = render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter>
          <CronView onClose={vi.fn()} />
        </MemoryRouter>
      </QueryClientProvider>
    )
  })

  return result
}

async function renderLoadedCron() {
  const result = await renderCron()

  await screen.findByText('No runs yet')

  return result
}

beforeAll(() => {
  HTMLElement.prototype.scrollIntoView ??= () => undefined
  vi.stubGlobal('CSS', { escape: (value: string) => value })
})

beforeEach(() => {
  // CronView's own behaviour is classic's; the redesign renders the Routines page (src/app/routines).
  $shellChoice.set(false)
  setCronJobs([job])
  setCronFocusJobId(null)
  setChangeEventsAvailable(false)
  getCronJobs.mockResolvedValue([job])
  getCronJobRuns.mockResolvedValue([])
  triggerCronJob.mockResolvedValue(job)
})

afterEach(() => {
  vi.clearAllTimers()
  vi.useRealTimers()
  cleanup()
  queryClient.clear()
  setCronJobs([])
  setCronFocusJobId(null)
  setChangeEventsAvailable(false)
  $cronChangeTick.set(0)
  vi.clearAllMocks()
  $shellChoice.set(null)
})

it('returns keyboard focus to New routine after closing the redesign’s routine sheet with Esc', async () => {
  $shellChoice.set(true)
  await renderCron()
  await screen.findAllByText('Status report')
  const opener = screen.getAllByRole('button', { name: en.cron.newCron })[0]
  opener.focus()
  fireEvent.click(opener)
  await screen.findByText(routinesCopy('en').createTitle)
  fireEvent.keyDown(window.document.activeElement!, { key: 'Escape' })
  await waitFor(() => expect(window.document.activeElement).toBe(opener))
})

describe('CronView first load', () => {
  // A profile with no jobs, opened after any earlier cron.changed event: the
  // run-stop hook refreshes on mount and supersedes the overlay's own request.
  const loader = () => screen.queryByRole('status', { name: 'Loading cron jobs...' })

  beforeEach(() => {
    setCronJobs([])
    notifyCronChanged()
  })

  it('shows the empty state when the superseding request publishes the list', async () => {
    getCronJobs.mockResolvedValue([])

    await renderCron()

    await screen.findByText('No scheduled jobs yet')
    expect(loader()).toBeNull()
  })

  it('shows a retryable failure when the superseding request fails', async () => {
    getCronJobs.mockRejectedValue(new Error('backend unavailable'))

    await renderCron()

    await screen.findByText('Failed to load cron jobs')
    expect(loader()).toBeNull()
    expect(screen.queryByText('No scheduled jobs yet')).toBeNull()

    getCronJobs.mockResolvedValue([])
    await act(async () => {
      screen.getByRole('button', { name: 'Retry' }).click()
    })

    await screen.findByText('No scheduled jobs yet')
  })

  it('keeps the loaded empty state when a later background refresh fails', async () => {
    getCronJobs.mockResolvedValue([])

    await renderCron()

    await screen.findByText('No scheduled jobs yet')
    expect(screen.getByRole('button', { name: 'New cron' })).toBeTruthy()

    getCronJobs.mockRejectedValue(new Error('transient refresh failure'))
    await act(async () => {
      notifyCronChanged()
    })

    await waitFor(() => expect($cronJobsFailedScope.get()).not.toBe(''))
    expect(screen.getByText('No scheduled jobs yet')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'New cron' })).toBeTruthy()
    expect(screen.queryByText('Failed to load cron jobs')).toBeNull()
  })
})

describe('CronView queued trigger feedback (#70826)', () => {
  it('paints the queued run row immediately and settles it when the run appears', async () => {
    const { container } = await renderLoadedCron()
    const triggerButton = screen.getByRole('button', { name: 'Trigger now' })

    // The trigger request is still in flight — the queued row is pure
    // optimism from the click, not a backend response.
    let releaseTrigger!: (value: CronJob) => void
    triggerCronJob.mockReturnValue(new Promise<CronJob>(resolve => (releaseTrigger = resolve)))

    await act(async () => {
      triggerButton.click()
      await Promise.resolve()
    })

    expect(queuedRow()).toBeTruthy()
    expect(triggerButton.getAttribute('aria-busy')).toBe('true')
    expect(getCronJobRuns).toHaveBeenCalled()

    // The backend materializes the run the trigger produced.
    const observedAt = Date.now() / 1000
    getCronJobRuns.mockResolvedValue([
      {
        id: 'cron_job-1_20261006_120001',
        last_active: observedAt,
        started_at: observedAt,
        title: 'Status report run'
      } as SessionInfo
    ])
    await act(async () => {
      releaseTrigger(job)
    })

    await screen.findByText('Status report run')
    await waitFor(() => expect(queuedRow()).toBeNull())
    expect((triggerButton as HTMLButtonElement).disabled).toBe(false)
    expect(container.querySelector('.codicon-zap')).toBeTruthy()
  })

  it('reconciles the queued row immediately when cron.changed publishes the run', async () => {
    setChangeEventsAvailable(true)
    const { container } = await renderLoadedCron()
    const triggerButton = screen.getByRole('button', { name: 'Trigger now' })

    getCronJobRuns.mockClear()
    await act(async () => {
      triggerButton.click()
    })
    await waitFor(() => expect(getCronJobRuns).toHaveBeenCalled())

    // Between polls (the event-capable cadence is a slow backstop), the
    // broadcast must be enough to surface the run and settle the row.
    const callsBeforeChange = getCronJobRuns.mock.calls.length
    const observedAt = Date.now() / 1000
    getCronJobRuns.mockResolvedValue([
      {
        id: 'cron_job-1_20261006_120002',
        last_active: observedAt,
        started_at: observedAt,
        title: 'Status report run'
      } as SessionInfo
    ])
    await act(async () => {
      notifyCronChanged()
    })

    await waitFor(() => expect(getCronJobRuns.mock.calls.length).toBeGreaterThan(callsBeforeChange))
    await screen.findByText('Status report run')
    await waitFor(() => expect(queuedRow()).toBeNull())
    expect((triggerButton as HTMLButtonElement).disabled).toBe(false)
    expect(container.querySelector('[data-slot="cron-run-pending"]')).toBeNull()
  })

  it('settles the queued row on the run the trigger named, never on a scheduled run beside the click', async () => {
    await renderLoadedCron()
    let releaseTrigger!: (value: CronJob) => void
    triggerCronJob.mockReturnValue(new Promise<CronJob>(resolve => (releaseTrigger = resolve)))

    await act(async () => {
      screen.getByRole('button', { name: 'Trigger now' }).click()
      await Promise.resolve()
    })

    // A scheduler tick fired the job a moment before the click: its row is not this click's run.
    const scheduledAt = Date.now() / 1000 - 1
    const scheduled = {
      cron_execution_id: 'exec-sched',
      id: 'cron_job-1_sched',
      last_active: scheduledAt,
      started_at: scheduledAt,
      title: 'Scheduled run'
    } as SessionInfo
    getCronJobRuns.mockResolvedValue([scheduled])
    await act(async () => notifyCronChanged())
    await screen.findByText('Scheduled run')
    expect(queuedRow()).toBeTruthy()

    await act(async () => releaseTrigger({ ...job, manual_execution_id: 'exec-manual' } as CronJob))
    await act(async () => notifyCronChanged())
    expect(queuedRow()).toBeTruthy()

    // Its own run shows up already finished: that exact row settles it.
    getCronJobRuns.mockResolvedValue([
      {
        cron_execution_id: 'exec-manual',
        ended_at: scheduledAt + 5,
        id: 'cron_job-1_manual',
        started_at: scheduledAt + 1,
        title: 'Manual run'
      } as SessionInfo,
      scheduled
    ])
    await act(async () => notifyCronChanged())
    await screen.findByText('Manual run')
    await waitFor(() => expect(queuedRow()).toBeNull())
  })

  it('keeps a second click queued when the first execution appears during the second request', async () => {
    await renderLoadedCron()
    let finish!: (value: CronJob) => void
    triggerCronJob.mockResolvedValueOnce({ ...job, manual_execution_id: 'first' } as CronJob)
    triggerCronJob.mockReturnValueOnce(new Promise<CronJob>(resolve => (finish = resolve)))
    const click = () => screen.getByRole('button', { name: 'Trigger now' }).click()

    await act(async () => click())
    await act(async () => click())
    expect(triggerCronJob).toHaveBeenCalledTimes(2)
    const first = {
      cron_execution_id: 'first',
      id: 'cron_job-1_first',
      started_at: Date.now() / 1000,
      title: 'Earlier click'
    } as SessionInfo

    getCronJobRuns.mockResolvedValue([first])
    await act(async () => notifyCronChanged())
    await screen.findByText('Earlier click')
    expect(queuedRow()).toBeTruthy()
    await act(async () => finish({ ...job, manual_execution_id: 'second' } as CronJob))
    getCronJobRuns.mockResolvedValue([
      { ...first, cron_execution_id: 'second', id: 'cron_job-1_second', title: 'Later click' }
    ])
    await act(async () => notifyCronChanged())
    await waitFor(() => expect(queuedRow()).toBeNull())
  })

  it('drops a stale trigger instead of matching it to a recent run after switching profiles', async () => {
    await renderLoadedCron()
    let finish!: (value: CronJob) => void
    triggerCronJob.mockReturnValueOnce(new Promise<CronJob>(resolve => (finish = resolve)))
    await act(async () => screen.getByRole('button', { name: 'Trigger now' }).click())
    expect(queuedRow()).toBeTruthy()
    await act(async () => {
      beginCronJobsRequest('another-profile')
      beginCronJobsRequest('default')
      finish({ ...job, manual_execution_id: 'stale' } as CronJob)
    })
    expect(queuedRow()).toBeNull()
  })

  it('a duplicate click in one render cannot replace the pending request timestamp', async () => {
    await renderLoadedCron()
    const button = screen.getByRole('button', { name: 'Trigger now' })
    const now = Date.now()
    const clock = vi.spyOn(Date, 'now').mockReturnValue(now)
    triggerCronJob.mockResolvedValueOnce({ ...job, manual_execution_id: 'accepted' })
    try {
      await act(async () => {
        button.click()
        clock.mockReturnValue(now + 5)
        button.click()
      })
    } finally {
      clock.mockRestore()
    }
    expect(triggerCronJob).toHaveBeenCalledTimes(1)
    getCronJobRuns.mockResolvedValue([
      { cron_execution_id: 'accepted', id: 'cron_job-1_accepted', started_at: now / 1000, title: 'Accepted run' }
    ])
    await act(async () => notifyCronChanged())
    await screen.findByText('Accepted run')
    expect(queuedRow()).toBeNull()
  })

  it('polls fast while the run is queued and not before', async () => {
    await renderLoadedCron()

    getCronJobRuns.mockClear()
    vi.useFakeTimers()
    // Idle cadence: 8s legacy poll (change events unavailable in this test).
    await act(async () => {
      vi.advanceTimersByTimeAsync(3000)
    })
    expect(getCronJobRuns).not.toHaveBeenCalled()

    const triggerButton = screen.getByRole('button', { name: 'Trigger now' })

    await act(async () => {
      triggerButton.click()
      await Promise.resolve()
    })

    // Queued cadence: 1s pending poll fires well inside the idle interval.
    await act(async () => {
      vi.advanceTimersByTimeAsync(1500)
    })

    expect(getCronJobRuns.mock.calls.length).toBeGreaterThanOrEqual(1)
  })

  it('drops the queued row and unlocks the action at the bounded timeout', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    await renderLoadedCron()

    const triggerButton = screen.getByRole('button', { name: 'Trigger now' })

    await act(async () => {
      triggerButton.click()
      await Promise.resolve()
    })

    expect(queuedRow()).toBeTruthy()

    // The trigger request itself is still pending (the real handler holds it
    // for the whole run), so only the 90s deadline can settle the row.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(90_000)
    })

    expect(queuedRow()).toBeNull()
    expect((triggerButton as HTMLButtonElement).disabled).toBe(false)
  })

  it('removes the queued row when the trigger request fails', async () => {
    await renderLoadedCron()
    const triggerButton = screen.getByRole('button', { name: 'Trigger now' })

    triggerCronJob.mockRejectedValue(new Error('scheduler unavailable'))

    await act(async () => {
      triggerButton.click()
    })

    await waitFor(() => expect(queuedRow()).toBeNull())
    expect((triggerButton as HTMLButtonElement).disabled).toBe(false)
  })

  it('does not let pause clear the queued run while the backend is still working', async () => {
    let releaseTrigger!: (value: CronJob) => void
    triggerCronJob.mockReturnValue(new Promise<CronJob>(resolve => (releaseTrigger = resolve)))
    const { container } = await renderLoadedCron()

    await act(async () => {
      screen.getByRole('button', { name: 'Trigger now' }).click()
      await Promise.resolve()
    })
    expect(queuedRow()).toBeTruthy()

    // The trigger is accepted but the run has not appeared; pausing the job
    // persists enabled=false but never cancels an in-flight execution
    // (cron/jobs.py pause path), so the queued row must survive it.
    const pauseButton = screen.getByRole('button', { name: 'Pause' })

    await act(async () => {
      pauseButton.click()
      await Promise.resolve()
    })

    expect(queuedRow()).toBeTruthy()
    expect(container.querySelector('[data-slot="cron-run-pending"]')).toBeTruthy()

    releaseTrigger(job)
  })
})

describe('CronView trigger duplicate-click guard (regression for f9d64b9 contract)', () => {
  it('coalesces a same-tick double click into one request', async () => {
    let releaseTrigger!: (value: CronJob) => void
    triggerCronJob.mockReturnValue(new Promise<CronJob>(resolve => (releaseTrigger = resolve)))
    await renderLoadedCron()

    const triggerButton = screen.getByRole('button', { name: 'Trigger now' })

    await act(async () => {
      triggerButton.click()
      triggerButton.click()
      await Promise.resolve()
    })

    expect(triggerCronJob).toHaveBeenCalledOnce()
    expect((triggerButton as HTMLButtonElement).disabled).toBe(true)

    await act(async () => {
      releaseTrigger(job)
    })
  })
})

// Keep the atom import referenced even when no test reads it directly.
void $cronJobs
void $cronFocusJobId
