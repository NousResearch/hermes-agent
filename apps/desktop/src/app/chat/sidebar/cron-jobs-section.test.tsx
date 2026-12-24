import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { fmtDayTime } from '@/lib/time'
import { $cronRunReadOnlyVerdicts, isStoredTranscriptReadOnly } from '@/store/read-only-transcript'
import type { CronJob } from '@/types/cron'
import type { SessionInfo } from '@/types/hermes'

import { SidebarCronJobsSection } from './cron-jobs-section'

// The peek's run list comes off the backend; the liveness flags below are the
// endpoint's own (`hermes_cli/web_routers/cron.py`: `is_active` is
// `ended_at IS NULL` + a 300s activity window, `scheduler_owned` is a live
// in-flight execution).
const getCronJobRuns = vi.fn<() => Promise<SessionInfo[]>>()

vi.mock('@/hermes', async importOriginal => {
  const actual = (await importOriginal()) as Record<string, unknown>

  return {
    ...actual,
    deleteCronJob: vi.fn(),
    getCronJobRuns: (...args: unknown[]) => getCronJobRuns(...(args as [])),
    pauseCronJob: vi.fn(),
    resumeCronJob: vi.fn()
  }
})

const job: CronJob = { enabled: true, id: 'job-1', name: 'Daily digest', schedule_display: '30 8 * * *' }

const run = (over: Partial<SessionInfo>): SessionInfo =>
  ({
    ended_at: 1_700_000_600,
    id: 'cron_job-1_1700000000',
    is_active: false,
    last_active: 1_700_000_600,
    source: 'cron',
    started_at: 1_700_000_000,
    ...over
  }) as SessionInfo

const runLabel = (row: SessionInfo) => fmtDayTime.format(new Date((row.last_active || row.started_at) * 1000))

beforeEach(() => {
  $cronRunReadOnlyVerdicts.set(new Map())
  getCronJobRuns.mockReset()
})

afterEach(cleanup)

async function renderRunsPeek(rows: SessionInfo[]) {
  getCronJobRuns.mockResolvedValue(rows)

  const onOpenRun = vi.fn()

  render(
    <SidebarCronJobsSection
      jobs={[job]}
      label="Cron Jobs"
      onManageJob={vi.fn()}
      onOpenRun={onOpenRun}
      onToggle={vi.fn()}
      onTriggerJob={vi.fn()}
      open
    />
  )

  // Expand the job row's run peek.
  screen.getByRole('button', { name: 'Show runs' }).click()

  return { onOpenRun }
}

describe('SidebarCronJobsSection run rows', () => {
  // Contract (#82527): clicking a run must hand the open path the run ROW, not
  // its bare id. The row carries the owning (connection, profile); without it
  // the resume cannot name the backend that holds the run and falls to the
  // ambient one — so an SSH/remote run's transcript never loads.
  it('opens a run with the run ROW so the resume can pin its owning backend', async () => {
    const remote = run({ connection_id: 'gw-tailscale', id: 'cron_remote', profile: 'research' })
    const { onOpenRun } = await renderRunsPeek([remote])

    const row = await screen.findByRole('button', { name: runLabel(remote) })
    row.click()

    expect(onOpenRun).toHaveBeenCalledWith('cron_remote', remote)
  })
})

describe('SidebarCronJobsSection run peek — zombie cron runs (#88443)', () => {
  it('opens a never-closed run (ended_at NULL, not live) READ-ONLY', async () => {
    const zombie = run({ ended_at: null, id: 'cron_zombie', is_active: false })
    const { onOpenRun } = await renderRunsPeek([zombie])

    const closeable = await screen.findByRole('button', { name: runLabel(zombie) })
    closeable.click()

    // The click still opens the run — its output stays one click away …
    expect(onOpenRun).toHaveBeenCalledWith('cron_zombie', zombie)
    // … but the composer can no longer route a send into the dead session.
    expect(isStoredTranscriptReadOnly('cron_zombie')).toBe(true)
  })

  it('leaves a properly closed run writable', async () => {
    const closed = run({ ended_at: 1_700_000_600, id: 'cron_closed', is_active: false })
    const { onOpenRun } = await renderRunsPeek([closed])

    const row = await screen.findByRole('button', { name: runLabel(closed) })
    row.click()

    expect(onOpenRun).toHaveBeenCalledWith('cron_closed', closed)
    expect(isStoredTranscriptReadOnly('cron_closed')).toBe(false)
  })

  it('leaves a live run writable', async () => {
    const live = run({ ended_at: null, id: 'cron_live', is_active: true })
    const { onOpenRun } = await renderRunsPeek([live])

    const row = await screen.findByRole('button', { name: runLabel(live) })
    row.click()

    expect(onOpenRun).toHaveBeenCalledWith('cron_live', live)
    expect(isStoredTranscriptReadOnly('cron_live')).toBe(false)
  })

  it('leaves a scheduler-owned run writable even past the 300s activity window', async () => {
    // A long tool call writes no heartbeat, so `is_active` goes false while the
    // scheduler still runs it — that is not a zombie.
    const busy = run({ ended_at: null, id: 'cron_busy', is_active: false, scheduler_owned: true })
    const { onOpenRun } = await renderRunsPeek([busy])

    const row = await screen.findByRole('button', { name: runLabel(busy) })
    row.click()

    expect(onOpenRun).toHaveBeenCalledWith('cron_busy', busy)
    expect(isStoredTranscriptReadOnly('cron_busy')).toBe(false)
  })

  it('does not gate anything merely by rendering the peek', async () => {
    await renderRunsPeek([run({ ended_at: null, id: 'cron_zombie', is_active: false })])

    await screen.findByRole('button', { name: runLabel(run({ ended_at: null, id: 'cron_zombie' })) })

    expect(isStoredTranscriptReadOnly('cron_zombie')).toBe(false)
  })

  it('still shows the run time for script-only output rows', async () => {
    const output = run({ ended_at: null, id: 'cron_output:job-1:latest', is_active: false, source: 'cron_output' })

    await renderRunsPeek([output])

    await waitFor(() => expect(screen.getByText(runLabel(output))).toBeTruthy())
    // No chat affordance to click, and nothing latched.
    expect(screen.queryByRole('button', { name: runLabel(output) })).toBeNull()
    expect(isStoredTranscriptReadOnly(output.id)).toBe(false)
  })
})

describe('SidebarCronJobsSection ordering', () => {
  it('shows the jobs about to run ahead of paused jobs whose stale next_run_at is in the past', () => {
    const base = 1_800_000_000_000

    render(
      <SidebarCronJobsSection
        jobs={[
          // A paused job keeps the next_run_at it will never honor, and that
          // slot is always in the past — the smallest key in the comparator.
          { id: 'paused-weeks', name: 'Paused weeks ago', enabled: true, next_run_at: new Date(base - 21 * 86_400_000).toISOString(), state: 'paused' },
          { id: 'paused-days', name: 'Paused days ago', enabled: true, next_run_at: new Date(base - 3 * 86_400_000).toISOString(), state: 'paused' },
          { id: 'live-later', name: 'Live later', enabled: true, next_run_at: new Date(base + 3_600_000).toISOString(), state: 'scheduled' },
          { id: 'live-soon', name: 'Live soonest', enabled: true, next_run_at: new Date(base + 60_000).toISOString(), state: 'scheduled' },
          { id: 'live-none', name: 'No next run yet', enabled: true, state: 'scheduled' }
        ]}
        label="Cron Jobs"
        onManageJob={vi.fn()}
        onOpenRun={vi.fn()}
        onToggle={vi.fn()}
        onTriggerJob={vi.fn()}
        open
      />
    )

    // Only the first INITIAL_VISIBLE_JOBS rows render; the visible peek must be
    // the jobs that can still fire, not the paused pair with stale slots.
    const rows = screen
      .getAllByRole('button', { name: 'Show runs' })
      .map(row => row.textContent?.trim())

    expect(rows).toEqual(['Live soonest', 'Live later', 'No next run yet'])
  })

  it('keeps an errored job in the upcoming order — it is still scheduled and its next_run_at is real (#143084)', () => {
    const base = 1_800_000_000_000

    render(
      <SidebarCronJobsSection
        jobs={[
          { id: 'errored-later', name: 'Errored but scheduled', enabled: true, next_run_at: new Date(base + 3_600_000).toISOString(), state: 'error' },
          { id: 'paused', name: 'Paused keeps stale slot', enabled: true, next_run_at: new Date(base - 3_600_000).toISOString(), state: 'paused' },
          { id: 'live-soon', name: 'Live soonest', enabled: true, next_run_at: new Date(base + 60_000).toISOString(), state: 'scheduled' }
        ]}
        label="Cron Jobs"
        onManageJob={vi.fn()}
        onOpenRun={vi.fn()}
        onToggle={vi.fn()}
        onTriggerJob={vi.fn()}
        open
      />
    )

    // The errored job stays among the upcoming rows by its real next_run_at; only
    // the paused job sinks below the jobs that can still fire.
    const rows = screen
      .getAllByRole('button', { name: 'Show runs' })
      .map(row => row.textContent?.trim())

    expect(rows).toEqual(['Live soonest', 'Errored but scheduled', 'Paused keeps stale slot'])
  })
})
