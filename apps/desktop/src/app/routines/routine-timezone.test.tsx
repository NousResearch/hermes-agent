// @vitest-environment jsdom
import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import type { CronJob, ProfileInfo } from '@/hermes'
import { en } from '@/i18n/en'
import { queryClient } from '@/lib/query-client'
import { setCronJobs } from '@/store/cron'
import { notifyError } from '@/store/notifications'
import { $profiles } from '@/store/profile'
import { $shellChoice } from '@/store/shell-variant'

import { routinesCopy } from './routines-copy'
import { RoutinesPage } from './routines-page'
import { closeRoutineSheet } from './routines-store'

// The time-zone field of the routine sheet, end to end through the Routines page (split from
// routines.test.tsx, which covers the page itself).
const api = vi.hoisted(() => ({
  createCronJob: vi.fn(),
  createPausedCronJob: vi.fn(),
  deleteCronJob: vi.fn(),
  getAutomationBlueprints: vi.fn(),
  getCronJobRuns: vi.fn(),
  getCronJobs: vi.fn(),
  getOwnerCronDeliveryTargets: vi.fn(),
  getPausedCronTarget: vi.fn(),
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

function renderPage() {
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={['/cron']}>
        <RoutinesPage onClose={vi.fn()} />
      </MemoryRouter>
    </QueryClientProvider>
  )
}

async function openNewRoutine() {
  fireEvent.click(screen.getByRole('button', { name: en.cron.newCron }))

  return screen.findByRole('dialog', { name: copy.createTitle })
}

beforeAll(() => {
  HTMLElement.prototype.scrollIntoView ??= () => undefined
  HTMLElement.prototype.hasPointerCapture ??= () => false
  HTMLElement.prototype.releasePointerCapture ??= () => undefined
  vi.stubGlobal(
    'IntersectionObserver',
    class {
      observe() {}

      disconnect() {}
    }
  )
})

beforeEach(() => {
  localStorage.clear()
  $shellChoice.set(true)
  $profiles.set([{ name: 'default' }] as ProfileInfo[])
  setCronJobs([brief])
  api.getCronJobs.mockResolvedValue([brief])
  api.getCronJobRuns.mockResolvedValue([])
  api.getAutomationBlueprints.mockResolvedValue({ blueprints: [] })
  api.getOwnerCronDeliveryTargets.mockResolvedValue([
    { home_env_var: null, home_target_set: true, id: 'local', name: 'Local (save only)' }
  ])
  api.deleteCronJob.mockResolvedValue({ ok: true })
})

afterEach(() => {
  cleanup()
  queryClient.clear()
  closeRoutineSheet()
  setCronJobs([])
  $shellChoice.set(null)
  vi.clearAllMocks()
})

describe('a routine pinned to a time zone', () => {
  async function createInNewYork() {
    const created = await openNewRoutine()
    fireEvent.click(within(created).getByRole('radio', { name: new RegExp(copy.blank) }))
    fireEvent.change(within(created).getByLabelText(copy.instruction), { target: { value: 'Brief me' } })
    fireEvent.click(within(created).getByRole('combobox', { name: copy.frequency }))
    fireEvent.click(await screen.findByRole('option', { name: copy.frequencies.daily }))
    fireEvent.click(within(created).getByRole('combobox', { name: copy.timezone }))
    fireEvent.click(await screen.findByRole('option', { name: 'America/New York' }))
    await act(async () => fireEvent.click(screen.getByRole('button', { name: en.cron.createAction })))
    await waitFor(() => expect(api.createCronJob).toHaveBeenCalled())
  }

  it('creates the routine on New York time when the backend keeps the zone', async () => {
    api.createCronJob.mockResolvedValue({ ...brief, id: 'job-ny', timezone: 'America/New_York' })
    renderPage()
    await createInNewYork()

    expect(api.createCronJob.mock.calls[0][0]).toMatchObject({ timezone: 'America/New_York' })
    expect(api.deleteCronJob).not.toHaveBeenCalled()
    expect(notifyError).not.toHaveBeenCalled()
  })

  it('refuses, and removes the routine, when the backend ran it on its own clock instead', async () => {
    api.createCronJob.mockResolvedValue({ ...brief, id: 'job-old-backend' })
    renderPage()
    await createInNewYork()

    await waitFor(() => expect(api.deleteCronJob).toHaveBeenCalledWith('job-old-backend', expect.anything()))
    expect(notifyError).toHaveBeenCalledWith(expect.objectContaining({ message: copy.timezoneUnsupported }), expect.anything())
  })
})
