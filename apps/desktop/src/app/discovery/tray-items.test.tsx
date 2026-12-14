import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $routineSelection } from '@/app/routines/routines-store'
import { $backendUpdateWait, resetBackendUpdateWait } from '@/store/backend-update-wait'
import { $cronJobs } from '@/store/cron'
import { $dismissedFreeTierNoticeIds, $freeTierNotices, setFreeTierNotices } from '@/store/free-tier-notices'
import { $trayCleared, $traySeen } from '@/store/notification-tray'
import { $backendUpdateApply, $updateOverlayOpen, $updateOverlayTarget, resetUpdateApplyState } from '@/store/updates'
import type { CronJob } from '@/types/cron'

import { discoveryCopy } from './discovery-copy'
import { NotificationBell } from './notification-tray'
import { notificationTray } from './tray-items'

const copy = discoveryCopy('en')

/** One routine whose newest run finished. `last_run_silent: false` is what the scheduler records
 *  for a run that produced output; silent ticks record true. */
function job(overrides: Partial<CronJob> = {}): CronJob {
  return {
    enabled: true,
    id: 'daily-brief',
    last_run_at: '2026-12-02T09:00:00Z',
    last_run_silent: false,
    last_status: 'ok',
    latest_execution: { delivery_outcome: 'suppressed', id: 'exec-1', status: 'completed' },
    name: 'Daily brief',
    profile: 'default',
    ...overrides
  }
}

function renderShell() {
  return render(
    <MemoryRouter initialEntries={['/']}>
      <NotificationBell />
      <Routes>
        <Route element={<p>Routines page</p>} path="/cron" />
        <Route element={null} path="*" />
      </Routes>
    </MemoryRouter>
  )
}

const bell = () => screen.getByRole('button', { name: copy.tray.title })
const tray = () => screen.getByRole('dialog', { name: copy.tray.title })

beforeEach(() => {
  window.localStorage.clear()
  $traySeen.set([])
  $trayCleared.set([])
  $cronJobs.set([])
  $routineSelection.set(null)
  $freeTierNotices.set([])
  $dismissedFreeTierNoticeIds.set([])
  resetUpdateApplyState()
  resetBackendUpdateWait()
  $updateOverlayOpen.set(false)
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('the routine result in the notifications tray', () => {
  it('announces a finished, non-silent run and opens that routine, run history included', () => {
    renderShell()

    act(() => $cronJobs.set([job()]))

    expect(bell().getAttribute('aria-description')).toBe(copy.tray.unseen)

    fireEvent.click(bell())
    const entry = within(tray()).getByText('Daily brief').closest('article')!
    expect(within(entry).getByText(copy.tray.newBadge)).toBeTruthy()

    fireEvent.click(within(entry).getByRole('button', { name: copy.routineResult.action }))

    expect(screen.getByText('Routines page')).toBeTruthy()
    expect($routineSelection.get()).toEqual({ id: 'daily-brief', profile: 'default' })
  })

  it('dismisses this run until a newer one, then lights the bell again', () => {
    renderShell()
    act(() => $cronJobs.set([job()]))
    fireEvent.click(bell())

    fireEvent.click(
      within(within(tray()).getByText('Daily brief').closest('article')!).getByRole('button', {
        name: copy.tray.dismiss
      })
    )
    expect(within(tray()).queryByText('Daily brief')).toBeNull()
    expect(notificationTray.$listed.get().some(({ id }) => id === 'routine-result')).toBe(false)
    fireEvent.click(bell())

    // Re-reading the same snapshot (an app restart, the next poll) keeps the run dismissed.
    act(() => $cronJobs.set([job()]))
    expect(notificationTray.$listed.get().some(({ id }) => id === 'routine-result')).toBe(false)

    act(() =>
      $cronJobs.set([
        job({
          last_run_at: '2026-12-02T10:00:00Z',
          latest_execution: { delivery_outcome: 'suppressed', id: 'exec-2', status: 'completed' }
        })
      ])
    )

    expect(bell().getAttribute('aria-description')).toBe(copy.tray.unseen)
    fireEvent.click(bell())
    expect(within(tray()).getByText('Daily brief')).toBeTruthy()
  })

  it.each([
    ['a [SILENT] reply', { last_run_silent: true }],
    ['a monitor no_change tick', { last_run_silent: true }],
    ['a run recorded before the flag existed', { last_run_silent: undefined }]
  ])('keeps a silent run (%s) out of the tray', (_, overrides) => {
    renderShell()

    act(() =>
      $cronJobs.set([
        job({
          latest_execution: { delivery_outcome: 'suppressed', id: 'exec-silent', status: 'completed' },
          ...overrides
        })
      ])
    )

    fireEvent.click(bell())
    expect(within(tray()).queryByText('Daily brief')).toBeNull()
  })

  it('leaves a result that failed to deliver to the Routines attention dot', () => {
    renderShell()

    act(() =>
      $cronJobs.set([
        job({
          last_delivery_error: 'chat not found',
          last_status: 'delivery_failed',
          latest_execution: { delivery_outcome: 'failed', id: 'exec-undelivered', status: 'completed' }
        })
      ])
    )

    fireEvent.click(bell())
    expect(within(tray()).queryByText('Daily brief')).toBeNull()
  })
})

describe('backend update waiting card in the notifications tray', () => {
  it('surfaces a backgrounded waiting backend update and reopens the overlay on click', () => {
    renderShell()

    act(() => {
      $backendUpdateApply.set({
        applying: true,
        command: null,
        error: null,
        log: [],
        message: 'Waiting…',
        percent: null,
        stage: 'pull'
      })
      $backendUpdateWait.set({
        actionId: 'tray-1',
        activeWork: [{ kind: 'chat', session_id: 'local-1', title: 'Long task' }],
        cancelError: null,
        cancelling: false,
        canCancel: true,
        forcing: false,
        owner: null,
        ownerMode: null,
        preflightError: null,
        preflightInstallPending: false,
        preflightLoading: false,
        preflightOwner: null,
        preflightOwnerMode: null,
        preflightWork: [],
        waitRemainingS: 900,
        waitingForIdle: true
      })
    })

    expect(bell().getAttribute('aria-description')).toBe(copy.tray.unseen)
    fireEvent.click(bell())
    const entry = within(tray()).getByText('Waiting for active work to finish').closest('article')!
    fireEvent.click(within(entry).getByRole('button', { name: 'waiting · 1' }))

    expect($updateOverlayOpen.get()).toBe(true)
    expect($updateOverlayTarget.get()).toBe('backend')
  })
})

describe('a free-tier notice in the notifications tray', () => {
  it('lists it, opens its validated link, and dismisses it for good', () => {
    const openExternal = vi.fn()
    vi.stubGlobal('hermesDesktop', { openExternal })
    renderShell()

    act(() =>
      setFreeTierNotices([
        {
          id: 'free-tier-notice',
          placement: 'tray',
          title: 'A free-tier note',
          body: 'More on the Portal.',
          ctaLabel: 'See details',
          ctaUrl: 'https://portal.nousresearch.com/free-tier'
        }
      ])
    )

    expect(bell().getAttribute('aria-description')).toBe(copy.tray.unseen)
    fireEvent.click(bell())

    const entry = within(tray()).getByText('A free-tier note').closest('article')!
    fireEvent.click(within(entry).getByRole('button', { name: 'See details' }))
    expect(openExternal).toHaveBeenCalledWith('https://portal.nousresearch.com/free-tier')

    fireEvent.click(bell())
    const reopened = within(tray()).getByText('A free-tier note').closest('article')!
    fireEvent.click(within(reopened).getByRole('button', { name: copy.tray.dismiss }))

    expect(notificationTray.$listed.get().some(({ id }) => id === 'free-tier-notice')).toBe(false)
    expect($dismissedFreeTierNoticeIds.get()).toContain('free-tier-notice')
  })

  it('keeps the trial notice row to its title, body and action', () => {
    const openExternal = vi.fn()
    vi.stubGlobal('hermesDesktop', { openExternal })

    renderShell()

    act(() =>
      setFreeTierNotices([
        {
          id: 'trial-ended',
          placement: 'tray',
          tone: 'danger',
          badge: 'Trial ended',
          statusLabel: 'Paused',
          title: 'Your 7-day free trial has ended',
          body: 'Pick a plan to wake your Cloud Agent right back up.',
          ctaLabel: 'Choose a plan',
          ctaUrl: 'https://portal.nousresearch.com/pricing',
          secondaryCtaLabel: 'Continue on local free model (Desktop)',
          secondaryCtaUrl: 'https://portal.nousresearch.com/desktop'
        }
      ])
    )

    fireEvent.click(bell())

    const entry = within(tray()).getByText('Your 7-day free trial has ended').closest('article')!
    expect(within(entry).getByText('Pick a plan to wake your Cloud Agent right back up.')).toBeTruthy()
    expect(within(entry).queryByText('Trial ended')).toBeNull()
    expect(within(entry).queryByText('Paused')).toBeNull()

    fireEvent.click(within(entry).getByRole('button', { name: 'Choose a plan' }))
    expect(openExternal).toHaveBeenCalledWith('https://portal.nousresearch.com/pricing')
  })
})
