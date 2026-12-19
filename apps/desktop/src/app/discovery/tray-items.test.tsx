import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $routineSelection } from '@/app/routines/routines-store'
import { type BillingApi, BillingApiProvider } from '@/app/settings/billing/api'
import type { SubscriptionStateResponse } from '@/app/settings/billing/types'
import type { HermesConnection } from '@/global'
import { $backendUpdateWait, resetBackendUpdateWait } from '@/store/backend-update-wait'
import { $cronJobs } from '@/store/cron'
import { $dismissedFreeTierNoticeIds, $freeTierNotices, setFreeTierNotices } from '@/store/free-tier-notices'
import { $freeTierSignIn } from '@/store/free-tier-sign-in'
import { _resetMobileAppPaidPlanForTests } from '@/store/mobile-app-notice'
import { $trayCleared, $traySeen } from '@/store/notification-tray'
import { $connection } from '@/store/session'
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
  $freeTierSignIn.set({ status: 'closed' })
  resetUpdateApplyState()
  resetBackendUpdateWait()
  $updateOverlayOpen.set(false)
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  $connection.set(null)
  _resetMobileAppPaidPlanForTests()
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

describe('the Hermes Mobile item in the notifications tray', () => {
  const subscription = (paid: boolean | null, loggedIn = true): SubscriptionStateResponse => ({
    can_change_plan: true,
    context: 'personal',
    current: null,
    is_admin: true,
    logged_in: loggedIn,
    ok: true,
    org_id: 'org-1',
    org_name: 'Org',
    paid_plan: paid,
    portal_url: null,
    role: 'OWNER',
    tiers: []
  })

  function renderWithPlan(fetchSubscriptionState: BillingApi['fetchSubscriptionState']) {
    const openExternal = vi.fn()
    vi.stubGlobal('hermesDesktop', { openExternal })
    $connection.set({ baseUrl: 'http://127.0.0.1:9119', isFullscreen: false, mode: 'local' } as HermesConnection)

    render(
      <BillingApiProvider value={{ fetchSubscriptionState } as BillingApi}>
        <MemoryRouter initialEntries={['/']}>
          <NotificationBell />
          <Routes>
            <Route element={<p>Settings page</p>} path="/settings" />
            <Route element={null} path="*" />
          </Routes>
        </MemoryRouter>
      </BillingApiProvider>
    )

    return openExternal
  }

  const row = () => within(tray()).getByText(copy.mobileApp.title).closest('article')!

  it('offers a paid Nous Portal subscriber the app and a move to Hermes Cloud', async () => {
    const openExternal = renderWithPlan(async () => ({ data: subscription(true), ok: true }))

    expect(bell().getAttribute('aria-description')).toBe(copy.tray.unseen)
    fireEvent.click(bell())

    expect(await within(row()).findByRole('button', { name: copy.mobileApp.cloudAction })).toBeTruthy()
    expect(within(row()).getByText(copy.mobileApp.cloudDescription)).toBeTruthy()
    fireEvent.click(within(row()).getByRole('button', { name: copy.mobileApp.action }))
    expect(openExternal).toHaveBeenCalledWith('https://hermesagent.com/mobile')

    fireEvent.click(bell())
    fireEvent.click(within(row()).getByRole('button', { name: copy.mobileApp.cloudAction }))
    expect(screen.getByText('Settings page')).toBeTruthy()
  })

  it.each([
    ['on Free', false, async () => ({ data: subscription(false), ok: true as const })],
    ['signed out', false, async () => ({ data: subscription(null, false), ok: true as const })],
    ['when the read is refused', true, async () => ({ ok: false as const, refusal: { kind: 'transport' as const, message: 'down' } })],
    ['when the Portal lookup failed', true, async () => ({ data: { ...subscription(null), error: 'portal down' }, ok: true as const })]
  ])('offers only the app to a person %s', async (_, retried, fetchSubscriptionState) => {
    const fetch = vi.fn<BillingApi['fetchSubscriptionState']>(fetchSubscriptionState)
    renderWithPlan(fetch)
    fireEvent.click(bell())

    await act(async () => {})
    expect(fetch).toHaveBeenCalled()
    expect(within(row()).getByRole('button', { name: copy.mobileApp.action })).toBeTruthy()
    expect(within(row()).getByText(copy.mobileApp.description)).toBeTruthy()
    expect(within(row()).queryByRole('button', { name: copy.mobileApp.cloudAction })).toBeNull()

    // A failed read is asked again when the tray next shows the item; a real answer is kept.
    fetch.mockImplementation(async () => ({ data: subscription(true), ok: true }))
    fireEvent.click(bell())
    fireEvent.click(bell())
    await act(async () => {})
    expect(fetch).toHaveBeenCalledTimes(retried ? 2 : 1)
    expect(!!within(row()).queryByRole('button', { name: copy.mobileApp.cloudAction })).toBe(retried)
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

describe('a free-tier notice in the notifications tray (Figma 666:1406)', () => {
  const stubDesktop = () => {
    const spy = vi.fn()
    vi.stubGlobal('hermesDesktop', { openExternal: spy })

    return spy
  }

  const noticeRow = (title: string) => within(tray()).getByText(title).closest('article')!

  it('draws the day-5 heads-up (4.1): its line and Upgrade plan action', () => {
    const spy = stubDesktop()
    renderShell()

    act(() =>
      setFreeTierNotices([
        {
          id: 'trial-heads-up',
          placement: 'tray',
          tone: 'warning',
          title: 'Trial ends in 2 days',
          body: 'Upgrade to keep your Cloud Agent running.',
          ctaLabel: 'Upgrade plan',
          ctaUrl: 'https://portal.nousresearch.com/pricing'
        }
      ])
    )

    expect(bell().getAttribute('aria-description')).toBe(copy.tray.unseen)

    fireEvent.click(bell())

    const row = noticeRow('Trial ends in 2 days')
    expect(row.className).toBe('discovery-tray-notice')
    expect(row.getAttribute('data-tone')).toBe('warning')
    expect(within(row).getByText('Upgrade to keep your Cloud Agent running.')).toBeTruthy()
    // The design's heads-up row is the title alone; a notice may add its own pill when it sends one.
    expect(row.querySelector('.free-tier-notice-pill')).toBeNull()

    fireEvent.click(within(row).getByRole('button', { name: 'Upgrade plan' }))
    expect(spy).toHaveBeenCalledWith('https://portal.nousresearch.com/pricing')
  })

  it('draws the trial-ended notice (4.2d) with its kept-for-14-days line', () => {
    const spy = stubDesktop()
    renderShell()

    act(() =>
      setFreeTierNotices([
        {
          id: 'trial-ended',
          placement: 'tray',
          tone: 'danger',
          title: 'Cloud Agent paused',
          body: 'Your trial ended. Your chats and connected apps are kept for 14 days.',
          ctaLabel: 'Upgrade plan',
          ctaUrl: 'https://portal.nousresearch.com/pricing'
        }
      ])
    )

    fireEvent.click(bell())

    const row = noticeRow('Cloud Agent paused')
    expect(row.getAttribute('data-tone')).toBe('danger')
    expect(
      within(row).getByText('Your trial ended. Your chats and connected apps are kept for 14 days.')
    ).toBeTruthy()
    expect(within(row).queryByText('Plus active')).toBeNull()

    fireEvent.click(within(row).getByRole('button', { name: 'Upgrade plan' }))
    expect(spy).toHaveBeenCalledWith('https://portal.nousresearch.com/pricing')
  })

  it('draws the post-payment notice (4.4) with the success pill and Manage plan', () => {
    const spy = stubDesktop()
    renderShell()

    act(() =>
      setFreeTierNotices([
        {
          id: 'plus-active',
          placement: 'tray',
          tone: 'success',
          badge: 'Plus active',
          title: 'Plus plan active',
          body: 'Your Cloud Agent is awake and synced across devices.',
          ctaLabel: 'Manage plan',
          ctaUrl: 'https://portal.nousresearch.com/manage-subscription'
        }
      ])
    )

    fireEvent.click(bell())

    const row = noticeRow('Plus plan active')
    expect(row.getAttribute('data-tone')).toBe('success')
    expect(within(row).getByText('Plus active').className).toBe('free-tier-notice-pill')
    expect(within(row).getByText('Your Cloud Agent is awake and synced across devices.')).toBeTruthy()

    fireEvent.click(within(row).getByRole('button', { name: 'Manage plan' }))
    expect(spy).toHaveBeenCalledWith('https://portal.nousresearch.com/manage-subscription')
  })

  it('opens the free-tier sign-in when the notice carries no Portal destination', () => {
    stubDesktop()
    renderShell()

    act(() =>
      setFreeTierNotices([
        { id: 'no-link', placement: 'tray', title: 'Cloud Agent paused', ctaLabel: 'Upgrade plan' }
      ])
    )

    fireEvent.click(bell())
    fireEvent.click(within(noticeRow('Cloud Agent paused')).getByRole('button', { name: 'Upgrade plan' }))

    expect($freeTierSignIn.get().status).toBe('requested')
  })

  it('dismisses the row for good, and leaves it listed when the notice is not dismissible', () => {
    stubDesktop()
    renderShell()

    act(() =>
      setFreeTierNotices([
        { id: 'trial-ended', placement: 'tray', title: 'Cloud Agent paused', ctaLabel: 'Upgrade plan' }
      ])
    )

    fireEvent.click(bell())
    fireEvent.click(within(noticeRow('Cloud Agent paused')).getByRole('button', { name: copy.tray.dismiss }))

    expect(notificationTray.$listed.get().some(({ id }) => id === 'free-tier-notice')).toBe(false)
    expect($dismissedFreeTierNoticeIds.get()).toContain('tray:trial-ended')

    act(() =>
      setFreeTierNotices([
        {
          id: 'must-stay',
          placement: 'tray',
          title: 'Plus plan active',
          ctaLabel: 'Manage plan',
          dismissible: false
        }
      ])
    )

    fireEvent.click(bell())
    const row = noticeRow('Plus plan active')
    expect(within(row).queryByRole('button', { name: copy.tray.dismiss })).toBeNull()
  })
})
