import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $routineSelection } from '@/app/routines/routines-store'
import { type BillingApi, BillingApiProvider } from '@/app/settings/billing/api'
import type { SubscriptionStateResponse } from '@/app/settings/billing/types'
import type { HermesConnection } from '@/global'
import { $backendUpdateWait, resetBackendUpdateWait } from '@/store/backend-update-wait'
import { $cronJobs } from '@/store/cron'
import { $freeTierRoute, setFreeTierRoute } from '@/store/free-tier'
import { $dismissedFreeTierNoticeIds, $freeTierNotices, setFreeTierNotices } from '@/store/free-tier-notices'
import { $freeTierSignIn } from '@/store/free-tier-sign-in'
import { _resetMobileAppPaidPlanForTests, forgetMobileAppPlan } from '@/store/mobile-app-notice'
import { $trayCleared, $traySeen } from '@/store/notification-tray'
import { $pluginReviewOwner, $pluginUpdateReviews, setPluginReviews } from '@/store/plugin-update-reviews'
import { $connection, $gatewayState } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { $backendUpdateApply, $updateOverlayOpen, $updateOverlayTarget, resetUpdateApplyState } from '@/store/updates'
import type { CronJob } from '@/types/cron'

import { discoveryCopy } from './discovery-copy'
import { NotificationBell } from './notification-tray'
import { EditorialTrayCard, notificationTray } from './tray-items'

const copy = discoveryCopy('en')

function SettingsAt() {
  return <p>Settings page {useLocation().search}</p>
}

const mobileMocks = vi.hoisted(() => ({
  email: 'a@example.com' as null | string,
  route: { connectionId: 'local' as null | string, profile: 'default' }
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  activeGatewayRoute: () => mobileMocks.route
}))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  listOAuthProviders: async () => ({
    providers: [
      {
        id: 'nous',
        status: mobileMocks.email ? { account_email: mobileMocks.email, logged_in: true } : { logged_in: false }
      }
    ]
  })
}))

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
  $gatewayState.set('idle')
  $freeTierRoute.set(null)
  mobileMocks.route = { connectionId: 'local', profile: 'default' }
  mobileMocks.email = 'a@example.com'
  _resetMobileAppPaidPlanForTests()
})

describe('the routine result in the notifications tray', () => {
  it('announces a finished, non-silent run and opens that routine, run history included', () => {
    renderShell()

    act(() => $cronJobs.set([job()]))

    expect(bell().getAttribute('aria-description')).toBe(copy.tray.unseen)

    fireEvent.click(bell())
    const entry = within(tray()).getByText('Daily brief').closest('article')!
    expect(entry.hasAttribute('data-unread')).toBe(true)
    expect(within(entry).getByText(copy.tray.unread)).toBeTruthy()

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
        name: copy.tray.dismissNamed('Daily brief')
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

  type Fetch = BillingApi['fetchSubscriptionState']
  const paid: Fetch = async () => ({ data: subscription(true), ok: true })
  const free: Fetch = async () => ({ data: subscription(false), ok: true })
  const local = { baseUrl: 'http://127.0.0.1:9119', isFullscreen: false, mode: 'local' } as HermesConnection

  function renderWithPlan(fetch: Fetch) {
    const openExternal = vi.fn()
    vi.stubGlobal('hermesDesktop', { openExternal })
    $connection.set(local)
    $gatewayState.set('open')

    render(
      <BillingApiProvider value={{ fetchSubscriptionState: fetch } as BillingApi}>
        <MemoryRouter initialEntries={['/']}>
          <NotificationBell />
          <Routes>
            <Route element={<SettingsAt />} path="/settings" />
            <Route element={null} path="*" />
          </Routes>
        </MemoryRouter>
      </BillingApiProvider>
    )

    return openExternal
  }

  const row = () => within(tray()).getByText(copy.mobileApp.title).closest('article')!
  const cloudAction = () => within(row()).queryByRole('button', { name: copy.mobileApp.cloudAction })

  const reopen = async () => {
    fireEvent.click(bell())
    fireEvent.click(bell())
    await act(async () => {})
  }

  /** The window moves to another route (connection + profile), signed in there as `email`. */
  const switchRoute = (connectionId: string, email: string) =>
    act(() => {
      mobileMocks.route = { connectionId, profile: 'default' }
      mobileMocks.email = email
      $connection.set({ ...local })
    })

  it('offers a paid Nous Portal subscriber the app and a transfer to the Hermes Cloud their plan includes', async () => {
    const openExternal = renderWithPlan(paid)

    expect(bell().getAttribute('aria-description')).toBe(copy.tray.unseen)
    fireEvent.click(bell())

    expect(await within(row()).findByRole('button', { name: copy.mobileApp.cloudAction })).toBeTruthy()
    expect(within(row()).getByText(copy.mobileApp.cloudDescription)).toBeTruthy()
    fireEvent.click(within(row()).getByRole('button', { name: new RegExp(copy.mobileApp.action) }))
    expect(openExternal).toHaveBeenCalledWith('https://hermesagent.com/mobile')

    fireEvent.click(bell())
    fireEvent.click(within(row()).getByRole('button', { name: copy.mobileApp.cloudAction }))
    // Lands on Settings ▸ Backup & Transfer at its Transfer to Hermes Cloud section.
    expect(screen.getByText('Settings page ?tab=backup&section=transfer')).toBeTruthy()
  })

  const refused: Fetch = async () => ({ ok: false, refusal: { kind: 'transport', message: 'down' } })
  const outage: Fetch = async () => ({ data: { ...subscription(null), error: 'portal down' }, ok: true })
  const unidentified: Fetch = async () => ({ data: subscription(null), ok: true })
  const signedOut = () => (mobileMocks.email = null)
  const freeTierRoute = () => setFreeTierRoute(true)
  const cloud = () => $connection.set({ ...local, mode: 'remote', remoteKind: 'cloud' })

  it.each([
    ['on Free', free, null, 1],
    ['not signed in to Nous Portal', paid, signedOut, 0],
    ['on the free-tier route', paid, freeTierRoute, 0],
    ['whose agent already runs on Hermes Cloud', paid, cloud, 0],
    ['when the read is refused', refused, null, 2],
    ['when the Portal lookup failed', outage, null, 2],
    ['whose plan the Portal cannot identify', unidentified, null, 2]
  ] as const)('offers only the app to a person %s', async (_, answer, setup, reads) => {
    const fetch = vi.fn<Fetch>(answer)
    renderWithPlan(fetch)
    act(() => {
      setup?.()
    })
    fireEvent.click(bell())

    await act(async () => {})
    expect(within(row()).getByRole('button', { name: new RegExp(copy.mobileApp.action) })).toBeTruthy()
    expect(within(row()).getByText(copy.mobileApp.description)).toBeTruthy()
    expect(cloudAction()).toBeNull()

    // Only a failed or unidentified read is asked again when the tray next shows the item.
    fetch.mockImplementation(paid)
    await reopen()
    expect(fetch).toHaveBeenCalledTimes(reads)
    expect(!!cloudAction()).toBe(reads === 2)
  })

  it('keeps each verdict to its route and account, drops a late answer, and asks again on a plan change', async () => {
    let answerA: (paidOnA: Awaited<ReturnType<Fetch>>) => void = () => {}
    const fetch = vi.fn<Fetch>(() => new Promise(resolve => (answerA = resolve)))
    renderWithPlan(fetch)
    fireEvent.click(bell())
    await act(async () => {})

    // The window moves to B (Free) while A's read is still out; A's paid answer lands late.
    fetch.mockImplementation(free)
    switchRoute('cloud-b', 'b@example.com')
    await act(async () => {})
    await act(async () => answerA({ data: subscription(true), ok: true }))
    expect(cloudAction()).toBeNull()

    // Back on A, A is asked for itself and is paid; B's Free answer is not A's.
    fetch.mockImplementation(paid)
    switchRoute('local', 'a@example.com')
    await act(async () => {})
    expect(cloudAction()).toBeTruthy()

    // On B again: still Free, until B upgrades in the app.
    fetch.mockImplementation(free)
    switchRoute('cloud-b', 'b@example.com')
    await act(async () => {})
    expect(cloudAction()).toBeNull()
    fetch.mockImplementation(paid)
    await act(async () => forgetMobileAppPlan())
    expect(cloudAction()).toBeTruthy()
  })

  it('lists the item only once the backend is connected, not when its address is merely known', () => {
    renderWithPlan(paid)
    act(() => $gatewayState.set('connecting'))
    fireEvent.click(bell())
    expect(within(tray()).queryByText(copy.mobileApp.title)).toBeNull()

    act(() => $gatewayState.set('open'))
    expect(within(tray()).getByText(copy.mobileApp.title)).toBeTruthy()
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
    expect(within(row).getByText('Upgrade to keep your Cloud Agent running.')).toBeTruthy()

    fireEvent.click(within(row).getByRole('button', { name: /Upgrade plan/ }))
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
    expect(within(row).getByText('Plus active')).toBeTruthy()
    expect(within(row).getByText('Your Cloud Agent is awake and synced across devices.')).toBeTruthy()

    fireEvent.click(within(row).getByRole('button', { name: /Manage plan/ }))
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
    fireEvent.click(within(noticeRow('Cloud Agent paused')).getByRole('button', { name: /Upgrade plan/ }))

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
    fireEvent.click(
      within(noticeRow('Cloud Agent paused')).getByRole('button', {
        name: copy.tray.dismissNamed('Cloud Agent paused')
      })
    )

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
    expect(within(row).queryByRole('button', { name: copy.tray.dismissNamed('Plus plan active') })).toBeNull()
  })

  it('restores the read state of a returning notice while the tray stays open', () => {
    const saved = { id: 'saved', placement: 'tray' as const, title: 'Saved notice', dismissible: false }
    const fresh = { id: 'fresh', placement: 'tray' as const, title: 'Fresh notice' }
    setFreeTierNotices([saved])
    renderShell()
    fireEvent.click(bell())
    const markAll = within(tray()).getByRole('button', { name: copy.tray.markAllRead })
    fireEvent.click(markAll)
    expect(noticeRow(saved.title).querySelector('[data-emphasis="primary"]')).toBeTruthy()

    act(() => setFreeTierNotices([fresh, saved]))
    expect(noticeRow(fresh.title).hasAttribute('data-unread')).toBe(true)
    act(() => setFreeTierNotices([saved]))
    expect(bell().getAttribute('aria-description')).toBeNull()
    expect(noticeRow(saved.title).hasAttribute('data-unread')).toBe(false)
    expect(markAll.hasAttribute('disabled')).toBe(true)
  })

  it('keeps a non-dismissible #167739 notice visible and loud after its action ran', () => {
    const spy = stubDesktop()
    renderShell()

    act(() =>
      setFreeTierNotices([
        {
          id: 'must-stay',
          placement: 'tray',
          title: 'Cloud Agent paused',
          body: 'Your trial ended.',
          ctaLabel: 'Upgrade plan',
          ctaUrl: 'https://portal.nousresearch.com/pricing',
          dismissible: false
        }
      ])
    )

    fireEvent.click(bell())
    fireEvent.click(noticeRow('Cloud Agent paused').querySelector('button.discovery-tray-card-cta')!)
    expect(spy).toHaveBeenCalledWith('https://portal.nousresearch.com/pricing')

    // Reading is not resolution: the condition is still live, still loud, still without an ×.
    fireEvent.click(bell())
    const row = noticeRow('Cloud Agent paused')
    expect(within(row).queryByRole('button', { name: copy.tray.dismissNamed('Cloud Agent paused') })).toBeNull()
    expect(row.querySelector('button.discovery-tray-card-cta')?.getAttribute('data-emphasis')).toBe('primary')
  })
})

describe('an editorial card with a broken sent date', () => {
  it('drops the date instead of throwing on an unparseable timestamp', () => {
    render(
      <MemoryRouter>
        <EditorialTrayCard
          notice={{ category: 'article', headline: 'Undated note', id: 'undated', publishedAt: 'the other day' }}
          unseen
        />
      </MemoryRouter>
    )

    const card = screen.getByText('Undated note').closest('article')!
    expect(card.querySelector('time')).toBeNull()
  })
})

describe('plugin updates waiting for a review in the notifications tray', () => {
  const owner = { connectionId: 'homelab', profile: 'work' }
  const review = (name: string, sha: string) => ({ aliases: [name], name, revision: `${name}@${sha}` })
  const unseen = () => notificationTray.$unseen.get().has('plugin-update-reviews')
  const listed = () => notificationTray.$listed.get().some(item => item.id === 'plugin-update-reviews')

  afterEach(() => {
    $pluginReviewOwner.set(null)
    $pluginUpdateReviews.set({})
  })

  it('has no dismiss, and Review updates opens that agent’s Plugins page', () => {
    $pluginReviewOwner.set(owner)
    setPluginReviews(owner, [review('notes', 'a'), review('maps', 'a')])
    render(
      <MemoryRouter initialEntries={['/']}>
        <NotificationBell />
        <Routes>
          <Route element={<SettingsAt />} path="/settings" />
          <Route element={null} path="*" />
        </Routes>
      </MemoryRouter>
    )
    fireEvent.click(bell())
    const card = within(tray()).getByText('2 plugin updates need your review').closest('article')!

    expect(within(card).getByText('notes, maps · work')).toBeTruthy()
    expect(within(card).getAllByRole('button')).toHaveLength(1)
    fireEvent.click(within(card).getByRole('button', { name: 'Review updates' }))
    expect(
      screen.getByText('Settings page ?agentProfile=work&connection=homelab&panel=capabilities&tab=plugins')
    ).toBeTruthy()
    expect(screen.queryByText('2 plugin updates need your review')).toBeNull()
  })

  it('opens Capabilities > Plugins for that agent in the classic shell', () => {
    $shellChoice.set(false)
    $pluginReviewOwner.set(owner)
    setPluginReviews(owner, [review('notes', 'a')])
    render(
      <MemoryRouter initialEntries={['/']}>
        <NotificationBell />
        <Routes>
          <Route element={<SettingsAt />} path="/capabilities" />
          <Route element={null} path="*" />
        </Routes>
      </MemoryRouter>
    )
    fireEvent.click(bell())
    fireEvent.click(within(tray()).getByRole('button', { name: 'Review updates' }))
    $shellChoice.set(null)
    expect(screen.getByText('Settings page ?tab=plugins&agentProfile=work&connection=homelab')).toBeTruthy()
  })

  it('is news again for a new plugin or commit, not when one of several is resolved', () => {
    $pluginReviewOwner.set(owner)
    setPluginReviews(owner, [review('notes', 'a'), review('maps', 'a')])
    notificationTray.markItemSeen('plugin-update-reviews')
    setPluginReviews(owner, [review('maps', 'a')])
    expect([listed(), unseen()]).toEqual([true, false])
    setPluginReviews(owner, [review('maps', 'b')])
    expect(unseen()).toBe(true)
    setPluginReviews(owner, [])
    expect([listed(), unseen()]).toEqual([false, false])
  })

  it('lists only the active agent’s, and none while disconnected', () => {
    setPluginReviews(owner, [review('notes', 'a')])
    expect(listed()).toBe(false)
    $pluginReviewOwner.set({ ...owner, profile: 'default' })
    expect(listed()).toBe(false)
    $pluginReviewOwner.set(owner)
    expect(listed()).toBe(true)
  })
})
