import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { NotificationBell } from '@/app/discovery/notification-tray'
import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import {
  $dismissedFreeTierNoticeIds,
  $freeTierNoticeClock,
  type FreeTierNotice,
  setFreeTierNotices
} from '@/store/free-tier-notices'
import { $freeTierSignIn } from '@/store/free-tier-sign-in'
import { $trayCleared, $traySeen } from '@/store/notification-tray'

import { ComposerSlot, FreeTierTrialEndedSurface } from './trial-ended'

const { evaluate } = vi.hoisted(() => ({
  evaluate: vi.fn<(experiments: readonly string[]) => Promise<Record<string, string>>>()
}))

vi.mock('@/lib/experiments', () => ({
  evaluateExperiments: (experiments: readonly string[]) => evaluate(experiments)
}))

const PRICING = 'https://portal.nousresearch.com/pricing'
const LOCAL = 'https://portal.nousresearch.com/desktop'

beforeEach(() => {
  window.localStorage.clear()
  evaluate.mockReset()
  setFreeTierNotices([])
  $freeTierNoticeClock.set(Date.now())
  $dismissedFreeTierNoticeIds.set([])
  $freeTierSignIn.set({ status: 'closed' })
  $traySeen.set([])
  $trayCleared.set([])
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

function stubDesktop() {
  const spy = vi.fn()
  vi.stubGlobal('hermesDesktop', { openExternal: spy })

  return spy
}

/** The trial-ended notice as the backend sends it for §4.2/§4.2b/§4.2c/§4.2d. */
function trialEndedNotice(overrides: Partial<FreeTierNotice> = {}): FreeTierNotice {
  return {
    id: 'trial-ended',
    placement: 'limit_card',
    tone: 'danger',
    badge: '7-day free trial ended · Cloud Agent paused',
    title: 'Your 7-day free trial has ended',
    body:
      'Your Cloud Agent is paused — all chats, routines, memory, and connected apps are safely kept for ' +
      '14 days. Pick a plan to wake it right back up.',
    compactTitle: 'This chat is read-only',
    compactBody: 'Your trial ended and your Cloud Agent is paused.',
    ctaLabel: 'Choose a plan',
    ctaUrl: PRICING,
    ...overrides
  }
}

describe('the trial-ended notice on an empty chat (4.2, Figma 666:1625)', () => {
  it('draws the centered card: its danger pill, headline, body and both actions', () => {
    const spy = stubDesktop()
    setFreeTierNotices([
      trialEndedNotice({ secondaryCtaLabel: 'Continue on local free model (Desktop)', secondaryCtaUrl: LOCAL })
    ])

    render(<FreeTierTrialEndedSurface empty />)

    const card = screen.getByText('Your 7-day free trial has ended').closest('section')!
    expect(card.className).toBe('free-tier-trial')
    expect(card.getAttribute('data-tone')).toBe('danger')
    expect(screen.getByText('7-day free trial ended · Cloud Agent paused').className).toBe('free-tier-notice-pill')
    expect(screen.getByText(/safely kept for 14 days/)).toBeTruthy()
    expect(
      within(card)
        .getAllByRole('button')
        .map(button => button.textContent)
    ).toEqual(['Continue on local free model (Desktop)', 'Choose a plan'])

    fireEvent.click(screen.getByRole('button', { name: 'Choose a plan' }))
    expect(spy).toHaveBeenCalledWith(PRICING)

    fireEvent.click(screen.getByRole('button', { name: 'Continue on local free model (Desktop)' }))
    expect(spy).toHaveBeenCalledWith(LOCAL)
  })

  it('falls back to the pill being the title, and to the sign-in when the notice is terse', () => {
    stubDesktop()
    setFreeTierNotices([{ id: 'terse', placement: 'limit_card', title: 'Your 7-day free trial has ended' }])

    render(<FreeTierTrialEndedSurface empty />)

    expect(screen.getAllByText('Your 7-day free trial has ended')).toHaveLength(2)
    expect(screen.getByText('Your 7-day free trial has ended', { selector: '.free-tier-notice-pill' })).toBeTruthy()
    expect(screen.getByRole('heading', { name: 'Your 7-day free trial has ended' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Continue on local free model (Desktop)' })).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'View plans' }))
    expect($freeTierSignIn.get().status).toBe('requested')
  })

  it('renders nothing at all while no notice is active', () => {
    const { container } = render(<FreeTierTrialEndedSurface empty />)

    expect(screen.queryByText('Your 7-day free trial has ended')).toBeNull()
    expect(container.querySelector('[data-free-tier-notice]')).toBeNull()
  })
})

describe('the read-only composer bar over an existing chat (4.2b/4.2c, Figma 753:1621, 754:1524)', () => {
  it('draws one row: the paused status and Upgrade plan, with the secondary action when offered', () => {
    const spy = stubDesktop()
    setFreeTierNotices([
      trialEndedNotice({
        ctaLabel: 'Upgrade plan',
        secondaryCtaLabel: 'Start a free local chat',
        secondaryCtaUrl: LOCAL
      })
    ])

    const { container } = render(<FreeTierTrialEndedSurface empty={false} />)

    const bar = container.querySelector<HTMLElement>('div[data-slot="free-tier-paused-bar"]')!
    expect(screen.getByText('Your trial ended and your Cloud Agent is paused.')).toBeTruthy()
    expect(within(bar).queryByText('Your 7-day free trial has ended')).toBeNull()
    expect(within(bar).queryByText(/safely kept for 14 days/)).toBeNull()

    fireEvent.click(within(bar).getByRole('button', { name: 'Upgrade plan' }))
    expect(spy).toHaveBeenCalledWith(PRICING)

    fireEvent.click(within(bar).getByRole('button', { name: 'Start a free local chat' }))
    expect(spy).toHaveBeenCalledWith(LOCAL)
  })

  it('keeps the Web bar (no free local model) to the single Upgrade plan action', () => {
    const spy = stubDesktop()
    setFreeTierNotices([trialEndedNotice({ ctaLabel: 'Upgrade plan' })])

    const { container } = render(<FreeTierTrialEndedSurface empty={false} />)

    const bar = container.querySelector<HTMLElement>('div[data-slot="free-tier-paused-bar"]')!
    expect(within(bar).getAllByRole('button')).toHaveLength(1)

    fireEvent.click(within(bar).getByRole('button', { name: 'Upgrade plan' }))
    expect(spy).toHaveBeenCalledWith(PRICING)
  })

  it('refuses an off-Portal link and opens the free-tier sign-in instead', () => {
    stubDesktop()
    setFreeTierNotices([trialEndedNotice({ ctaUrl: 'https://evil.example/pricing', ctaLabel: 'Upgrade plan' })])

    render(<FreeTierTrialEndedSurface empty={false} />)
    fireEvent.click(screen.getByRole('button', { name: 'Upgrade plan' }))

    expect($freeTierSignIn.get().status).toBe('requested')
  })

  it('puts the notice away from the secondary action when it carries no destination', () => {
    stubDesktop()
    setFreeTierNotices([trialEndedNotice({ secondaryCtaLabel: 'Continue on local free model (Desktop)' })])

    render(<FreeTierTrialEndedSurface empty={false} />)
    fireEvent.click(screen.getByRole('button', { name: 'Continue on local free model (Desktop)' }))

    expect($dismissedFreeTierNoticeIds.get()).toContain('limit_card:trial-ended')
    expect(screen.queryByText('This chat is read-only')).toBeNull()
  })

  it('hides a secondary action that has neither a destination nor a dismissal on a non-dismissible notice', () => {
    stubDesktop()
    setFreeTierNotices([
      trialEndedNotice({
        dismissible: false,
        secondaryCtaLabel: 'Continue on local free model (Desktop)',
        secondaryCtaUrl: 'https://evil.example/desktop'
      })
    ])

    render(<FreeTierTrialEndedSurface empty={false} />)

    expect(screen.queryByRole('button', { name: 'Continue on local free model (Desktop)' })).toBeNull()
    expect($dismissedFreeTierNoticeIds.get()).toEqual([])
    expect(screen.getByText('This chat is read-only')).toBeTruthy()
  })
})

describe('the trial ended with notifications open (4.2d, Figma 755:1579)', () => {
  it('shows the read-only bar and the tray notice of the same trial at once', () => {
    stubDesktop()
    setFreeTierNotices([
      trialEndedNotice({ ctaLabel: 'Upgrade plan' }),
      {
        id: 'tray-paused',
        placement: 'tray',
        tone: 'danger',
        title: 'Cloud Agent paused',
        body: 'Your trial ended. Your chats and connected apps are kept for 14 days.',
        ctaLabel: 'Upgrade plan',
        ctaUrl: PRICING
      }
    ])

    render(
      <MemoryRouter initialEntries={['/']}>
        <FreeTierTrialEndedSurface empty={false} />
        <NotificationBell />
        <Routes>
          <Route element={null} path="*" />
        </Routes>
      </MemoryRouter>
    )

    expect(screen.getByText('This chat is read-only')).toBeTruthy()
    expect(screen.getByText('Your trial ended and your Cloud Agent is paused.')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Notifications' }))

    const tray = screen.getByRole('dialog', { name: 'Notifications' })
    expect(within(tray).getByText('Cloud Agent paused')).toBeTruthy()
    expect(within(tray).getByText('Your trial ended. Your chats and connected apps are kept for 14 days.')).toBeTruthy()
  })
})

describe('the composer slot (Figma 666:1406)', () => {
  it('mounts the composer untouched while no notice is active', () => {
    render(
      <ComposerSlot empty={false} fallback={<p>loading</p>}>
        <p>the composer</p>
      </ComposerSlot>
    )

    expect(screen.getByText('the composer')).toBeTruthy()
    expect(screen.queryByText('This chat is read-only')).toBeNull()
  })

  it('gives the composer its own place away, to the bar over an existing chat and the card on an empty one', () => {
    setFreeTierNotices([trialEndedNotice({ ctaLabel: 'Upgrade plan' })])

    const bar = render(
      <ComposerSlot empty={false} fallback={<p>loading</p>}>
        <p>the composer</p>
      </ComposerSlot>
    )
    expect(screen.queryByText('the composer')).toBeNull()
    expect(screen.getByText('This chat is read-only')).toBeTruthy()
    bar.unmount()

    render(
      <ComposerSlot empty fallback={<p>loading</p>}>
        <p>the composer</p>
      </ComposerSlot>
    )
    expect(screen.queryByText('the composer')).toBeNull()
    expect(screen.getByText('Your 7-day free trial has ended')).toBeTruthy()
  })

  it('keeps a local chat’s composer while a Cloud trial notice is active', () => {
    setFreeTierNotices([trialEndedNotice({ ctaLabel: 'Upgrade plan' })], 'cloud-1')

    const local = render(
      <ComposerSlot empty={false} fallback={<p>loading</p>} ownerConnectionId="local">
        <p>the composer</p>
      </ComposerSlot>
    )
    expect(screen.getByText('the composer')).toBeTruthy()
    expect(screen.queryByText('This chat is read-only')).toBeNull()
    local.unmount()

    render(
      <ComposerSlot empty={false} fallback={<p>loading</p>} ownerConnectionId="cloud-1">
        <p>the composer</p>
      </ComposerSlot>
    )
    expect(screen.queryByText('the composer')).toBeNull()
    expect(screen.getByText('This chat is read-only')).toBeTruthy()
  })

  it('matches the active/default pair: a notice with no recorded connection still disarms the ambient chat', () => {
    setFreeTierNotices([trialEndedNotice({ ctaLabel: 'Upgrade plan' })])

    render(
      <ComposerSlot empty={false} fallback={<p>loading</p>}>
        <p>the composer</p>
      </ComposerSlot>
    )

    expect(screen.queryByText('the composer')).toBeNull()
    expect(screen.getByText('This chat is read-only')).toBeTruthy()
  })

  it('retires the notice on its expiry clock without any store write', () => {
    vi.useFakeTimers()

    const now = Date.now()
    setFreeTierNotices([trialEndedNotice({ ctaLabel: 'Upgrade plan', expiresAt: now + 1_000 })])

    render(<FreeTierTrialEndedSurface empty={false} />)
    expect(screen.getByText('This chat is read-only')).toBeTruthy()

    act(() => {
      vi.advanceTimersByTime(1_001)
    })

    expect(screen.queryByText('This chat is read-only')).toBeNull()
  })

  it('evaluates a gated tray notice only when Notifications opens, never while closed', async () => {
    evaluate.mockResolvedValueOnce({ 'tray-offer': 'treatment' })
    setFreeTierNotices([
      {
        id: 'tray-exp',
        placement: 'tray',
        title: 'Upgrade experiment',
        body: 'Shown only after opening the tray.',
        ctaLabel: 'Upgrade plan',
        ctaUrl: PRICING,
        experiment: 'tray-offer'
      }
    ])

    render(
      <MemoryRouter initialEntries={['/']}>
        <NotificationBell />
        <Routes>
          <Route element={null} path="*" />
        </Routes>
      </MemoryRouter>
    )

    expect(evaluate).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole('button', { name: 'Notifications' }))

    await vi.waitFor(() => expect(evaluate).toHaveBeenCalledWith(['tray-offer']))
    const tray = screen.getByRole('dialog', { name: 'Notifications' })
    expect(await within(tray).findByText('Upgrade experiment')).toBeTruthy()
  })

  it('evaluates a gated limit card only when a chat on its owning connection mounts', async () => {
    evaluate.mockResolvedValueOnce({ 'card-offer': 'treatment' })
    setFreeTierNotices([trialEndedNotice({ ctaLabel: 'Upgrade plan', experiment: 'card-offer' })], 'cloud-1')

    const local = render(
      <ComposerSlot empty={false} fallback={<p>loading</p>} ownerConnectionId="local">
        <p>the composer</p>
      </ComposerSlot>
    )

    expect(evaluate).not.toHaveBeenCalled()
    expect(screen.getByText('the composer')).toBeTruthy()
    local.unmount()

    render(
      <ComposerSlot empty={false} fallback={<p>loading</p>} ownerConnectionId="cloud-1">
        <p>the composer</p>
      </ComposerSlot>
    )

    await vi.waitFor(() => expect(evaluate).toHaveBeenCalledWith(['card-offer']))
    expect(await screen.findByText('This chat is read-only')).toBeTruthy()
  })

  it('replaces the writable composer mid-turn while keeping Stop and Escape reachable', () => {
    const onCancel = vi.fn()
    setFreeTierNotices([trialEndedNotice({ ctaLabel: 'Upgrade plan' })])

    const view = render(
      <ComposerSlot busy empty={false} fallback={<p>loading</p>} onCancel={onCancel}>
        <p>the composer</p>
      </ComposerSlot>
    )

    expect(screen.queryByText('the composer')).toBeNull()
    expect(screen.getByText('This chat is read-only')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Stop' }))
    expect(onCancel).toHaveBeenCalledTimes(1)

    fireEvent.keyDown(window, { key: 'Escape' })
    expect(onCancel).toHaveBeenCalledTimes(2)

    // Unfocused split panes, inputs, and awaiting-input prompts must not cancel on Escape.
    view.rerender(
      <ComposerSlot busy empty={false} fallback={<p>loading</p>} focused={false} onCancel={onCancel}>
        <p>the composer</p>
      </ComposerSlot>
    )
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(onCancel).toHaveBeenCalledTimes(2)

    view.rerender(
      <ComposerSlot awaitingInput busy empty={false} fallback={<p>loading</p>} focused onCancel={onCancel}>
        <p>the composer</p>
      </ComposerSlot>
    )
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(onCancel).toHaveBeenCalledTimes(2)

    view.rerender(
      <ComposerSlot busy={false} empty={false} fallback={<p>loading</p>} onCancel={onCancel}>
        <p>the composer</p>
      </ComposerSlot>
    )

    expect(screen.queryByRole('button', { name: 'Stop' })).toBeNull()
  })

  it('defers limit-card experiment evaluation while a keep-alive tab is hidden', async () => {
    evaluate.mockResolvedValueOnce({ 'hidden-tab-offer': 'treatment' })
    setFreeTierNotices([trialEndedNotice({ ctaLabel: 'Upgrade plan', experiment: 'hidden-tab-offer' })], 'cloud-1')

    const view = render(
      <PaneVisibleContext value={false}>
        <ComposerSlot empty={false} fallback={<p>loading</p>} ownerConnectionId="cloud-1">
          <p>the composer</p>
        </ComposerSlot>
      </PaneVisibleContext>
    )

    expect(evaluate).not.toHaveBeenCalled()

    view.rerender(
      <PaneVisibleContext value>
        <ComposerSlot empty={false} fallback={<p>loading</p>} ownerConnectionId="cloud-1">
          <p>the composer</p>
        </ComposerSlot>
      </PaneVisibleContext>
    )

    await vi.waitFor(() => expect(evaluate).toHaveBeenCalledWith(['hidden-tab-offer']))
    expect(await screen.findByText('This chat is read-only')).toBeTruthy()
  })

  it('keeps a gated tray notice unread when it resolves while Notifications is open until marked read', async () => {
    evaluate.mockResolvedValueOnce({ 'tray-seen': 'treatment' })
    setFreeTierNotices([
      {
        id: 'tray-seen-row',
        placement: 'tray',
        title: 'Fresh experiment offer',
        ctaLabel: 'Upgrade plan',
        ctaUrl: PRICING,
        experiment: 'tray-seen'
      }
    ])

    const { container } = render(
      <MemoryRouter initialEntries={['/']}>
        <NotificationBell />
        <Routes>
          <Route element={null} path="*" />
        </Routes>
      </MemoryRouter>
    )

    fireEvent.click(screen.getByRole('button', { name: 'Notifications' }))
    const tray = screen.getByRole('dialog', { name: 'Notifications' })
    expect(await within(tray).findByText('Fresh experiment offer')).toBeTruthy()

    // Opening the tray never marks items read: closing preserves the unread badge until acknowledged.
    fireEvent.click(screen.getByRole('button', { name: /Notifications/ }))
    expect(container.querySelector('[data-slot="nav-unread-count"]')?.textContent).toBe('1')

    fireEvent.click(screen.getByRole('button', { name: /Notifications/ }))
    const reopened = screen.getByRole('dialog', { name: 'Notifications' })
    fireEvent.click(within(reopened).getByRole('button', { name: 'Mark all read' }))
    expect(container.querySelector('[data-slot="nav-unread-count"]')).toBeNull()
  })
})
