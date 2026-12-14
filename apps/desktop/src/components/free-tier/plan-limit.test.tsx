import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { ChatRuntimeBoundary } from '@/app/chat'
import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'
import { stubThreadEnvironment } from '@/components/assistant-ui/test-utils'
import { Thread } from '@/components/assistant-ui/thread'
import { en } from '@/i18n/en'
import { toChatMessages } from '@/lib/chat-messages'
import { fmtClock } from '@/lib/time'
import { $dismissedFreeTierNoticeIds, $freeTierNotices, setFreeTierNotices } from '@/store/free-tier-notices'
import { $gateway } from '@/store/gateway'

import { FreePlanLimitStrip } from './plan-limit'

const copy = en.freePlanLimit
const orgId = 'org-test'
const portal = `https://portal.nousresearch.com/manage-subscription?org_id=${orgId}`
const sessionId = 'limit-session'
const prompt = 'Research these competitors and provide a summary.'

beforeEach(stubThreadEnvironment)

afterEach(() => {
  cleanup()
  $freeTierNotices.set([])
  $dismissedFreeTierNoticeIds.set([])
  $gateway.set(null)
  vi.unstubAllGlobals()
})

function mount(resetsAt?: number) {
  const free = { ok: true, logged_in: true, org_id: orgId, paid_plan: false }
  const subscription = vi.fn().mockResolvedValue(free)
  const openExternal = vi.fn()
  vi.stubGlobal('hermesDesktop', { openExternal })
  $gateway.set({ request: subscription } as never)

  const messages = toChatMessages([
    { role: 'user', content: prompt, timestamp: 1 },
    {
      role: 'assistant',
      content: 'Your request was not processed. Send it again if you still want me to carry it out.',
      display_kind: 'failed_turn',
      display_metadata: {
        error: 'HTTP 429: free model limit',
        error_surface: {
          billing_url: portal, code: 'free_plan_limit', layer: 'provider', org_id: orgId, resets_at: resetsAt, retryable: true
        }
      },
      timestamp: 2
    }
  ])

  const view = {
    ...PRIMARY_SESSION_VIEW,
    $busy: atom(false),
    $messages: atom(messages),
    $runtimeId: atom<string | null>(sessionId),
    $storedId: atom<string | null>('stored-limit-session')
  }

  const reload = vi.fn().mockResolvedValue(undefined)
  render(
    <SessionViewProvider value={view}>
      <ChatRuntimeBoundary
        busy={false}
        onCancel={vi.fn()}
        onEdit={vi.fn()}
        onReload={reload}
        onThreadMessagesChange={vi.fn()}
        suppressMessages={false}
      >
        <Thread sessionId={sessionId} />
        <FreePlanLimitStrip sessionId={sessionId} />
        <FreePlanLimitStrip sessionId="other-session" />
      </ChatRuntimeBoundary>
    </SessionViewProvider>
  )

  return { openExternal, reload, subscription }
}

it('opens the same portal from the thread and strip without inventing an unknown reset time', async () => {
  const { openExternal } = mount()
  expect(await screen.findByText(copy.body(null))).toBeTruthy()
  expect(screen.getByText(copy.title)).toBeTruthy()
  expect(screen.getByText(copy.status(null))).toBeTruthy()
  expect(screen.queryByRole('button', { name: copy.sendWhenResets })).toBeNull()
  expect(screen.queryByText(/HTTP 429/)).toBeNull()
  expect(screen.queryByText(/Your request was not processed/)).toBeNull()

  const links = screen.getAllByRole('link', { name: copy.viewPlans })
  expect(links).toHaveLength(2)

  for (const link of links) {
    expect(link.getAttribute('href')).toBe(portal)
    fireEvent.click(link)
  }

  expect(openExternal.mock.calls).toEqual([[portal], [portal]])
})

it('can cancel a scheduled send, and offers the original prompt after upgrade instead of sending twice', async () => {
  const resetsAt = Math.floor(Date.now() / 1000) + 600
  const clock = fmtClock.format(resetsAt * 1000)
  const { reload, subscription } = mount(resetsAt)
  expect(await screen.findByText(copy.body(clock))).toBeTruthy()
  expect(screen.getByText(copy.status(clock))).toBeTruthy()

  const schedule = () => fireEvent.click(screen.getByRole('button', { name: copy.sendWhenResets }))
  schedule()
  expect(screen.getByText(copy.sendsAt(clock))).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: en.common.cancel }))
  expect(screen.queryByText(copy.sendsAt(clock))).toBeNull()
  schedule()

  subscription.mockResolvedValue({
    logged_in: true,
    ok: true,
    org_id: orgId,
    paid_plan: true
  })
  act(() => {
    window.dispatchEvent(new Event('focus'))
  })
  expect(await screen.findByText(copy.welcomeBack)).toBeTruthy()
  expect(screen.queryByText(copy.status(clock))).toBeNull()
  expect(screen.queryByText(copy.title)).toBeNull()
  expect(screen.getByText(prompt)).toBeTruthy()
  expect(reload).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('button', { name: copy.sendPrompt }))
  await waitFor(() => expect(reload).toHaveBeenCalledTimes(1))
})

it('renders a limit-card notice and sends its validated link to the OS browser', async () => {
  setFreeTierNotices([
    {
      id: 'limit-note',
      placement: 'limit_card',
      title: 'A free-tier note',
      body: 'More on the Portal.',
      ctaLabel: 'See details',
      ctaUrl: 'https://portal.nousresearch.com/free-tier'
    }
  ])

  const { openExternal } = mount()

  expect(await screen.findByText('A free-tier note')).toBeTruthy()
  expect(screen.getByText('More on the Portal.')).toBeTruthy()

  const link = screen.getByRole('link', { name: 'See details' })
  expect(link.getAttribute('href')).toBe('https://portal.nousresearch.com/free-tier')
  fireEvent.click(link)
  expect(openExternal).toHaveBeenCalledWith('https://portal.nousresearch.com/free-tier')
})

it('falls back to the default plan copy and link when the notice link is untrusted', async () => {
  setFreeTierNotices([
    { id: 'limit-note', placement: 'limit_card', title: 'A free-tier note', ctaUrl: 'https://evil.example/free-tier' }
  ])

  mount()

  expect(await screen.findByText('A free-tier note')).toBeTruthy()
  expect(screen.getByText(copy.body(null))).toBeTruthy()

  const links = screen.getAllByRole('link', { name: copy.viewPlans })
  expect(links).toHaveLength(2)

  for (const link of links) {
    expect(link.getAttribute('href')).toBe(portal)
  }
})

it('draws the trial-ended card (660:4963 §4.2) with its pill, headline, body and both actions', async () => {
  setFreeTierNotices([
    {
      id: 'trial-ended',
      placement: 'limit_card',
      tone: 'danger',
      badge: '7-day free trial ended · Cloud Agent paused',
      title: 'Your 7-day free trial has ended',
      body: 'Your Cloud Agent is paused — all chats, routines, memory, and connected apps are safely kept for 14 days.',
      ctaLabel: 'Choose a plan',
      ctaUrl: 'https://portal.nousresearch.com/pricing',
      secondaryCtaLabel: 'Continue on local free model (Desktop)',
      secondaryCtaUrl: 'https://portal.nousresearch.com/desktop'
    }
  ])

  const { openExternal } = mount()

  const card = (await screen.findByText('Your 7-day free trial has ended')).closest('.free-tier-plan-notice')!
  expect(card.getAttribute('data-tone')).toBe('danger')
  expect(card.hasAttribute('data-free-tier-notice')).toBe(true)
  expect(screen.getByText('7-day free trial ended · Cloud Agent paused').className).toBe('free-tier-notice-pill')
  expect(
    screen.getByText(
      'Your Cloud Agent is paused — all chats, routines, memory, and connected apps are safely kept for 14 days.'
    )
  ).toBeTruthy()

  const primary = screen.getByRole('link', { name: 'Choose a plan' })
  const secondary = screen.getByRole('link', { name: 'Continue on local free model (Desktop)' })
  expect(primary.getAttribute('href')).toBe('https://portal.nousresearch.com/pricing')
  expect(secondary.getAttribute('href')).toBe('https://portal.nousresearch.com/desktop')

  fireEvent.click(secondary)
  expect(openExternal).toHaveBeenCalledWith('https://portal.nousresearch.com/desktop')
})

it('puts the notice away from its second action when it has no Portal destination', async () => {
  setFreeTierNotices([
    {
      id: 'trial-ended',
      placement: 'limit_card',
      tone: 'danger',
      badge: 'Trial ended',
      title: 'Your 7-day free trial has ended',
      body: 'Pick a plan to wake it right back up.',
      ctaLabel: 'Choose a plan',
      secondaryCtaLabel: 'Continue on local free model (Desktop)'
    }
  ])

  mount()

  const secondary = await screen.findByRole('button', { name: 'Continue on local free model (Desktop)' })
  expect(screen.queryByRole('link', { name: 'Continue on local free model (Desktop)' })).toBeNull()

  fireEvent.click(secondary)

  expect(await screen.findByText(copy.title)).toBeTruthy()
  expect(screen.queryByText('Your 7-day free trial has ended')).toBeNull()
  expect($dismissedFreeTierNoticeIds.get()).toContain('trial-ended')
  // The person is back on the standard card, with its own button still wired to the plans page.
  expect(screen.getAllByRole('link', { name: copy.viewPlans }).length).toBeGreaterThanOrEqual(1)
})

it('keeps the error system card exactly as it was when no notice is active', async () => {
  mount()

  expect(await screen.findByText(copy.body(null))).toBeTruthy()
  expect(screen.getByText(copy.title).closest('.free-plan-limit-card')).toBeTruthy()
  expect(screen.queryByRole('button', { name: 'Continue on local free model (Desktop)' })).toBeNull()
  expect(screen.queryByText('Your 7-day free trial has ended')).toBeNull()
})
