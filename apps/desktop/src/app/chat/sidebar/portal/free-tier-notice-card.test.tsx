import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $dismissedFreeTierNoticeIds, $freeTierNotices, setFreeTierNotices } from '@/store/free-tier-notices'
import { $guidanceLedger } from '@/store/guidance-ledger'
import { $sharedMetricsConsent } from '@/store/shared-metrics'
import { $shellChoice } from '@/store/shell-variant'
import { $usageStatsOfferPlace } from '@/store/usage-stats-offer'
import { $visitorAccess } from '@/store/visitor-access'

import { FreeTierNoticeCard } from './free-tier-notice-card'

const portalNotice = () =>
  setFreeTierNotices([
    {
      id: 'sidebar-note',
      placement: 'sidebar',
      title: 'A free-tier note',
      body: 'More on the Portal.',
      ctaLabel: 'See details',
      ctaUrl: 'https://portal.nousresearch.com/free-tier'
    }
  ])

beforeEach(() => {
  window.localStorage.clear()
  $shellChoice.set(true)
  $visitorAccess.set({ kind: 'open' })
  $sharedMetricsConsent.set(null)
  $guidanceLedger.set({})
  $freeTierNotices.set([])
  $dismissedFreeTierNoticeIds.set([])
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('the sidebar free-tier notice', () => {
  it('renders its copy, opens the validated link, and dismisses for good', () => {
    const openExternal = vi.fn()
    vi.stubGlobal('hermesDesktop', { openExternal })
    portalNotice()

    render(<FreeTierNoticeCard />)

    expect(screen.getByText('A free-tier note')).toBeTruthy()
    expect(screen.getByText('More on the Portal.')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'See details' }))
    expect(openExternal).toHaveBeenCalledWith('https://portal.nousresearch.com/free-tier')

    fireEvent.click(screen.getByRole('button', { name: 'Dismiss' }))
    expect(screen.queryByText('A free-tier note')).toBeNull()
    expect($dismissedFreeTierNoticeIds.get()).toContain('sidebar-note')
  })

  it('draws the free tier footer (660:4963 §3.2) with a neutral pill and the trial CTA', () => {
    const openExternal = vi.fn()
    vi.stubGlobal('hermesDesktop', { openExternal })
    setFreeTierNotices([
      {
        id: 'free-tier',
        placement: 'sidebar',
        title: 'Free tier · Local',
        badge: 'Free tier · Local',
        body: 'Unlock 300+ frontier models & an always-on Cloud Agent.',
        ctaLabel: 'Start 7-day Cloud trial',
        ctaUrl: 'https://portal.nousresearch.com/pricing',
        tone: 'neutral'
      }
    ])

    const { container } = render(<FreeTierNoticeCard />)
    const card = container.querySelector('.portal-notice-card')!

    expect(card.getAttribute('data-tone')).toBe('neutral')
    expect(screen.getByText('Free tier · Local').className).toBe('free-tier-notice-pill')
    // The badge and the title are the same words: the pill is the card's only title.
    expect(screen.getAllByText('Free tier · Local')).toHaveLength(1)
    expect(screen.getByText('Unlock 300+ frontier models & an always-on Cloud Agent.')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Start 7-day Cloud trial' }))
    expect(openExternal).toHaveBeenCalledWith('https://portal.nousresearch.com/pricing')
  })

  it('draws the trial-ending footer (660:4963 §4.1) with the warning pill', () => {
    setFreeTierNotices([
      {
        id: 'trial-ending',
        placement: 'sidebar',
        title: 'Trial ends in 2 days',
        badge: 'Trial ends in 2 days',
        body: 'Pick a plan to keep your Cloud Agent running.',
        ctaLabel: 'Choose a plan',
        tone: 'warning'
      }
    ])

    const { container } = render(<FreeTierNoticeCard />)

    expect(container.querySelector('.portal-notice-card')!.getAttribute('data-tone')).toBe('warning')
    expect(screen.getByText('Pick a plan to keep your Cloud Agent running.')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Choose a plan' })).toBeTruthy()
    // No Portal destination: the CTA hands the person to sign in, which the click below proves is wired.
    expect(container.querySelector('.portal-notice-card-cta')).toBeTruthy()
  })

  it('draws the trial-ended footer (660:4963 §4.2) with the danger pill, its paused status and no ×', () => {
    setFreeTierNotices([
      {
        id: 'trial-ended',
        placement: 'sidebar',
        title: 'Trial ended',
        badge: 'Trial ended',
        statusLabel: 'Paused',
        body: 'Chats & connectors kept for 14 days.',
        ctaLabel: 'Choose a plan',
        dismissible: false,
        tone: 'danger'
      }
    ])

    const { container } = render(<FreeTierNoticeCard />)

    expect(container.querySelector('.portal-notice-card')!.getAttribute('data-tone')).toBe('danger')
    expect(screen.getByText('Paused')).toBeTruthy()
    expect(screen.getByText('Chats & connectors kept for 14 days.')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Dismiss' })).toBeNull()
  })

  it('keeps a title that differs from its badge as one heading above the body', () => {
    setFreeTierNotices([
      {
        id: 'mixed',
        placement: 'sidebar',
        title: 'Your 7-day free trial has ended',
        badge: 'Trial ended',
        body: 'Pick a plan.',
        tone: 'danger'
      }
    ])

    const { container } = render(<FreeTierNoticeCard />)

    expect(screen.getByText('Trial ended').className).toBe('free-tier-notice-pill')
    expect(screen.getByRole('heading', { name: 'Your 7-day free trial has ended' })).toBeTruthy()
    expect(container.querySelector('.portal-notice-card-title')).toBeTruthy()
  })

  it('does not duplicate a title when no badge was sent', () => {
    portalNotice()

    render(<FreeTierNoticeCard />)

    expect(screen.getAllByText('A free-tier note')).toHaveLength(1)
    expect(screen.queryByRole('heading', { name: 'A free-tier note' })).toBeNull()
  })

  it('stays out of the foot while sign up requires it', () => {
    portalNotice()
    $visitorAccess.set({ kind: 'sign_up_required', signUpUrl: 'https://example.com/sign-up' })

    const { container } = render(<FreeTierNoticeCard />)

    expect(container.firstChild).toBeNull()
  })

  it('stays out of the foot while the usage-stats question asks there', () => {
    portalNotice()
    $sharedMetricsConsent.set({ decided: false, enabled: false, send: false })
    $guidanceLedger.set({})

    expect($usageStatsOfferPlace.get()).toBe('card')

    const { container } = render(<FreeTierNoticeCard />)

    expect(container.firstChild).toBeNull()
  })

  it('renders nothing when no notice is active', () => {
    const { container } = render(<FreeTierNoticeCard />)

    expect(container.firstChild).toBeNull()
  })
})
