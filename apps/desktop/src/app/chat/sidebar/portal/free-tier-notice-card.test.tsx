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

    expect(screen.getByText('More on the Portal.')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'See details' }))
    expect(openExternal).toHaveBeenCalledWith('https://portal.nousresearch.com/free-tier')

    fireEvent.click(screen.getByRole('button', { name: 'Dismiss' }))
    expect(screen.queryByText('A free-tier note')).toBeNull()
    expect($dismissedFreeTierNoticeIds.get()).toContain('sidebar-note')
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
