// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import {
  $dismissedFreeTierNoticeIds,
  $freeTierNotices,
  $limitCardFreeTierNotice,
  $trayFreeTierNotice,
  dismissFreeTierNotice,
  type FreeTierNotice,
  sanitizePortalNoticeUrl,
  setFreeTierNotices
} from './free-tier-notices'

const DISMISSED_KEY = 'hermes.desktop.freeTierNotices.dismissed.v1'
const PORTAL = 'https://portal.nousresearch.com'

function notice(overrides: Partial<FreeTierNotice> = {}): FreeTierNotice {
  return { id: 'notice-1', placement: 'tray', title: 'A free-tier note', ...overrides }
}

beforeEach(() => {
  window.localStorage.clear()
  $freeTierNotices.set([])
  $dismissedFreeTierNoticeIds.set([])
})

describe('sanitizePortalNoticeUrl', () => {
  it('accepts the Portal origin and its paths', () => {
    expect(sanitizePortalNoticeUrl(`${PORTAL}/welcome`)).toBe(`${PORTAL}/welcome`)
    expect(sanitizePortalNoticeUrl(`${PORTAL}/pricing?plan=pro`)).toBe('https://portal.nousresearch.com/pricing?plan=pro')
    expect(sanitizePortalNoticeUrl(PORTAL)).toBe('https://portal.nousresearch.com/')
    expect(sanitizePortalNoticeUrl(`${PORTAL}:443/welcome`)).toBe(`${PORTAL}/welcome`)
  })

  it.each([
    'http://portal.nousresearch.com/welcome',
    'blob:https://portal.nousresearch.com/trial',
    'https://user:pass@portal.nousresearch.com/welcome',
    'javascript:alert(1)',
    'data:text/html,hello',
    'https://evil.example/welcome',
    'https://portal.nousresearch.com.evil.example/welcome',
    'https://portal.nousresearch.com@evil.example/welcome',
    'not a url',
    ''
  ])('refuses %s', raw => {
    expect(sanitizePortalNoticeUrl(raw)).toBeNull()
  })

  it('treats an absent value as no link', () => {
    expect(sanitizePortalNoticeUrl(undefined)).toBeNull()
  })
})

describe('setFreeTierNotices', () => {
  it('starts empty and stays empty when nothing is provided', () => {
    expect($freeTierNotices.get()).toEqual([])
    setFreeTierNotices([])
    expect($freeTierNotices.get()).toEqual([])
    expect($trayFreeTierNotice.get()).toBeNull()
    expect($limitCardFreeTierNotice.get()).toBeNull()
  })

  it('drops expired notices and keeps future ones', () => {
    const now = Date.now()

    setFreeTierNotices([
      notice({ id: 'expired', expiresAt: now - 1 }),
      notice({ id: 'future', placement: 'limit_card', expiresAt: now + 60_000 }),
      notice({ id: 'no-expiry', placement: 'limit_card' })
    ])

    expect($freeTierNotices.get().map(entry => entry.id)).toEqual(['future', 'no-expiry'])
    expect($limitCardFreeTierNotice.get()?.id).toBe('future')
  })

  it('filters malformed entries and untrusted links while keeping the notice', () => {
    setFreeTierNotices([
      notice({ id: '', title: 'No id' }),
      notice({ id: 'no-title', title: '   ' }),
      notice({ id: 'bad-placement', placement: 'elsewhere' as FreeTierNotice['placement'] }),
      notice({ id: 'bad-link', ctaUrl: 'https://evil.example/welcome', ctaLabel: 'Open' })
    ])

    expect($freeTierNotices.get()).toEqual([
      { ctaLabel: 'Open', id: 'bad-link', placement: 'tray', title: 'A free-tier note' }
    ])
  })

  it('selects the first notice for a placement and trims text', () => {
    setFreeTierNotices([notice({ id: 'first', title: '  First  ' }), notice({ id: 'second' })])

    expect($freeTierNotices.get()).toHaveLength(2)
    expect($trayFreeTierNotice.get()).toMatchObject({ id: 'first', title: 'First' })
  })

  it('drops an exact duplicate', () => {
    setFreeTierNotices([notice({ id: 'same' }), notice({ id: 'same' })])

    expect($freeTierNotices.get()).toHaveLength(1)
  })
})

describe('the trial-ended notice fields (Figma 666:1406)', () => {
  it('keeps a validated tone, badge, compact copy and second action', () => {
    setFreeTierNotices([
      notice({
        id: 'trial-ended',
        placement: 'limit_card',
        tone: 'danger',
        badge: '  7-day free trial ended · Cloud Agent paused  ',
        compactTitle: '  This chat is read-only  ',
        compactBody: '  Your trial ended and your Cloud Agent is paused.  ',
        secondaryCtaLabel: '  Continue on local free model (Desktop)  ',
        secondaryCtaUrl: 'https://portal.nousresearch.com/desktop'
      })
    ])

    expect($limitCardFreeTierNotice.get()).toEqual({
      badge: '7-day free trial ended · Cloud Agent paused',
      compactBody: 'Your trial ended and your Cloud Agent is paused.',
      compactTitle: 'This chat is read-only',
      id: 'trial-ended',
      placement: 'limit_card',
      secondaryCtaLabel: 'Continue on local free model (Desktop)',
      secondaryCtaUrl: 'https://portal.nousresearch.com/desktop',
      title: 'A free-tier note',
      tone: 'danger'
    })
  })

  it.each(['neutral', 'warning', 'danger', 'success'] as const)('keeps the %s tone', tone => {
    setFreeTierNotices([notice({ tone })])

    expect($trayFreeTierNotice.get()?.tone).toBe(tone)
  })

  it('drops an unknown tone but keeps the notice', () => {
    setFreeTierNotices([notice({ id: 'bad-tone', tone: 'critical' as FreeTierNotice['tone'] })])

    expect($freeTierNotices.get()).toEqual([{ id: 'bad-tone', placement: 'tray', title: 'A free-tier note' }])
  })

  it('refuses a second action off the Portal origin', () => {
    setFreeTierNotices([
      notice({ secondaryCtaLabel: 'Continue locally', secondaryCtaUrl: 'https://evil.example/download' })
    ])

    expect($freeTierNotices.get()).toEqual([
      { id: 'notice-1', placement: 'tray', secondaryCtaLabel: 'Continue locally', title: 'A free-tier note' }
    ])
  })

  it('leaves every new field off a notice that only sends the original ones', () => {
    setFreeTierNotices([notice({ body: 'Body', ctaLabel: 'Open', ctaUrl: `${PORTAL}/pricing` })])

    expect($freeTierNotices.get()).toEqual([
      {
        body: 'Body',
        ctaLabel: 'Open',
        ctaUrl: `${PORTAL}/pricing`,
        id: 'notice-1',
        placement: 'tray',
        title: 'A free-tier note'
      }
    ])
  })

  it('treats blank new fields as absent', () => {
    setFreeTierNotices([
      notice({ badge: '   ', compactBody: '', compactTitle: '  ', secondaryCtaLabel: '', secondaryCtaUrl: '   ' })
    ])

    expect($freeTierNotices.get()).toEqual([{ id: 'notice-1', placement: 'tray', title: 'A free-tier note' }])
  })
})

describe('placement selectors', () => {
  it('picks the notice for each placement', () => {
    setFreeTierNotices([
      notice({ id: 'tray-note', placement: 'tray', title: 'Tray' }),
      notice({ id: 'limit-note', placement: 'limit_card', title: 'Limit' })
    ])

    expect($trayFreeTierNotice.get()?.title).toBe('Tray')
    expect($limitCardFreeTierNotice.get()?.title).toBe('Limit')
  })

  it('refuses the retired sidebar placement, so nothing renders its old card', () => {
    setFreeTierNotices([notice({ id: 'sidebar-note', placement: 'sidebar' as FreeTierNotice['placement'] })])

    expect($freeTierNotices.get()).toEqual([])
  })
})

describe('dismissal', () => {
  it('hides a dismissed notice and persists it', () => {
    setFreeTierNotices([notice({ id: 'dismiss-me' })])
    expect($trayFreeTierNotice.get()).not.toBeNull()

    dismissFreeTierNotice('dismiss-me')

    expect($trayFreeTierNotice.get()).toBeNull()
    expect($dismissedFreeTierNoticeIds.get()).toEqual(['dismiss-me'])
    expect(window.localStorage.getItem(DISMISSED_KEY)).toContain('dismiss-me')
  })

  it('keeps the most recent fifty ids', () => {
    for (let index = 0; index < 60; index += 1) {
      dismissFreeTierNotice(`notice-${index}`)
    }

    const dismissed = $dismissedFreeTierNoticeIds.get()
    expect(dismissed).toHaveLength(50)
    expect(dismissed[0]).toBe('notice-10')
    expect(dismissed.at(-1)).toBe('notice-59')
  })

  it('does not duplicate an id dismissed twice', () => {
    dismissFreeTierNotice('same')
    dismissFreeTierNotice('same')

    expect($dismissedFreeTierNoticeIds.get()).toEqual(['same'])
  })
})
