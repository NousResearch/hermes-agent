// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import {
  $dismissedFreeTierNoticeIds,
  $freeTierNoticeClock,
  $freeTierNoticeConnectionId,
  $freeTierNotices,
  $limitCardFreeTierNotice,
  $trayFreeTierNotice,
  dismissFreeTierNotice,
  type FreeTierNotice,
  limitCardNoticeForOwner,
  sanitizePortalNoticeUrl,
  setFreeTierNotices
} from './free-tier-notices'

const PORTAL = 'https://portal.nousresearch.com'

function notice(overrides: Partial<FreeTierNotice> = {}): FreeTierNotice {
  return { id: 'notice-1', placement: 'tray', title: 'A free-tier note', ...overrides }
}

beforeEach(() => {
  window.localStorage.clear()
  setFreeTierNotices([])
  $freeTierNoticeConnectionId.set(null)
  $freeTierNoticeClock.set(Date.now())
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
  it('hides a dismissed notice and persists its placement-scoped key', () => {
    setFreeTierNotices([notice({ id: 'dismiss-me' })])
    expect($trayFreeTierNotice.get()).not.toBeNull()

    dismissFreeTierNotice({ id: 'dismiss-me', placement: 'tray' })

    expect($trayFreeTierNotice.get()).toBeNull()
    expect($dismissedFreeTierNoticeIds.get()).toEqual(['tray:dismiss-me'])
  })

  it('dismisses only the placement it names when both carry the same id', () => {
    setFreeTierNotices([
      notice({ id: 'trial-ended', placement: 'tray', title: 'Tray' }),
      notice({ id: 'trial-ended', placement: 'limit_card', title: 'Limit' })
    ])

    dismissFreeTierNotice({ id: 'trial-ended', placement: 'tray' })

    expect($trayFreeTierNotice.get()).toBeNull()
    expect($limitCardFreeTierNotice.get()?.title).toBe('Limit')
  })

  it('never suppresses a notice that says dismissible: false', () => {
    setFreeTierNotices([notice({ id: 'pinned', dismissible: false })])

    dismissFreeTierNotice({ id: 'pinned', placement: 'tray' })

    expect($trayFreeTierNotice.get()?.id).toBe('pinned')
  })

  it('keeps the most recent fifty keys', () => {
    for (let index = 0; index < 60; index += 1) {
      dismissFreeTierNotice({ id: `notice-${index}`, placement: 'tray' })
    }

    const dismissed = $dismissedFreeTierNoticeIds.get()
    expect(dismissed).toHaveLength(50)
    expect(dismissed[0]).toBe('tray:notice-10')
    expect(dismissed.at(-1)).toBe('tray:notice-59')
  })

  it('does not duplicate a key dismissed twice', () => {
    dismissFreeTierNotice({ id: 'same', placement: 'tray' })
    dismissFreeTierNotice({ id: 'same', placement: 'tray' })

    expect($dismissedFreeTierNoticeIds.get()).toEqual(['tray:same'])
  })
})

describe('owner scoping', () => {
  it('offers the limit card only to a chat on the backend that sent it', () => {
    setFreeTierNotices([notice({ id: 'trial-ended', placement: 'limit_card' })], 'cloud-1')

    expect(limitCardNoticeForOwner('cloud-1').get()?.id).toBe('trial-ended')
    expect(limitCardNoticeForOwner('local').get()).toBeNull()
  })

  it('matches when both sides are the active/default connection', () => {
    setFreeTierNotices([notice({ id: 'trial-ended', placement: 'limit_card' })], null)

    expect(limitCardNoticeForOwner(undefined).get()?.id).toBe('trial-ended')
    expect(limitCardNoticeForOwner('').get()?.id).toBe('trial-ended')
    expect(limitCardNoticeForOwner('cloud-1').get()).toBeNull()
  })

  it('records the connection that supplied the list and clears it with an empty one', () => {
    setFreeTierNotices([notice({ id: 'trial-ended', placement: 'limit_card' })], 'cloud-1')
    expect($freeTierNoticeConnectionId.get()).toBe('cloud-1')

    setFreeTierNotices([])

    expect($freeTierNoticeConnectionId.get()).toBeNull()
  })
})

describe('expiry clock', () => {
  it('retires an expired notice when the clock crosses its expiry', () => {
    const now = Date.now()

    setFreeTierNotices([notice({ id: 'timed', placement: 'limit_card', expiresAt: now + 1_000 })])
    expect($limitCardFreeTierNotice.get()?.id).toBe('timed')

    // A store write is not required: the timer moves the clock the selectors read.
    $freeTierNoticeClock.set(now + 1_001)

    expect($limitCardFreeTierNotice.get()).toBeNull()
  })
})
