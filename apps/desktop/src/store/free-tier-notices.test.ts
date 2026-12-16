// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import {
  $dismissedFreeTierNoticeIds,
  $freeTierNoticeClock,
  $freeTierNoticeConnectionId,
  $freeTierNotices,
  $limitCardFreeTierNotice,
  $trayFreeTierNotice,
  dismissFreeTierNotice,
  filterNoticesByExperiments,
  type FreeTierNotice,
  freeTierNoticeDismissKey,
  limitCardNoticeForOwner,
  sanitizeFreeTierNotices,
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

describe('experiment-gated notices', () => {
  const evaluate = (variants: Record<string, string>) => async () => variants

  it('sanitizes and keeps experiment identifiers', () => {
    setFreeTierNotices([
      notice({ id: 'gated', experiment: '  trial-banner  ', experimentVariant: '  treatment  ' })
    ])

    expect($freeTierNotices.get()).toEqual([
      {
        experiment: 'trial-banner',
        experimentVariant: 'treatment',
        id: 'gated',
        placement: 'tray',
        title: 'A free-tier note'
      }
    ])
  })

  it('treats blank experiment fields as absent', () => {
    setFreeTierNotices([notice({ experiment: '   ', experimentVariant: '' })])

    expect($freeTierNotices.get()).toEqual([{ id: 'notice-1', placement: 'tray', title: 'A free-tier note' }])
  })

  it('never evaluates when no notice carries a cohort key', async () => {
    const evaluator = vi.fn(evaluate({ control: 'control' }))
    const plain = [notice({ id: 'plain' })]

    await expect(filterNoticesByExperiments(plain, evaluator)).resolves.toEqual(plain)
    await expect(filterNoticesByExperiments([], evaluator)).resolves.toEqual([])
    expect(evaluator).not.toHaveBeenCalled()
  })

  it('evaluates every unique key once, batched', async () => {
    const evaluator = vi.fn(evaluate({ 'key-a': 'a', 'key-b': 'b' }))
    const notices = [
      notice({ id: 'a1', experiment: 'key-a' }),
      notice({ id: 'b1', experiment: 'key-b' }),
      notice({ id: 'a2', experiment: 'key-a', experimentVariant: 'a' }),
      notice({ id: 'plain' })
    ]

    const kept = await filterNoticesByExperiments(notices, evaluator)

    expect(evaluator).toHaveBeenCalledTimes(1)
    expect(evaluator).toHaveBeenCalledWith(['key-a', 'key-b'])
    expect(kept.map(entry => entry.id)).toEqual(['a1', 'b1', 'a2', 'plain'])
  })

  it('keeps only the ordinary experience on control', async () => {
    const evaluator = vi.fn(evaluate({ 'key-a': 'control', 'key-b': 'control' }))
    const notices = [
      notice({ id: 'treatment', experiment: 'key-a' }),
      notice({ id: 'variant', experiment: 'key-b', experimentVariant: 'a' }),
      notice({ id: 'plain' })
    ]

    expect((await filterNoticesByExperiments(notices, evaluator)).map(entry => entry.id)).toEqual(['plain'])
  })

  it('falls back to the ordinary experience when evaluation rejects', async () => {
    const evaluator = vi.fn(async () => {
      throw new Error('offline')
    })
    const notices = [notice({ id: 'treatment', experiment: 'key-a' }), notice({ id: 'plain' })]

    await expect(filterNoticesByExperiments(notices, evaluator)).resolves.toEqual([notice({ id: 'plain' })])
  })

  it('treats an unknown or missing variant as control', async () => {
    const evaluator = vi.fn(async () => ({ 'key-a': '' }) as Record<string, string>)
    const notices = [
      notice({ id: 'any-treatment', experiment: 'key-a' }),
      notice({ id: 'variant-a', experiment: 'key-b', experimentVariant: 'a' })
    ]

    await expect(filterNoticesByExperiments(notices, evaluator)).resolves.toEqual([])
  })

  it('selects the assigned variant when variants share a placement', async () => {
    const notices = [
      notice({ id: 'variant-a', placement: 'limit_card', experiment: 'trial-copy', experimentVariant: 'a' }),
      notice({ id: 'variant-b', placement: 'limit_card', experiment: 'trial-copy', experimentVariant: 'b' }),
      notice({ id: 'plain', placement: 'tray' })
    ]

    const keepA = await filterNoticesByExperiments(notices, evaluate({ 'trial-copy': 'a' }))
    expect(keepA.map(entry => entry.id)).toEqual(['variant-a', 'plain'])

    const keepB = await filterNoticesByExperiments(notices, evaluate({ 'trial-copy': 'b' }))
    expect(keepB.map(entry => entry.id)).toEqual(['variant-b', 'plain'])

    const keepControl = await filterNoticesByExperiments(notices, evaluate({ 'trial-copy': 'control' }))
    expect(keepControl.map(entry => entry.id)).toEqual(['plain'])
  })

  it('does not evaluate a cohort key whose only notice the person put away', async () => {
    const evaluator = vi.fn(evaluate({ 'key-a': 'a' }))
    const putAway = new Set([freeTierNoticeDismissKey(notice({ id: 'gated' }))])

    const kept = await filterNoticesByExperiments(
      [notice({ id: 'gated', experiment: 'key-a' })],
      evaluator,
      putAway
    )

    expect(evaluator).not.toHaveBeenCalled()
    expect(kept).toEqual([notice({ id: 'gated', experiment: 'key-a' })])
  })

  it('preserves distinct variants sharing a logical (placement, id) through sanitization', async () => {
    const raw = [
      notice({ id: 'trial-limit', placement: 'limit_card', title: 'Variant A', experiment: 'trial-copy', experimentVariant: 'a' }),
      notice({ id: 'trial-limit', placement: 'limit_card', title: 'Variant B', experiment: 'trial-copy', experimentVariant: 'b' })
    ]

    const sanitized = sanitizeFreeTierNotices(raw)
    expect(sanitized).toHaveLength(2)

    const keepB = await filterNoticesByExperiments(sanitized, evaluate({ 'trial-copy': 'b' }))
    expect(keepB.map(entry => entry.title)).toEqual(['Variant B'])

    setFreeTierNotices(sanitized)
    expect($freeTierNotices.get().map(entry => entry.title)).toEqual(['Variant A'])
  })
})
