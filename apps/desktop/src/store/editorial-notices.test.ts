// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import {
  $editorialListed,
  $editorialNotices,
  $editorialUnseen,
  clearEditorialNotices,
  dismissEditorialNotice,
  editorialNoticeGlyph,
  markAllEditorialSeen,
  markEditorialNoticeSeen,
  sanitizeEditorialNotice,
  sanitizeEditorialNoticeUrl,
  setEditorialNotices
} from './editorial-notices'
import { sanitizePortalNoticeUrl } from './free-tier-notices'
import { $trayCleared, $traySeen, trayToken } from './notification-tray'

beforeEach(() => {
  window.localStorage.clear()
  $traySeen.set([])
  $trayCleared.set([])
  clearEditorialNotices()
})

const notice = (overrides: Record<string, unknown> = {}) => ({
  category: 'article',
  headline: 'A field guide to agents',
  id: 'guide',
  section: 'from-hermes',
  ...overrides
})

describe('editorial links', () => {
  it.each([
    'https://nousresearch.com/blog',
    'https://www.nousresearch.com/blog',
    'https://hermesagent.com/blog/guide',
    'https://docs.hermesagent.com/guide',
    'https://x.com/nousresearch',
    'https://twitter.com/nousresearch',
    'https://github.com/NousResearch',
    'https://discord.gg/hermes',
    'https://discord.com/invite/hermes'
  ])('allows %s', url => {
    expect(sanitizeEditorialNoticeUrl(url)).toBe(new URL(url).toString())
  })

  it.each([
    'javascript:alert(1)',
    'data:text/html,<script>alert(1)</script>',
    'http://nousresearch.com/blog',
    'https://user:pass@hermesagent.com/blog',
    'https://nousresearch.com.evil.example/blog',
    'https://github.com.evil.example/NousResearch',
    'https://evil.example/hermes',
    'https://constructor/x',
    'https://__proto__/x',
    'https://nousresearch.com:8443/',
    '//hermesagent.com/blog',
    'not a url'
  ])('refuses %s', url => {
    expect(sanitizeEditorialNoticeUrl(url)).toBeNull()
  })

  it('keeps sanitizePortalNoticeUrl strictly Portal-only for the #167739 notices', () => {
    expect(sanitizePortalNoticeUrl('https://portal.nousresearch.com/pricing')).toBe(
      'https://portal.nousresearch.com/pricing'
    )
    expect(sanitizePortalNoticeUrl('https://hermesagent.com/blog/guide')).toBeNull()
    expect(sanitizePortalNoticeUrl('https://portal.nousresearch.com.evil.example/pricing')).toBeNull()
    expect(sanitizePortalNoticeUrl('javascript:alert(1)')).toBeNull()
  })
})

describe('sanitizing a delivery', () => {
  it('keeps the safe fields and drops missing optionals', () => {
    expect(
      sanitizeEditorialNotice({
        category: 'intro',
        headline: '  Meet Hermes  ',
        id: 'intro-1',
        publishedAt: '2026-12-01T09:00:00Z',
        sourceLabel: '  Hermes blog ',
        summary: 'A short line'
      })
    ).toEqual({
      category: 'intro',
      headline: 'Meet Hermes',
      id: 'intro-1',
      publishedAt: '2026-12-01T09:00:00.000Z',
      section: 'from-hermes',
      sourceLabel: 'Hermes blog',
      summary: 'A short line'
    })
  })

  it('drops an unsafe link but keeps the card copy', () => {
    const clean = sanitizeEditorialNotice(
      notice({ cta: { destination: 'https://evil.example/steal', label: 'Read more' } })
    )

    expect(clean?.headline).toBe('A field guide to agents')
    expect(clean?.cta).toBeUndefined()
  })

  it('refuses a notice without a stable id or headline', () => {
    expect(sanitizeEditorialNotice({ id: 'x' })).toBeNull()
    expect(sanitizeEditorialNotice({ headline: 'No id' })).toBeNull()
  })

  it('keeps internal routes and marks external actions', () => {
    expect(sanitizeEditorialNotice(notice({ cta: { destination: '/routines', label: 'Open routines' } }))?.cta).toEqual(
      {
        destination: '/routines',
        external: false,
        label: 'Open routines'
      }
    )
    expect(
      sanitizeEditorialNotice(
        notice({ cta: { destination: 'https://hermesagent.com/blog/guide', external: true, label: 'Read' } })
      )?.cta
    ).toMatchObject({ external: true })
  })
})

describe('the editorial delivery', () => {
  it('keeps one card per stable id', () => {
    setEditorialNotices([notice({ headline: 'First copy' }), notice({ headline: 'Second copy' })])
    expect($editorialNotices.get()).toHaveLength(1)
    expect($editorialNotices.get()[0]?.headline).toBe('Second copy')
  })

  it('is unread until read, and Mark all read clears the count', () => {
    setEditorialNotices([notice()])
    expect([...$editorialUnseen.get()]).toEqual(['guide'])
    expect($editorialListed.get()).toHaveLength(1)

    markEditorialNoticeSeen('guide')
    expect($editorialUnseen.get().size).toBe(0)

    setEditorialNotices([notice({ headline: 'Second copy' })])
    expect($editorialUnseen.get().size).toBe(0)

    setEditorialNotices([notice({ id: 'next' })])
    markAllEditorialSeen()
    expect($editorialUnseen.get().size).toBe(0)
  })

  it('never resets read state when the same id is delivered again', () => {
    setEditorialNotices([notice()])
    markEditorialNoticeSeen('guide')

    // A fresh delivery with new copy keeps the stable ledger token.
    setEditorialNotices([notice({ headline: 'Updated copy' })])

    expect($editorialUnseen.get().size).toBe(0)
    expect($traySeen.get()).toContain(trayToken('guide', 'published'))
  })

  it('dismisses one card for this browser without touching its neighbour', () => {
    setEditorialNotices([notice(), notice({ id: 'other', headline: 'Another note' })])

    dismissEditorialNotice('guide')
    expect($editorialListed.get().map(entry => entry.id)).toEqual(['other'])
    expect($editorialUnseen.get().has('other')).toBe(true)
    expect($trayCleared.get()).toContain(trayToken('guide', 'published'))
  })
})

describe('editorial badges', () => {
  it.each([
    ['update', 'refresh'],
    ['cloud', 'cloud'],
    ['code', 'code'],
    ['intro', 'leaf'],
    ['feedback', 'comment'],
    ['article', 'book-open']
  ] as const)('maps %s to %s', (category, glyph) => {
    expect(editorialNoticeGlyph(category)).toBe(glyph)
  })

  it('falls back to a neutral message badge for an unknown type', () => {
    expect(editorialNoticeGlyph('mystery')).toBe('message')
  })
})
