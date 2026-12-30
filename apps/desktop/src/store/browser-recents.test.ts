// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { recentPageUrl } from '@/lib/recent-page-url'

import {
  clearRecentPages,
  matchRecentPages,
  migrateBrowserDataForProfile,
  openedOrigin,
  type RecentPage,
  recordRecentPage,
  removeRecentPage
} from './browser-recents'

const KEY = 'hermes.desktop.browserRecents.'
const stored = (profile = 'default') => JSON.parse(window.localStorage.getItem(KEY + profile) ?? '[]') as RecentPage[]
const urls = (profile?: string) => stored(profile).map(page => page.url)

beforeEach(() => {
  window.localStorage.clear()
  vi.useFakeTimers({ now: new Date('2026-12-01T10:00:00Z') })
})

afterEach(() => vi.useRealTimers())

describe('recentPageUrl', () => {
  it.each([
    ['https://ada:hunter2@example.com/a', 'https://example.com/a'],
    ['https://example.com/s?q=tomato+soup&page=2', 'https://example.com/s?q=tomato+soup&page=2'],
    ['https://example.com/s?author=ada', 'https://example.com/s?author=ada'],
    ['https://example.com/doc#part-2', 'https://example.com/doc'],
    ['https://example.com/#/board/7', 'https://example.com/#/board/7'],
    ...['token=x', 'a=1&X-Amz-Signature=x', 'apiKey=x', 'PHPSESSID=x', 'code=x', 'sid=x', 'next=%2Fin%3Ftoken%3Dx',
      'v=eyJhbGciOiJIUzI1NiJ9.e30.x', 'r=9f86d081884c7d659a2feaa0c55ad015'].map(query => [
      `https://example.com/p?${query}`,
      'https://example.com/p'
    ]),
    ['https://example.com/#/in?token=x', 'https://example.com/']
  ])('keeps %s as %s', (raw, kept) => {
    expect(recentPageUrl(raw)).toBe(kept)
  })

  it.each([
    'about:blank',
    'file:///etc/hosts',
    'https://app.example.com/auth/callback?code=1',
    'https://app.example.com/signin-oidc',
    'https://app.example.com/?code=1&state=2',
    'https://app.example.com/#access_token=1',
    'not a url'
  ])('does not keep %s', raw => {
    expect(recentPageUrl(raw)).toBeNull()
  })
})

describe('recent pages', () => {
  it('counts a repeat visit once, per profile, and keeps the page title', () => {
    recordRecentPage('default', 'https://a.test/', 'Alpha')
    recordRecentPage('default', 'https://a.test/')
    recordRecentPage('work', 'https://w.test/')

    expect(stored()).toMatchObject([{ title: 'Alpha', url: 'https://a.test/', visits: 2 }])
    expect(urls('work')).toEqual(['https://w.test/'])
  })

  it('keeps a page another window added since this one last read', () => {
    recordRecentPage('default', 'https://a.test/')
    window.localStorage.setItem(KEY + 'default', JSON.stringify([...stored(), { at: 1, title: '', url: 'https://b.test/', visits: 1 }]))
    recordRecentPage('default', 'https://c.test/')

    expect(urls().sort()).toEqual(['https://a.test/', 'https://b.test/', 'https://c.test/'])
  })

  it('stays at 100 and drops the least used page, never the one just opened', () => {
    recordRecentPage('default', 'https://once.test/')

    for (let n = 0; n < 100; n++) {
      recordRecentPage('default', `https://busy.test/${n}`)
      recordRecentPage('default', `https://busy.test/${n}`)
    }

    recordRecentPage('default', 'https://new.test/')

    expect(urls()).toHaveLength(100)
    expect(urls()).toContain('https://new.test/')
    expect(urls()).not.toContain('https://once.test/')
  })

  it('matches every typed word in title or address, most used first', () => {
    recordRecentPage('default', 'https://garden.test/plan', 'Tomato beds')
    recordRecentPage('default', 'https://food.test/tomato', 'Soup')
    recordRecentPage('default', 'https://food.test/tomato', 'Soup')

    expect(matchRecentPages(stored(), 'TOMATO', 5).map(page => page.title)).toEqual(['Soup', 'Tomato beds'])
    expect(matchRecentPages(stored(), 'tomato garden', 5).map(page => page.title)).toEqual(['Tomato beds'])
    expect(matchRecentPages(stored(), ' ', 5)).toEqual([])
  })

  it('knows a host it opened, forgets on remove and clear, and follows a rename', () => {
    recordRecentPage('default', 'http://devbox/')
    recordRecentPage('default', 'https://a.test/')
    expect(openedOrigin('default', 'devbox')).toBe('http://devbox')

    removeRecentPage('default', 'http://devbox/')
    expect(openedOrigin('default', 'devbox')).toBeNull()

    migrateBrowserDataForProfile('default', 'work')
    expect([urls(), urls('work')]).toEqual([[], ['https://a.test/']])

    clearRecentPages('work')
    expect(window.localStorage.getItem(KEY + 'work')).toBeNull()
  })
})
