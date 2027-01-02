// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { recentPageUrl } from '@/lib/recent-page-url'
import type { SessionInfo } from '@/types/hermes'

import {
  clearRecentPages,
  clearRecentPagesForConnection,
  matchRecentPages,
  moveRecentPages,
  openedOrigin,
  type RecentPage,
  recentPagesOwner,
  recentPagesOwnerOfTab,
  recordRecentPage,
  removeRecentPage
} from './browser-recents'
import { dropProfileKeyedFamilies } from './profile-keyed-families'
import { $connection, $sessions } from './session'

const KEY = 'hermes.desktop.browserRecents.'
const stored = (profile = 'default') =>
  JSON.parse(window.localStorage.getItem(KEY + encodeURIComponent(profile)) ?? '[]') as RecentPage[]
const urls = (profile?: string) => stored(profile).map(page => page.url)

beforeEach(() => {
  window.localStorage.clear()
  vi.useFakeTimers({ now: new Date('2026-12-01T10:00:00Z') })
})

afterEach(() => {
  vi.useRealTimers()
  $sessions.set([])
  $connection.set(null)
})

describe('recentPageUrl', () => {
  it.each([
    ['https://ada:hunter2@example.com/a', 'https://example.com/a'],
    ['https://example.com/s?q=tomato+soup&page=2', 'https://example.com/s?q=tomato+soup&page=2'],
    ['https://example.com/s?author=ada', 'https://example.com/s?author=ada'],
    ['https://example.com/doc#part-2', 'https://example.com/doc'],
    ['https://example.com/#/board/7', 'https://example.com/#/board/7'],
    // Only the parameter named like a secret goes.
    ['https://example.com/p?a=1&X-Amz-Signature=x', 'https://example.com/p?a=1'],
    ['https://example.com/p?apiKey=x&b=%20c', 'https://example.com/p?b=%20c'],
    ['https://example.com/p?%73ig=x&a=1', 'https://example.com/p?a=1'],
    ['https://example.com/p?next=%2Fin%3Fsig%3Dx', 'https://example.com/p'],
    ...['PHPSESSID', 'code', 'sid', 'ticket', 'keyid'].map(name => [
      `https://example.com/p?${name}=x`,
      'https://example.com/p'
    ]),
    ['https://example.com/#/board?sig=x&tab=2', 'https://example.com/#/board?tab=2'],
    // An address with a random id is an ordinary page.
    ...[
      'https://docs.example.com/document/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/edit',
      'https://chat.example.com/c/67f3a1b2-88cc-8003-9d1e-2b7c4f5a6e70',
      'https://notes.example.com/Meeting-Notes-3fc2a613ac1b475d853d6f1be6dd9180',
      'https://video.example.com/watch?v=dQw4w9WgXcQ',
      'https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PLrAXtmErZgOeiKm4sgNOknGvNjby9efdf',
      'https://example.com/p?r=9f86d081884c7d659a2feaa0c55ad015',
      'https://example.com/authors?sort=presets&view=secretary',
      'https://example.com/#/docs/sessions/overview',
      'https://app.example.com/signin-oidc',
      'https://git.example.com/o/r/commit/9f86d081884c7d659a2feaa0c55ad015a3bf4f1b',
      'https://shop.example.com/authors/9f86d081884c7d65',
      // A page about such things, without a secret.
      'https://help.example.com/reset-password',
      'https://help.example.com/articles/how-to-reset-your-iphone15-password-in-2026',
      'https://example.com/unsubscribe',
      'https://example.com/download/v26.15.1/node-linux-x64',
      'https://example.com/docs/sessions/overview',
      'https://example.com/invite/friends'
    ].map(url => [url, url])
  ])('keeps %s as %s', (raw, kept) => {
    expect(recentPageUrl(raw)).toBe(kept)
  })

  it.each([
    'about:blank',
    'file:///etc/hosts',
    'https://app.example.com/auth/callback?code=1',
    'https://app.example.com/?code=1&state=2',
    'https://app.example.com/#access_token=1',
    'https://site.example/reset-password/3fc2a613-ac1b-475d-853d-6f1be6dd9180',
    'https://site.example/magic-link/QvUaCzR218r-95rTPqqvJjP82ohJlaG28',
    'https://site.example/download/signed/a77fcf9df25fe0d36120aee488127525/report.pdf',
    'https://site.example/accounts/reset/MQ/di11w2-ae1fcb7ee9a8aa10e635af6ea2ccaf40/',
    'https://site.example/users/passwordReset/a77fcf9df25fe0d36120aee488127525',
    'https://site.example/invite/x7Kp2QmR9d',
    'https://join.example/t/team/shared_invite/zt-2ab3cd4ef-Gh5IjK6lMn7',
    'https://site.example/verify-email/9f86d081884c7d659a2f',
    'https://site.example/confirm/hTqLwRzKpVbNmXcSdFgJ',
    'https://site.example/u/3fc2a613-ac1b-475d-853d-6f1be6dd9180/unsubscribe',
    'https://site.example/email/opt-out/3fc2a613ac1b475d853d6f1be6dd9180',
    'https://site.example/session/3fc2a613-ac1b-475d-853d-6f1be6dd9180',
    'https://site.example/api/token/9f86d081884c7d65',
    'https://site.example/recovery/ab12-cd34-ef56-gh78',
    'https://site.example/login/3fc2a613-ac1b-475d-853d-6f1be6dd9180',
    'https://site.example/page;jsessionid=1A2B3C',
    'https://site.example/v/eyJhbGciOiJIUzI1NiJ9.e30.sig',
    'https://site.example/%72eset/3fc2a613-ac1b-475d-853d-6f1be6dd9180',
    'https://site.example/#/reset-password/3fc2a613-ac1b-475d-853d-6f1be6dd9180',
    'https://site.example/#!/invite/x7Kp2QmR9d',
    'https://site.example/verify/482913',
    'https://site.example/invite/AbCdEfGh',
    'https://design.example.com/file/AbC123xYz987QwErTy/Login-screens',
    // Neutral names, and the word and the secret in different parts.
    'https://site.example/reset-password?t=a77fcf9df25fe0d36120aee4',
    'https://site.example/unsubscribe?u=9f86d081884c7d65',
    'https://site.example/invite?i=x7Kp2QmR9d',
    'https://site.example/magic-link?t=QvUaCzR218r95rTPqqvJjP82',
    'https://site.example/verify?482913',
    'https://site.example/invite#ABCDEF',
    'https://site.example/#/reset?t=a77fcf9df25fe0d36120aee4',
    'https://site.example/#!/invite?i=x7Kp2QmR9d',
    'https://site.example/reset-password/#/x7Kp2QmR9d',
    'https://site.example/u/3fc2a613-ac1b-475d-853d-6f1be6dd9180/#/unsubscribe',
    'https://site.example/#/auth/callback?t=x7Kp2QmR9d',
    'https://site.example/#/acs?t=x7Kp2QmR9d',
    // Any encoding, any number of times.
    'https://site.example/?%61ccess_token=abc',
    'https://site.example/#%61ccess_token=abc',
    'https://site.example/?%63ode=1&%73tate=2',
    'https://site.example/%2572eset%3Ft=abc',
    'https://site.example/?next=%252Freset%253Ft%253Dabc',
    'https://site.example/%72eset%ff?t=abc',
    ...['token=x', 'session=x', 'next=%2Fin%3Ftoken%3Dx', 'v=eyJhbGciOiJIUzI1NiJ9.e30.x'].map(
      query => `https://example.com/p?${query}`
    ),
    'https://example.com/#/in?token=x',
    'https://site.example/reset-password?token=x',
    'https://site.example/login/magic/1?key=fake',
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
    window.localStorage.setItem(
      KEY + 'default',
      JSON.stringify([...stored(), { at: 1, title: '', url: 'https://b.test/', visits: 1 }])
    )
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

    moveRecentPages('default', 'work')
    expect([urls(), urls('work')]).toEqual([[], ['https://a.test/']])

    clearRecentPages('work')
    expect(window.localStorage.getItem(KEY + 'work')).toBeNull()
  })
})

describe('whose pages', () => {
  const rows = [
    { connection_id: 'local', id: 'here', profile: 'default' },
    { connection_id: 'studio', id: 'there', profile: 'default' },
    { connection_id: 'studio', id: 'lab', profile: 'research' },
    { connection_id: 'studio-2', id: 'other', profile: 'default' }
  ] as SessionInfo[]

  const listOf = (session: string) => urls(recentPagesOwnerOfTab(session))

  beforeEach(() => {
    $sessions.set(rows)
    rows.forEach(({ id }) => recordRecentPage(recentPagesOwnerOfTab(id), `https://${id}.test/`))
  })

  it('keeps agents of one name on two machines apart', () => {
    expect(rows.map(({ id }) => listOf(id))).toEqual(rows.map(({ id }) => [`https://${id}.test/`]))
  })

  it('uses the machine the window is on for a chat not saved yet', () => {
    $connection.set({ connectionId: 'studio', mode: 'remote' } as HermesConnection)
    expect(urls(recentPagesOwnerOfTab(null))).toEqual(['https://there.test/'])

    $connection.set({ baseUrl: 'https://box.test', mode: 'remote' } as HermesConnection)
    expect(urls(recentPagesOwnerOfTab(null))).toEqual([])
  })

  it('clears a deleted agent on its own machine only', () => {
    dropProfileKeyedFamilies('research', { connectionId: 'studio', profile: 'research' })
    expect(listOf('lab')).toEqual([])

    dropProfileKeyedFamilies('default', { connectionId: 'studio', profile: 'default' })
    expect([listOf('there'), listOf('here')]).toEqual([[], ['https://here.test/']])
  })

  it('clears every agent of a removed machine, and no other', () => {
    clearRecentPagesForConnection('studio')

    expect(rows.map(({ id }) => listOf(id).length)).toEqual([1, 0, 0, 1])
  })

  it('moves a renamed agent on its own machine', () => {
    moveRecentPages(recentPagesOwner('research', 'studio'), recentPagesOwner('ops', 'studio'))

    expect(urls(recentPagesOwner('ops', 'studio'))).toEqual(['https://lab.test/'])
    expect([listOf('lab'), urls('ops')]).toEqual([[], []])
  })
})
