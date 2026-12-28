// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $connection } from '@/store/session'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { installBrowserDesktopBridge } from './browser-desktop-bridge'

type ServedWindow = Window & { __HERMES_DASHBOARD_PROFILE__?: string; hermesDesktop?: Window['hermesDesktop'] }

const win = window as unknown as ServedWindow

// The gateway's own caps (hermes_cli/web_routers/profiles.py): the batched sidebar reads at most 500
// recents per profile and has no offset; the per-slice list pages by offset, 500 rows a page.
const SERVER_CAP = 500

function stubGateway(chats: Record<string, number>) {
  const rows = (profile: string) =>
    Array.from({ length: chats[profile] }, (_, n) => ({
      id: `${profile}-${n}`,
      last_active: 1_000_000 - n,
      profile,
      title: `${profile} ${n}`
    }))

  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: URL) => {
      const params = url.searchParams
      const limit = Number(params.get('limit') ?? params.get('recents_limit'))

      if (url.pathname.endsWith('/api/profiles/sessions/sidebar')) {
        const cap = Math.min(limit, SERVER_CAP)
        const recents = Object.keys(chats).flatMap(profile => rows(profile).slice(0, cap))
        const truncated = Object.fromEntries(Object.keys(chats).map(profile => [profile, chats[profile] >= cap]))

        return Response.json({
          recents: { profiles_truncated: truncated, sessions: recents },
          cron: { sessions: [] },
          messaging: { sessions: [] }
        })
      }

      if (url.pathname.endsWith('/api/profiles/sessions')) {
        if (limit > SERVER_CAP) {
          return Response.json({ detail: 'limit too large' }, { status: 422 })
        }

        const offset = Number(params.get('offset') ?? 0)
        const all = rows(params.get('profile') ?? '')

        return Response.json({ sessions: all.slice(offset, offset + limit), total: all.length })
      }

      return Response.json({})
    })
  )
}

afterEach(() => {
  delete win.__HERMES_DASHBOARD_PROFILE__
  clearWebappSession()
  Reflect.deleteProperty(win, 'hermesDesktop')
  document.documentElement.removeAttribute('data-hermes-desktop-host')
  $connection.set(null)
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('a Webapp sidebar read', () => {
  // Load more past the gateway's 500-row sidebar cap got 500 rows back for a 550-row page, which
  // reads as the end of the profile's history: its older chats could never be listed.
  it('pages a profile past the gateway cap, and only the profiles that have more', async () => {
    stubGateway({ default: 700, work: 10 })
    win.__HERMES_DASHBOARD_PROFILE__ = 'default'
    seedWebappSession('served-token')
    expect(installBrowserDesktopBridge()).toBe(true)

    const sidebar = await win.hermesDesktop!.api<{
      recents: { profiles_truncated: Record<string, boolean>; sessions: { profile: string }[] }
    }>({
      path: '/api/profiles/sessions/sidebar?recents_profile=all&recents_limit=550&cron_limit=50&messaging_limit=100'
    })

    const count = (profile: string) => sidebar.recents.sessions.filter(row => row.profile === profile).length

    expect([count('default'), count('work')]).toEqual([550, 10])
    expect(sidebar.recents.profiles_truncated).toEqual({ default: true, work: false })
  })
})
