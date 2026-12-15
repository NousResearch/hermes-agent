// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { DesktopRegistryConnection } from '@/global'
import type { BrowserSavedConnections } from '@/lib/browser-saved-connections'
import { $connection } from '@/store/session'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { installBrowserDesktopBridge } from './browser-desktop-bridge'
import { createBrowserArchivedLoads, fetchMergedBrowserSessions } from './browser-session-merge'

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

describe('a Webapp Archived load across saved gateways', () => {
  // Every page re-read each gateway's prefix from offset 0 (#160495): page k re-sent every read
  // of pages 0..k-1, so a deep archive behind a relayed gateway cost a quadratic number of reads.
  it('lists every archived row and sends each gateway read once', async () => {
    const archived = (prefix: string, count: number) =>
      Array.from({ length: count }, (_, n) => ({
        archived: true,
        id: `${prefix}-${n}`,
        last_active: 1_000_000 - n * 2 - (prefix === 'studio' ? 1 : 0),
        profile: 'default'
      }))

    const hostRows = { local: archived('local', 1_300), studio: archived('studio', 1_700) }
    const sent: string[] = []

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        sent.push(url.href)
        const rows = url.pathname.includes('/studio/') ? hostRows.studio : hostRows.local
        const offset = Number(url.searchParams.get('offset') ?? 0)
        const limit = Number(url.searchParams.get('limit'))

        return Response.json({ sessions: rows.slice(offset, offset + limit), total: rows.length })
      })
    )

    const studio = { id: 'studio', kind: 'remote', label: 'Studio' } as DesktopRegistryConnection
    const relays = {
      cachedGateways: () => [studio],
      gateway: (id: null | string | undefined) => (id === 'studio' ? studio : undefined),
      gateways: async () => [studio]
    } as unknown as BrowserSavedConnections
    const bootstrapFor = (id: string) => ({
      authRequired: false,
      basePath: id === 'studio' ? '/relay/studio' : '',
      privateSession: true,
      token: 'served-token'
    })

    const archivedLoads = createBrowserArchivedLoads()
    const seen = new Set<string>()

    for (let offset = 0; offset < 20 * 500; offset += 500) {
      const page = await fetchMergedBrowserSessions<{
        sessions: Array<{ connection_id?: string; id: string }>
        total: number
      }>(
        {
          path: `/api/profiles/sessions?limit=500&offset=${offset}&min_messages=0&archived=only&order=recent&profile=all`
        },
        relays,
        bootstrapFor,
        { archivedLoads }
      )

      page.sessions.forEach(row => seen.add(`${row.connection_id}\0${row.id}`))

      if (page.sessions.length === 0 || seen.size >= page.total) {
        break
      }
    }

    expect(seen.size).toBe(hostRows.local.length + hostRows.studio.length)
    expect(sent).toEqual([...new Set(sent)])
  })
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
