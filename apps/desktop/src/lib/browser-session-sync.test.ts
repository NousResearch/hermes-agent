// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { $connection } from '@/store/session'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { fakeSessionBackend } from '../../electron/session-list-sync.test-helpers'

import { installBrowserDesktopBridge } from './browser-desktop-bridge'
import { browserApi } from './browser-transport'

const win = window as unknown as Window & {
  __HERMES_DASHBOARD_PROFILE__?: string
  hermesDesktop?: Window['hermesDesktop']
}

afterEach(() => {
  delete win.__HERMES_DASHBOARD_PROFILE__
  clearWebappSession()
  Reflect.deleteProperty(win, 'hermesDesktop')
  document.documentElement.removeAttribute('data-hermes-desktop-host')
  $connection.set(null)
  vi.unstubAllGlobals()
})

it('reads only the next page and only changes through the Webapp transport', async () => {
  const backend = fakeSessionBackend()

  for (let i = 0; i < 700; i++) {
    backend.add({ id: `c${i}`, last_active: 100_000 - i })
  }

  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: URL) =>
      Response.json(
        url.pathname.startsWith('/api/profiles/sessions') ? await backend.get(url.pathname + url.search) : {}
      )
    )
  )
  win.__HERMES_DASHBOARD_PROFILE__ = 'default'
  seedWebappSession('served-token')
  expect(installBrowserDesktopBridge()).toBe(true)

  const read = (limit: number, mode: string) =>
    win.hermesDesktop!.api<{ recents: { sessions: { connection_id?: string; id: string; title?: string }[] } }>({
      path: `/api/profiles/sessions/sidebar?recents_profile=all&recents_limit=${limit}&cron_limit=50&messaging_limit=100&list_sync=${mode}`
    })

  await read(500, 'sync')
  backend.reset()
  const deeper = await read(550, 'more')
  expect(deeper.recents.sessions).toHaveLength(550)
  expect(backend.rowsServed()).toBe(50)

  backend.edit('c520', { title: 'renamed' })
  backend.reset()
  const after = await read(550, 'sync')
  expect(backend.rowsServed()).toBe(1)
  expect(after.recents.sessions[520]).toMatchObject({ connection_id: 'local', title: 'renamed' })
})

it('starts overlapping reads of one list together in the Webapp transport', async () => {
  const backend = fakeSessionBackend()
  backend.add({ id: 'c1', last_active: 100 })
  const held: Array<() => void> = []
  let hang = false
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: URL) => {
      if (hang) {
        await new Promise<void>(resolve => held.push(resolve))
        throw new TypeError('network down')
      }

      return Response.json(await backend.get(url.pathname + url.search))
    })
  )
  const boot = { authRequired: false, basePath: '', privateSession: false, token: 'overlap' }
  const read = () => browserApi(boot, { path: '/api/profiles/sessions?limit=5&offset=0&order=recent&list_sync=sync' })
  await read()
  hang = true
  const all = Promise.allSettled([read(), read(), read()])
  await new Promise(resolve => setTimeout(resolve, 20))
  const started = held.length
  hang = false
  held.forEach(release => release())
  await all
  expect(started).toBe(3)
})

it('reads on past the cap of a gateway without cursors when pins fill up the count', async () => {
  const backend = fakeSessionBackend({ cursors: false })

  for (let i = 0; i < 700; i++) {
    backend.add({ id: `c${i}`, last_active: 100_000 - i, pinned: i >= 640 })
  }

  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: URL) =>
      Response.json(
        url.pathname.startsWith('/api/profiles/sessions') ? await backend.get(url.pathname + url.search) : {}
      )
    )
  )
  win.__HERMES_DASHBOARD_PROFILE__ = 'default'
  seedWebappSession('served-token')
  expect(installBrowserDesktopBridge()).toBe(true)

  const { recents } = await win.hermesDesktop!.api<{ recents: { sessions: { id: string }[] } }>({
    path: '/api/profiles/sessions/sidebar?recents_profile=all&recents_limit=550&cron_limit=50&messaging_limit=100&list_sync=more'
  })

  const shown = new Set(recents.sessions.map(row => row.id))
  expect(Array.from({ length: 550 }, (_, i) => `c${i}`).filter(id => !shown.has(id))).toEqual([])
})
