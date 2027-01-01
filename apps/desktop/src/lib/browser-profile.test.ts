// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $connection } from '@/store/session'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'
import { browserOpensWebappWindows } from '@/test/webapp-windows'

import { installBrowserDesktopBridge } from './browser-desktop-bridge'
import { migrateBrowserStartupProfile } from './browser-startup-profile'

const bootstrap = window as Window & {
  __HERMES_AUTH_REQUIRED__?: boolean
  __HERMES_BASE_PATH__?: string
}

beforeEach(() => {
  window.localStorage.clear()
  bootstrap.__HERMES_BASE_PATH__ = '/hermes'
  seedWebappSession('test-session')
  window.history.replaceState(null, '', '/hermes?profile=active#/session-1')
})

afterEach(() => {
  Reflect.deleteProperty(window, 'hermesDesktop')
  delete bootstrap.__HERMES_AUTH_REQUIRED__
  delete bootstrap.__HERMES_BASE_PATH__
  clearWebappSession()
  document.documentElement.removeAttribute('data-hermes-desktop-host')
  window.localStorage.clear()
  window.history.replaceState(null, '', '/#/')
  $connection.set(null)
  vi.restoreAllMocks()
})

it('persists the default separately from the active chat and synchronizes only the same server across tabs', async () => {
  expect(installBrowserDesktopBridge()).toBe(true)
  const profile = window.hermesDesktop.profile
  const originalUrl = window.location.href
  const changed = vi.fn()
  const unsubscribe = profile.onDefaultChanged(changed)
  const route = { connectionId: 'local', profile: 'research' }

  await expect(profile.setDefault(route)).resolves.toEqual(route)
  expect(window.location.href).toBe(originalUrl)
  await expect(profile.get()).resolves.toEqual({ profile: 'active' })
  expect(changed).toHaveBeenLastCalledWith(route, 'chosen')
  await profile.remember('work')
  await expect(profile.getDefault()).resolves.toEqual(route)

  Reflect.deleteProperty(window, 'hermesDesktop')
  expect(installBrowserDesktopBridge()).toBe(true)
  await expect(window.hermesDesktop.profile.getDefault()).resolves.toEqual(route)
  Reflect.deleteProperty(window, 'hermesDesktop')
  bootstrap.__HERMES_BASE_PATH__ = '/another-server'
  expect(installBrowserDesktopBridge()).toBe(true)
  await expect(window.hermesDesktop.profile.getDefault()).resolves.toBeNull()

  const key = window.localStorage.key(0)!
  const updated = { ...route, profile: 'review' }
  window.localStorage.setItem(key, JSON.stringify(updated))

  const storageEvent = () =>
    Object.assign(new Event('storage'), {
      key,
      newValue: window.localStorage.getItem(key),
      storageArea: window.localStorage
    })

  window.dispatchEvent(storageEvent())
  expect(changed).toHaveBeenLastCalledWith(updated, 'chosen')
  // A rename in another tab rewrites the same preference, and says so.
  migrateBrowserStartupProfile('/hermes', 'review', 'reviewed')
  window.dispatchEvent(storageEvent())
  expect(changed).toHaveBeenLastCalledWith({ ...route, profile: 'reviewed' }, 'renamed')
  window.localStorage.setItem(key, 'null')
  window.dispatchEvent(storageEvent())
  expect(changed).toHaveBeenLastCalledWith(null, 'removed')
  unsubscribe()
  changed.mockClear()
  window.dispatchEvent(storageEvent())
  expect(changed).not.toHaveBeenCalled()
})

it('records a live profile pick in the URL without dropping the router entry state', async () => {
  const entry = { idx: 3, key: 'entry', usr: { from: 'sidebar' } }
  window.history.replaceState(entry, '', '/hermes?profile=active#/session-1')
  expect(installBrowserDesktopBridge()).toBe(true)

  await window.hermesDesktop.profile.remember('work')

  expect(new URLSearchParams(window.location.search).get('profile')).toBe('work')
  expect(window.location.hash).toBe('#/session-1')
  expect(window.history.state).toEqual(entry)
})

it('opens the requested profile on this host without carrying another session or spectator flags', async () => {
  // A gated host opens the window directly; a launch-link tab hands it a session first.
  bootstrap.__HERMES_AUTH_REQUIRED__ = true
  window.history.replaceState(null, '', '/hermes?profile=active&win=secondary&watch=1&connectionId=mini#/session-1')
  const { open } = browserOpensWebappWindows()
  expect(installBrowserDesktopBridge()).toBe(true)

  const originalUrl = window.location.href
  await window.hermesDesktop.openWindow()
  const peer = new URL(String(open.mock.calls[0][0]))
  expect(peer.searchParams.get('profile')).toBe('active')
  expect(peer.searchParams.has('connectionId')).toBe(false)
  expect(peer.searchParams.has('watch')).toBe(false)
  expect(peer.searchParams.has('win')).toBe(false)
  expect(peer.hash).toBe('#/')
  expect(window.location.href).toBe(originalUrl)
  open.mockClear()

  await window.hermesDesktop.openWindow({ connectionId: 'local', profile: 'research' })
  const target = new URL(String(open.mock.calls[0][0]))
  expect(target.origin).toBe(window.location.origin)
  expect(target.pathname).toBe('/hermes')
  expect(target.searchParams.get('profile')).toBe('research')
  expect(target.searchParams.has('watch')).toBe(false)
  expect(target.searchParams.has('win')).toBe(false)
  expect(target.hash).toBe('#/')

  await window.hermesDesktop.openWindow({ connectionId: null, profile: 'default' })
  expect(new URL(String(open.mock.calls[1][0])).searchParams.get('profile')).toBe('default')
  open.mockClear()
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => new Response(JSON.stringify({ connections: [], local: { id: 'local' } }), { status: 200 }))
  )
  await expect(window.hermesDesktop.openWindow({ connectionId: 'another-host', profile: 'research' })).rejects.toThrow(
    'No connection with id'
  )
  await expect(
    window.hermesDesktop.profile.setDefault({ connectionId: 'another-host', profile: 'research' })
  ).rejects.toThrow('No connection with id')
  expect(open).not.toHaveBeenCalled()
})

it('downloads a profile archive via authenticated POST without putting tokens in URLs and revokes the blob URL', async () => {
  vi.useFakeTimers()
  const fetchMock = vi.fn<typeof fetch>(
    async () =>
      new Response(new Uint8Array([0x1f, 0x8b, 0x08, 0x00]), {
        headers: {
          'cache-control': 'no-store',
          'content-disposition': `attachment; filename="work.tar.gz"; filename*=UTF-8'fr-CA'archives%2F%C3%A9tat.tar.gz`,
          'content-type': 'application/gzip'
        },
        status: 200
      })
  )
  vi.stubGlobal('fetch', fetchMock)
  const createObjectUrl = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:http://localhost/archive-1')
  const revokeObjectUrl = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => undefined)
  const clicked: { download: string; href: string }[] = []
  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
    clicked.push({ download: this.download, href: this.href })
  })

  try {
    expect(installBrowserDesktopBridge()).toBe(true)
    const download = window.hermesDesktop.profile.downloadArchive
    expect(download).toBeTypeOf('function')

    const result = await download!('work', { extraFiles: { 'desktop.json': '{"version":1}' } })
    expect(result).toEqual({ filename: 'état.tar.gz' })

    const [rawUrl, init] = fetchMock.mock.calls[0]
    const url = rawUrl as URL
    expect(url.pathname).toBe('/hermes/api/profiles/work/export/download')
    expect(url.search).toBe('')
    expect(init?.method).toBe('POST')
    expect(init?.credentials).toBe('same-origin')
    const headers = new Headers(init?.headers)
    expect(headers.get('X-Hermes-Session-Token')).toBe('test-session')
    expect(headers.get('Content-Type')).toBe('application/json')
    expect(JSON.parse(String(init?.body))).toEqual({ extra_files: { 'desktop.json': '{"version":1}' } })

    expect(createObjectUrl).toHaveBeenCalledTimes(1)
    expect(clicked).toEqual([{ download: 'état.tar.gz', href: 'blob:http://localhost/archive-1' }])
    expect(revokeObjectUrl).not.toHaveBeenCalled()
    vi.advanceTimersByTime(60_000)
    expect(revokeObjectUrl).toHaveBeenCalledWith('blob:http://localhost/archive-1')
  } finally {
    vi.useRealTimers()
    vi.unstubAllGlobals()
  }
})

it('uses same-origin cookie auth on gated hosts and routes relayed profile downloads through /api/relay/<id>', async () => {
  clearWebappSession()
  bootstrap.__HERMES_AUTH_REQUIRED__ = true
  ;(window as Window & { __HERMES_UI_SURFACE__?: string }).__HERMES_UI_SURFACE__ = 'webapp'

  const fetchMock = vi.fn<typeof fetch>(async input => {
    const url = String(input)

    if (url.endsWith('/api/gateway-connections')) {
      return new Response(
        JSON.stringify({
          connections: [
            { authMode: 'token', id: 'local', kind: 'local', label: 'Local', url: '' },
            { authMode: 'token', id: 'remote-1', kind: 'remote', label: 'Remote', url: 'https://remote.example' }
          ],
          launchMode: 'primary',
          lastUsed: 'local',
          primary: 'local'
        }),
        { headers: { 'content-type': 'application/json' }, status: 200 }
      )
    }

    return new Response(new Uint8Array([0x1f, 0x8b]), {
      headers: {
        'content-disposition': 'attachment; filename="work.tar.gz"',
        'content-type': 'application/gzip'
      },
      status: 200
    })
  })
  vi.stubGlobal('fetch', fetchMock)
  vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:http://localhost/archive-2')
  vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => undefined)
  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => undefined)

  try {
    expect(installBrowserDesktopBridge()).toBe(true)
    await window.hermesDesktop.connections!.list()

    const result = await window.hermesDesktop.profile.downloadArchive!('work', { connectionId: 'remote-1' })
    expect(result).toEqual({ filename: 'work.tar.gz' })

    const downloadCall = fetchMock.mock.calls.find(([u]) => String(u).includes('/export/download'))
    expect(downloadCall).toBeDefined()
    const [rawUrl, init] = downloadCall!
    const url = rawUrl as URL
    expect(url.pathname).toBe('/hermes/api/relay/remote-1/api/profiles/work/export/download')
    expect(init?.credentials).toBe('same-origin')
    expect(new Headers(init?.headers).has('X-Hermes-Session-Token')).toBe(false)
  } finally {
    delete (window as Window & { __HERMES_UI_SURFACE__?: string }).__HERMES_UI_SURFACE__
    vi.unstubAllGlobals()
  }
})

it('triggers same-origin browser reauth on gated 401 session_expired during archive download', async () => {
  clearWebappSession()
  bootstrap.__HERMES_AUTH_REQUIRED__ = true
  vi.stubGlobal(
    'fetch',
    vi.fn<typeof fetch>(
      async () =>
        new Response(
          JSON.stringify({
            detail: 'Session expired',
            error: 'session_expired',
            login_url: '/hermes/auth/login'
          }),
          { headers: { 'content-type': 'application/json' }, status: 401 }
        )
    )
  )
  const reauthEvents: string[] = []
  const onReauth = (event: Event) => {
    event.preventDefault()
    reauthEvents.push((event as CustomEvent<{ loginUrl: string }>).detail.loginUrl)
  }
  window.addEventListener('hermes:browser-reauth-required', onReauth)

  try {
    expect(installBrowserDesktopBridge()).toBe(true)
    await expect(window.hermesDesktop.profile.downloadArchive!('work')).rejects.toThrow(/session_expired/)
    expect(reauthEvents).toEqual([`${window.location.origin}/hermes/auth/login`])
  } finally {
    window.removeEventListener('hermes:browser-reauth-required', onReauth)
    vi.unstubAllGlobals()
  }
})

it('rejects an HTML 200 fallback response instead of saving HTML as a profile archive', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn<typeof fetch>(
      async () =>
        new Response('<!doctype html><html><body>SPA</body></html>', {
          headers: { 'content-type': 'text/html' },
          status: 200
        })
    )
  )
  const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => undefined)

  try {
    expect(installBrowserDesktopBridge()).toBe(true)
    await expect(window.hermesDesktop.profile.downloadArchive!('work')).rejects.toThrow(/HTML/)
    expect(clickSpy).not.toHaveBeenCalled()
  } finally {
    vi.unstubAllGlobals()
  }
})

it('opens a relayed peer agent window on Webapp when warm or cold, refuses unknown ids, and warms cold relayed REST reads', async () => {
  bootstrap.__HERMES_AUTH_REQUIRED__ = true
  ;(window as Window & { __HERMES_UI_SURFACE__?: string }).__HERMES_UI_SURFACE__ = 'webapp'
  const paths: string[] = []
  const registry = {
    connections: [{ id: 'mini', kind: 'remote', label: 'Mini', mode: 'remote', url: 'http://127.0.0.1:8642' }],
    local: { id: 'local', kind: 'local', label: 'This device', mode: 'local' },
    version: 2
  }
  vi.stubGlobal(
    'fetch',
    vi.fn<typeof fetch>(async input => {
      const url = new URL(String(input), window.location.origin)
      paths.push(url.pathname)

      if (url.pathname === '/hermes/api/gateway-connections') {
        return new Response(JSON.stringify(registry), {
          headers: { 'content-type': 'application/json' },
          status: 200
        })
      }

      return new Response(JSON.stringify({ sessions: [] }), {
        headers: { 'content-type': 'application/json' },
        status: 200
      })
    })
  )

  try {
    const { open } = browserOpensWebappWindows()
    expect(installBrowserDesktopBridge()).toBe(true)

    // Cold deep-link REST read warms /api/gateway-connections before dialing /api/relay/mini.
    await expect(
      window.hermesDesktop.api({ connectionId: 'mini', path: '/api/sessions', profile: 'research' })
    ).resolves.toBeDefined()
    expect(paths).toContain('/hermes/api/gateway-connections')
    expect(paths).toContain('/hermes/api/relay/mini/api/sessions')

    // Warm cache opens a relayed peer agent window with zero extra fetches (keeps user gesture).
    const beforeOpen = paths.length
    await expect(window.hermesDesktop.openWindow({ connectionId: 'mini', profile: 'research' })).resolves.toEqual({
      ok: true
    })
    expect(paths.length).toBe(beforeOpen)
    expect(open).toHaveBeenCalledOnce()

    const url = new URL(String(open.mock.calls[0]?.[0]))
    expect(url.pathname).toBe('/hermes')
    expect(url.searchParams.get('peer')).toBe('1')
    expect(url.searchParams.get('profileWindow')).toBe('1')
    expect(url.searchParams.get('connectionId')).toBe('mini')
    expect(url.searchParams.get('profile')).toBe('research')
    expect(url.searchParams.has('win')).toBe(false)
    expect(url.searchParams.has('watch')).toBe(false)
    expect(url.hash).toBe('#/')

    // Cold bridge fetches /api/gateway-connections before validating and rejects unknown/untrusted ids.
    Reflect.deleteProperty(window, 'hermesDesktop')
    document.documentElement.removeAttribute('data-hermes-desktop-host')
    open.mockClear()
    expect(installBrowserDesktopBridge()).toBe(true)
    await expect(window.hermesDesktop.openWindow({ connectionId: 'mini', profile: 'research' })).resolves.toEqual({
      ok: true
    })
    expect(open).toHaveBeenCalledOnce()
    open.mockClear()

    for (const badId of ['deleted-mini', 'https://evil.example', '../local']) {
      await expect(window.hermesDesktop.openWindow({ connectionId: badId, profile: 'research' })).rejects.toThrow(
        `No connection with id "${badId}"`
      )
    }

    expect(open).not.toHaveBeenCalled()
  } finally {
    delete (window as Window & { __HERMES_UI_SURFACE__?: string }).__HERMES_UI_SURFACE__
    vi.unstubAllGlobals()
  }
})
