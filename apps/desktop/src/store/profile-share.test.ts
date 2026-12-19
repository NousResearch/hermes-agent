// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopTheme } from '@/themes/types'
import type { ProfileDesktopOverlay } from '@/types/hermes'

// Keep side-effecting transitive imports inert (gateway sockets, REST).
vi.mock('@/store/gateway', async () => {
  const { atom } = await import('nanostores')

  return {
    $gateway: atom<unknown>(null),
    ensureGatewayForProfile: vi.fn(async () => undefined),
    openGatewayForProfile: vi.fn(async () => undefined)
  }
})
vi.mock('@/hermes', () => ({
  exportProfileArchive: vi.fn(async () => ({ archive: '/tmp/out.tar.gz', ok: true })),
  getApiRequestConnection: vi.fn<() => null | string>(() => null),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  importProfileArchive: vi.fn(async () => ({ desktop: null, name: 'imported', ok: true, path: '/tmp/p' })),
  setApiRequestProfile: vi.fn()
}))
vi.mock('@/lib/query-client', () => ({ invalidateProfileScopedQueries: vi.fn() }))
vi.mock('@/store/starmap', () => ({ reloadOpenStarmapGraph: vi.fn(), resetStarmapGraph: vi.fn() }))

const { applyDesktopOverlay, buildDesktopOverlay, exportProfileBundle } = await import('./profile-share')
const { $profileColors, setProfileColor } = await import('./profile')
const { modePref, skinPref } = await import('@/themes/context')
const { $userThemes } = await import('@/themes/user-themes')
const { $layoutTree } = await import('@/components/pane-shell/tree/store')
const { exportProfileArchive, getApiRequestConnection } = await import('@/hermes')

// isValidTheme only requires background/foreground/primary at runtime; the
// static type wants the full palette, hence the cast.
const roseTheme = {
  name: 'rose-quartz',
  label: 'Rose Quartz',
  description: 'test theme',
  colors: { background: '#fff0f5', foreground: '#221122', primary: '#e91e63' }
} as unknown as DesktopTheme

beforeEach(() => {
  window.localStorage.clear()
  $userThemes.set({})
  $profileColors.set({})
})

afterEach(() => {
  vi.clearAllMocks()
})

describe('buildDesktopOverlay', () => {
  it('snapshots skin, mode, rail color, and the layout tree for the profile', () => {
    skinPref.assign('glam', 'mono')
    modePref.assign('glam', 'dark')
    setProfileColor('glam', '#e91e63')

    const overlay = buildDesktopOverlay('glam')

    expect(overlay.version).toBe(1)
    expect(overlay.skin).toBe('mono')
    expect(overlay.mode).toBe('dark')
    expect(overlay.profileColor).toBe('#e91e63')
    // Built-in skin → no bundled theme definitions.
    expect(overlay.themes).toBeUndefined()
  })

  it('bundles the full definition of a non-built-in skin', () => {
    $userThemes.set({ 'rose-quartz': roseTheme })
    skinPref.assign('glam', 'rose-quartz')

    const overlay = buildDesktopOverlay('glam')

    expect(overlay.skin).toBe('rose-quartz')
    expect(overlay.themes).toEqual({ 'rose-quartz': roseTheme })
  })
})

describe('applyDesktopOverlay', () => {
  it('installs bundled themes and assigns skin/mode/color to the new profile', () => {
    applyDesktopOverlay('glam-copy', {
      version: 1,
      skin: 'rose-quartz',
      mode: 'dark',
      themes: { 'rose-quartz': roseTheme },
      profileColor: '#e91e63'
    })

    expect($userThemes.get()['rose-quartz']).toEqual(roseTheme)
    expect(skinPref.resolve('glam-copy')).toBe('rose-quartz')
    expect(modePref.resolve('glam-copy')).toBe('dark')
    expect($profileColors.get()['glam-copy']).toBe('#e91e63')
  })

  it('ignores a skin that resolves to nothing and junk layout trees', () => {
    const before = $layoutTree.get()

    applyDesktopOverlay('glam-copy', {
      skin: 'no-such-skin',
      layoutTree: { bogus: true }
    } as ProfileDesktopOverlay)

    // Unresolvable skin → pref falls back to the default resolution.
    expect(skinPref.resolve('glam-copy')).toBe(skinPref.resolve('some-unassigned'))
    expect($layoutTree.get()).toBe(before)
  })

  it('is a no-op for a plain CLI archive (no overlay)', () => {
    expect(() => applyDesktopOverlay('glam-copy', null)).not.toThrow()
    expect(() => applyDesktopOverlay('glam-copy', undefined)).not.toThrow()
  })
})

describe('runExportProfileFlow', () => {
  async function withBrowserWebapp(
    fetchImpl: typeof fetch,
    run: (ctx: {
      clickSpy: ReturnType<typeof vi.spyOn>
      createObjectUrl: ReturnType<typeof vi.fn>
      fetchMock: ReturnType<typeof vi.fn>
      revokeObjectUrl: ReturnType<typeof vi.fn>
    }) => Promise<void>
  ) {
    const { installBrowserDesktopBridge } = await import('@/lib/browser-desktop-bridge')
    const { clearWebappSession, seedWebappSession } = await import('@/test/webapp-session')
    const { $notifications } = await import('./notifications')
    $notifications.set([])
    seedWebappSession('served-token')
    const fetchMock = vi.fn(fetchImpl)
    vi.stubGlobal('fetch', fetchMock)
    const createObjectUrl = vi.fn(() => 'blob:http://localhost/profile-archive')
    const revokeObjectUrl = vi.fn()
    vi.spyOn(URL, 'createObjectURL').mockImplementation(createObjectUrl)
    vi.spyOn(URL, 'revokeObjectURL').mockImplementation(revokeObjectUrl)
    const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => undefined)

    try {
      expect(installBrowserDesktopBridge()).toBe(true)
      expect(window.hermesDesktop.selectSavePath).toBeUndefined()
      await run({ clickSpy, createObjectUrl, fetchMock, revokeObjectUrl })
    } finally {
      clearWebappSession()
      Reflect.deleteProperty(window, 'hermesDesktop')
      document.documentElement.removeAttribute('data-hermes-desktop-host')
      $notifications.set([])
      vi.restoreAllMocks()
      vi.unstubAllGlobals()
    }
  }

  it('streams the archive download with desktop.json overlay in the browser Webapp', async () => {
    const { runExportProfileFlow } = await import('./profile-share')
    const { $notifications } = await import('./notifications')
    skinPref.assign('glam', 'mono')

    await withBrowserWebapp(
      async () =>
        new Response(new Uint8Array([0x1f, 0x8b, 0x08]), {
          headers: {
            'cache-control': 'no-store',
            'content-disposition': 'attachment; filename="glam.tar.gz"',
            'content-type': 'application/gzip'
          },
          status: 200
        }),
      async ({ clickSpy, createObjectUrl, fetchMock }) => {
        await expect(runExportProfileFlow('glam')).resolves.toBe('glam.tar.gz')

        expect(exportProfileArchive).not.toHaveBeenCalled()
        expect(fetchMock).toHaveBeenCalledTimes(1)
        const [url, init] = fetchMock.mock.calls[0] as [URL | string, RequestInit]
        expect(String(url)).toContain('/api/profiles/glam/export/download')
        expect(String(url)).not.toContain('served-token')
        expect(init.method).toBe('POST')
        const headers = new Headers(init.headers)
        expect(headers.get('X-Hermes-Session-Token')).toBe('served-token')
        const sentBody = JSON.parse(String(init.body)) as { extra_files?: Record<string, string> }
        const overlay = JSON.parse(sentBody.extra_files?.['desktop.json'] ?? '{}') as ProfileDesktopOverlay
        expect(overlay.skin).toBe('mono')
        expect(createObjectUrl).toHaveBeenCalledTimes(1)
        expect(clickSpy).toHaveBeenCalledTimes(1)
        expect($notifications.get().at(-1)?.kind).toBe('success')
        expect($notifications.get().at(-1)?.message).toBe('glam.tar.gz')
      }
    )
  })

  it.each([
    ['405 Method Not Allowed', 405, 'application/json', JSON.stringify({ detail: 'Method Not Allowed' })],
    ['404 Not Found', 404, 'application/json', JSON.stringify({ detail: 'Not Found' })],
    ['200 HTML SPA fallback', 200, 'text/html; charset=utf-8', '<!doctype html><html><body>SPA</body></html>']
  ])('falls back to profiles.exportNeedsHost on older gateways (%s)', async (_label, status, contentType, body) => {
    const { runExportProfileFlow } = await import('./profile-share')
    const { $notifications } = await import('./notifications')

    await withBrowserWebapp(
      async () => new Response(body, { headers: { 'content-type': contentType }, status }),
      async ({ clickSpy }) => {
        await expect(runExportProfileFlow('glam')).resolves.toBeNull()

        expect(clickSpy).not.toHaveBeenCalled()
        expect(exportProfileArchive).not.toHaveBeenCalled()
        expect($notifications.get().at(-1)?.kind).toBe('error')
        expect($notifications.get().at(-1)?.message).toContain('hermes profile export glam')
      }
    )
  })

  it('surfaces real missing-profile 404 errors instead of falling back to exportNeedsHost', async () => {
    const { runExportProfileFlow } = await import('./profile-share')
    const { $notifications } = await import('./notifications')

    await withBrowserWebapp(
      async () =>
        new Response(JSON.stringify({ detail: "Profile 'ghost' does not exist." }), {
          headers: { 'content-type': 'application/json' },
          status: 404
        }),
      async ({ clickSpy }) => {
        await expect(runExportProfileFlow('ghost')).resolves.toBeNull()

        expect(clickSpy).not.toHaveBeenCalled()
        expect($notifications.get().at(-1)?.kind).toBe('error')
        expect($notifications.get().at(-1)?.message).toContain("Profile 'ghost' does not exist.")
        expect($notifications.get().at(-1)?.message).not.toContain('hermes profile export')
      }
    )
  })

  it('falls back to profiles.exportNeedsHost when the host exposes neither selectSavePath nor downloadArchive', async () => {
    const { runExportProfileFlow } = await import('./profile-share')
    const { $notifications } = await import('./notifications')
    $notifications.set([])
    window.hermesDesktop = {} as Window['hermesDesktop']

    try {
      await expect(runExportProfileFlow('glam')).resolves.toBeNull()
      expect($notifications.get().at(-1)?.kind).toBe('error')
      expect($notifications.get().at(-1)?.message).toContain('hermes profile export glam')
    } finally {
      Reflect.deleteProperty(window, 'hermesDesktop')
      $notifications.set([])
    }
  })

  it.each([
    { source: 'selected SSH agent', selected: 'ssh-1', active: null, mode: 'local' },
    { source: 'active remote gateway', selected: undefined, active: 'remote-1', mode: 'local' },
    { source: 'local entry with an SSH override', selected: 'local', active: null, mode: 'ssh' },
    { source: 'legacy profile override', selected: null, active: null, mode: 'ssh' }
  ])('rejects a native export from a $source before asking for a local path', async ({ selected, active, mode }) => {
    const { runExportProfileFlow } = await import('./profile-share')
    const { $notifications } = await import('./notifications')
    const selectSavePath = vi.fn(async () => 'C:\\Users\\Example\\agent.tar.gz')
    vi.mocked(getApiRequestConnection).mockReturnValue(active)
    window.hermesDesktop = {
      getConnectionConfig: async () => ({ mode }),
      selectSavePath
    } as unknown as Window['hermesDesktop']

    try {
      await expect(runExportProfileFlow('glam', { connectionId: selected })).resolves.toBeNull()
      expect(selectSavePath).not.toHaveBeenCalled()
      expect(exportProfileArchive).not.toHaveBeenCalled()
      expect($notifications.get().at(-1)?.message).toContain('hermes profile export')
    } finally {
      vi.mocked(getApiRequestConnection).mockReturnValue(null)
      Reflect.deleteProperty(window, 'hermesDesktop')
      $notifications.set([])
    }
  })

  it('lets an explicit local agent open and cancel the picker while a remote agent is active', async () => {
    const { runExportProfileFlow } = await import('./profile-share')
    const selectSavePath = vi.fn(async () => null)
    vi.mocked(getApiRequestConnection).mockReturnValue('ssh-1')
    window.hermesDesktop = { selectSavePath } as unknown as Window['hermesDesktop']

    try {
      await expect(runExportProfileFlow('glam', { connectionId: 'local' })).resolves.toBeNull()
      expect(selectSavePath).toHaveBeenCalledTimes(1)
      expect(exportProfileArchive).not.toHaveBeenCalled()
    } finally {
      vi.mocked(getApiRequestConnection).mockReturnValue(null)
      Reflect.deleteProperty(window, 'hermesDesktop')
    }
  })

  it('keeps the native selectSavePath export path intact on Electron Desktop', async () => {
    const { runExportProfileFlow } = await import('./profile-share')
    const { $notifications } = await import('./notifications')
    $notifications.set([])
    const selectSavePath = vi.fn(async () => '/tmp/chosen-glam.tar.gz')
    const downloadArchive = vi.fn()
    window.hermesDesktop = {
      profile: { downloadArchive },
      selectSavePath
    } as unknown as Window['hermesDesktop']

    try {
      await expect(runExportProfileFlow('glam')).resolves.toBe('/tmp/out.tar.gz')
      expect(selectSavePath).toHaveBeenCalledTimes(1)
      expect(exportProfileArchive).toHaveBeenCalledTimes(1)
      expect(downloadArchive).not.toHaveBeenCalled()
      expect($notifications.get().at(-1)?.kind).toBe('success')
      expect($notifications.get().at(-1)?.message).toBe('/tmp/out.tar.gz')
    } finally {
      Reflect.deleteProperty(window, 'hermesDesktop')
      $notifications.set([])
    }
  })
})

describe('importProfileBundle', () => {
  const folderKey = (profile: string) => `hermes:browser:default-project-dir:${JSON.stringify(['/hermes', profile])}`
  const startupKey = 'hermes:webapp:default-profile:/hermes'

  function seedLeftovers() {
    window.localStorage.setItem(folderKey('imported'), '/srv/deleted-imported')
    window.localStorage.setItem(folderKey('other'), '/srv/other')
    window.localStorage.setItem(startupKey, JSON.stringify({ connectionId: null, profile: 'imported' }))
  }

  afterEach(() => {
    document.documentElement.removeAttribute('data-hermes-desktop-host')
    Reflect.deleteProperty(window, '__HERMES_BASE_PATH__')
  })

  // An import never lands on a live profile's name, so prefs stored under it were left by a deleted one.
  it('drops what a deleted profile of the same name left, only once the import succeeded', async () => {
    const { importProfileBundle } = await import('./profile-share')
    const { importProfileArchive } = await import('@/hermes')
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    Object.assign(window, { __HERMES_BASE_PATH__: '/hermes' })
    seedLeftovers()
    vi.mocked(importProfileArchive).mockRejectedValueOnce(new Error('bad archive'))

    await expect(importProfileBundle('/tmp/in.tar.gz')).rejects.toThrow('bad archive')
    expect(window.localStorage.getItem(folderKey('imported'))).toBe('/srv/deleted-imported')
    expect(window.localStorage.getItem(startupKey)).not.toBeNull()

    await expect(importProfileBundle('/tmp/in.tar.gz')).resolves.toBe('imported')
    expect(window.localStorage.getItem(folderKey('imported'))).toBeNull()
    expect(window.localStorage.getItem(startupKey)).toBeNull()
    expect(window.localStorage.getItem(folderKey('other'))).toBe('/srv/other')
  })

  it('keeps browser prefs in native Desktop', async () => {
    const { importProfileBundle } = await import('./profile-share')
    Object.assign(window, { __HERMES_BASE_PATH__: '/hermes' })
    seedLeftovers()

    await expect(importProfileBundle('/tmp/in.tar.gz')).resolves.toBe('imported')
    expect(window.localStorage.getItem(folderKey('imported'))).toBe('/srv/deleted-imported')
    expect(window.localStorage.getItem(startupKey)).not.toBeNull()
  })
})

describe('exportProfileBundle', () => {
  it('stages desktop.json into the archive through extra_files', async () => {
    skinPref.assign('glam', 'mono')

    const archive = await exportProfileBundle('glam', '/tmp/glam.tar.gz')

    expect(archive).toBe('/tmp/out.tar.gz')
    const call = vi.mocked(exportProfileArchive).mock.calls[0]
    expect(call[0]).toBe('glam')
    const overlay = JSON.parse(call[1]?.extraFiles?.['desktop.json'] ?? '{}') as ProfileDesktopOverlay
    expect(overlay.skin).toBe('mono')
    expect(call[1]?.output).toBe('/tmp/glam.tar.gz')
  })
})
