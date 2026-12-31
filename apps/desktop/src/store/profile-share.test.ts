// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopTheme } from '@/themes/types'
import type { ProfileDesktopOverlay } from '@/types/hermes'

// Keep side-effecting transitive imports inert (gateway sockets, REST).
vi.mock('@/store/gateway', async () => {
  const { atom } = await import('nanostores')

  return {
    $gateway: atom<unknown>(null),
    activeGatewayConnectionId: () => null,
    ensureGatewayForProfile: vi.fn(async () => undefined),
    isActivePrimary: () => true,
    openGatewayForProfile: vi.fn(async () => undefined)
  }
})
vi.mock('@/hermes', () => ({
  getApiRequestConnection: vi.fn<() => null | string>(() => null),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  importProfileArchive: vi.fn(async () => ({ desktop: null, name: 'imported', ok: true, path: '/tmp/p' })),
  setApiRequestProfile: vi.fn()
}))
vi.mock('@/lib/query-client', () => ({ invalidateProfileScopedQueries: vi.fn() }))
vi.mock('@/store/starmap', () => ({ reloadOpenStarmapGraph: vi.fn(), resetStarmapGraph: vi.fn() }))

const { applyDesktopOverlay, buildDesktopOverlay, runImportProfileFlow } = await import('./profile-share')
const { $profileColors, setProfileColor } = await import('./profile')
const { modePref, skinPref } = await import('@/themes/context')
const { __resetBackendSkinSync, activateConnectionSkins, ingestBackendSkin } = await import('@/themes/backend-sync')
const { $userThemes } = await import('@/themes/user-themes')
const { $layoutTree } = await import('@/components/pane-shell/tree/store')
const { getApiRequestConnection, importProfileArchive } = await import('@/hermes')
const { $notifications, clearNotifications } = await import('./notifications')
const { translateNow } = await import('@/i18n')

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

  it("exports the skin the agent's own gateway chose, not a namesake's on another gateway", () => {
    try {
      activateConnectionSkins('homelab')
      ingestBackendSkin({ name: 'mono' }, { apply: false, connectionId: 'homelab', profile: 'glam' })

      expect(buildDesktopOverlay('glam').skin).toBe('mono')
      expect(buildDesktopOverlay('glam', 'homelab').skin).toBe('mono')
      expect(buildDesktopOverlay('glam', 'local').skin).toBe(skinPref.resolve('glam'))
    } finally {
      __resetBackendSkinSync()
    }
  })

  it('exports the name of a skin its gateway switched to before it was ever opened', () => {
    const neon = { name: 'agent-neon', colors: { background: '#262335', ui_accent: '#ff7edb', banner_text: '#f4eee4' } }

    try {
      ingestBackendSkin(neon, { apply: false, background: true, profile: 'glam' })
      expect(buildDesktopOverlay('glam').skin).toBe('agent-neon')

      // A pick whose theme was removed since is not a skin the archive carries.
      skinPref.override('glam', 'removed-theme')
      expect(buildDesktopOverlay('glam').skin).toBe(skinPref.resolve('some-unassigned'))
    } finally {
      __resetBackendSkinSync()
    }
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

  // #170264: the picked path used to go to whichever gateway was active, and the menu's machine was dropped.
  it.each([
    { source: "the menu's machine", selected: 'ssh-1', active: null, reached: 'ssh-1' },
    { source: "the menu's machine over the active one", selected: 'local', active: 'ssh-1', reached: 'local' },
    { source: 'the active machine', selected: undefined, active: 'remote-1', reached: 'remote-1' }
  ])(
    'saves an Electron export from $source and sends no path of this computer',
    async ({ active, reached, selected }) => {
      const { runExportProfileFlow } = await import('./profile-share')
      const { $notifications } = await import('./notifications')
      $notifications.set([])
      vi.mocked(getApiRequestConnection).mockReturnValue(active)
      // The agent on screen is a namesake on a third machine: its skin stays out of this archive.
      activateConnectionSkins('homelab')
      ingestBackendSkin({ name: 'mono' }, { apply: false, connectionId: 'homelab', profile: 'glam' })
      const selectSavePath = vi.fn()

      const downloadArchive = vi.fn(async (..._args: unknown[]) => {
        expect($notifications.get()).toMatchObject([{ kind: 'info', message: 'glam' }])

        return { filename: 'glam.tar.gz', path: 'C:\\Users\\Example\\agent.tar.gz' }
      })

      window.hermesDesktop = { profile: { downloadArchive }, selectSavePath } as unknown as Window['hermesDesktop']

      try {
        await expect(runExportProfileFlow('glam', { connectionId: selected })).resolves.toBe(
          'C:\\Users\\Example\\agent.tar.gz'
        )
        expect(downloadArchive).toHaveBeenCalledExactlyOnceWith('glam', {
          connectionId: reached,
          extraFiles: { 'desktop.json': expect.any(String) },
          title: expect.any(String)
        })
        const { extraFiles } = downloadArchive.mock.calls[0]![1] as { extraFiles: Record<string, string> }
        expect(JSON.parse(extraFiles['desktop.json']!).skin).toBe(skinPref.resolve('glam'))
        expect(selectSavePath).not.toHaveBeenCalled()
        expect($notifications.get()).toMatchObject([{ kind: 'success', message: 'C:\\Users\\Example\\agent.tar.gz' }])
        downloadArchive.mockResolvedValueOnce(null as never)
        $notifications.set([])
        await expect(runExportProfileFlow('glam', { connectionId: selected })).resolves.toBeNull()
        expect($notifications.get()).toEqual([])
      } finally {
        vi.mocked(getApiRequestConnection).mockReturnValue(null)
        Reflect.deleteProperty(window, 'hermesDesktop')
        $notifications.set([])
        __resetBackendSkinSync()
      }
    }
  )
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

    await expect(importProfileBundle('/tmp/in.tar.gz')).resolves.toMatchObject({ name: 'imported' })
    expect(window.localStorage.getItem(folderKey('imported'))).toBeNull()
    expect(window.localStorage.getItem(startupKey)).toBeNull()
    expect(window.localStorage.getItem(folderKey('other'))).toBe('/srv/other')
  })

  it('keeps browser prefs in native Desktop', async () => {
    const { importProfileBundle } = await import('./profile-share')
    Object.assign(window, { __HERMES_BASE_PATH__: '/hermes' })
    seedLeftovers()

    await expect(importProfileBundle('/tmp/in.tar.gz')).resolves.toMatchObject({ name: 'imported' })
    expect(window.localStorage.getItem(folderKey('imported'))).toBe('/srv/deleted-imported')
    expect(window.localStorage.getItem(startupKey)).not.toBeNull()
  })
})

describe('runImportProfileFlow', () => {
  const selectPaths = vi.fn<() => Promise<string[]>>()

  beforeEach(() => {
    $notifications.set([])
    window.hermesDesktop = { selectPaths } as unknown as Window['hermesDesktop']
  })

  afterEach(() => {
    clearNotifications()
    Reflect.deleteProperty(window, 'hermesDesktop')
    selectPaths.mockReset()
  })

  // In the browser selectPaths uploads the picked file, so it rejects over the 16 MiB chat
  // attachment cap, on an HTTP 413, or on any staging failure. Every caller is a menu entry
  // that discards the promise: the flow itself must turn these into the failed-import notice.
  it.each([
    {
      error: new Error('The file is larger than 16 MiB, the largest file the browser can attach.'),
      name: 'the 16 MiB size guard',
      shown: 'The file is larger than 16 MiB'
    },
    {
      error: new Error(
        'File upload failed (413): the file is larger than the server or a proxy in front of it accepts'
      ),
      name: 'an HTTP 413 from the upload',
      shown: 'File upload failed (413)'
    },
    {
      error: new Error('picker blew up'),
      name: 'a generic picker rejection',
      shown: 'picker blew up'
    }
  ])('surfaces $name as a failed-import notice instead of dropping the rejection', async ({ error, shown }) => {
    selectPaths.mockRejectedValueOnce(error)

    await expect(runImportProfileFlow()).resolves.toBeNull()
    expect(importProfileArchive).not.toHaveBeenCalled()
    expect($notifications.get()).toMatchObject([{ kind: 'error', title: translateNow('profiles.failedImport') }])
    expect($notifications.get()[0]?.message).toContain(shown)
  })

  // A cancelled picker resolves empty (never rejects): no notice, no error.
  it.each([
    { name: 'an empty selection', picked: [] },
    { name: 'a null selection', picked: null }
  ])('stays silent when the picker returns $name', async ({ picked }) => {
    selectPaths.mockResolvedValueOnce(picked as string[])

    await expect(runImportProfileFlow()).resolves.toBeNull()
    expect(importProfileArchive).not.toHaveBeenCalled()
    expect($notifications.get()).toEqual([])
  })
})
