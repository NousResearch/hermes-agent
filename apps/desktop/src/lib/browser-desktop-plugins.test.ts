// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $pluginDecisions, $pluginRecords } from '@/contrib/plugins-store'
import { discoverRuntimePlugins } from '@/contrib/runtime-loader'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { installBrowserDesktopBridge } from './browser-desktop-bridge'
import { createBrowserDesktopPluginsBridge } from './browser-desktop-plugins'

// The server half (hermes_cli/web_routers/desktop_plugins.py) is pinned in
// tests/hermes_cli/test_webapp_desktop_plugins.py; this is the server's answer for one plugin.
const ROOT = 'C:\\Users\\me\\.hermes\\desktop-plugins'
const FOLDER = `${ROOT}\\notes`

const SERVER: Record<string, unknown> = {
  '/api/desktop-plugins/root': { root: ROOT },
  [`/api/desktop-plugins/list?path=${encodeURIComponent(ROOT)}`]: {
    entries: [{ isDirectory: true, name: 'notes', path: FOLDER }]
  },
  [`/api/desktop-plugins/list?path=${encodeURIComponent(FOLDER)}`]: {
    entries: [{ isDirectory: false, name: 'plugin.js', path: `${FOLDER}\\plugin.js` }]
  },
  [`/api/desktop-plugins/read?path=${encodeURIComponent(`${FOLDER}\\plugin.js`)}`]: {
    path: `${FOLDER}\\plugin.js`,
    text: 'export default { id: "notes", register: globalThis.__notesRegister }',
    truncated: false
  }
}

afterEach(() => {
  clearWebappSession()
  $pluginDecisions.set({})
  Reflect.deleteProperty(window, 'hermesDesktop')
  document.documentElement.removeAttribute('data-hermes-desktop-host')
  delete (globalThis as { __notesRegister?: unknown }).__notesRegister
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('browser-hosted Desktop plugins', () => {
  it.each([
    { scenario: 'standalone plugin', unified: false, defaults: [], enabled: undefined, expected: 'loaded' },
    { scenario: 'unlisted package', unified: true, defaults: ['other-pkg'], enabled: undefined, expected: 'disabled' },
    {
      scenario: 'operator-selected package',
      unified: true,
      defaults: ['notes-pkg'],
      enabled: undefined,
      expected: 'loaded'
    },
    {
      scenario: 'explicitly disabled package',
      unified: true,
      defaults: ['notes-pkg'],
      enabled: false,
      expected: 'disabled'
    }
  ])(
    'loads $scenario using server defaults and explicit choices',
    async ({ scenario, unified, defaults, enabled, expected }) => {
      seedWebappSession('served-token')

      if (enabled !== undefined) {
        $pluginDecisions.set({ notes: enabled })
      }
      const requested: string[] = []
      const routes = {
        ...SERVER,
        '/api/desktop-plugins/root': { root: ROOT, defaultEnabledPackages: defaults }
      } as Record<string, unknown>
      // Node caches the data: URL used by the test loader, so each scenario needs its own module.
      const sourceRoute = `/api/desktop-plugins/read?path=${encodeURIComponent(`${FOLDER}\\plugin.js`)}`
      const source = SERVER[sourceRoute] as { text: string }
      routes[sourceRoute] = { ...source, text: `${source.text}\n// ${scenario}` }

      if (unified) {
        const marker = `${FOLDER}\\.hermes-package.json`
        routes[`/api/desktop-plugins/list?path=${encodeURIComponent(FOLDER)}`] = {
          entries: [
            { isDirectory: false, name: 'plugin.js', path: `${FOLDER}\\plugin.js` },
            { isDirectory: false, name: '.hermes-package.json', path: marker }
          ]
        }
        routes[`/api/desktop-plugins/read?path=${encodeURIComponent(marker)}`] = {
          path: marker,
          text: JSON.stringify({ package: 'notes-pkg' }),
          truncated: false
        }
      }

      vi.stubGlobal(
        'fetch',
        vi.fn(async (input: RequestInfo | URL) => {
          const url = new URL(String(input), window.location.href)
          const route = `${url.pathname}${url.search}`
          requested.push(route)

          return route in routes
            ? new Response(JSON.stringify(routes[route]), { status: 200 })
            : new Response('Not Found', { status: 404 })
        })
      )

      const register = vi.fn()

      ;(globalThis as { __notesRegister?: unknown }).__notesRegister = register

      // The loader evaluates plugins via blob-URL import(), which vite's module runner can't resolve
      // in tests; a data: URL goes through node's own ESM loader (as in runtime-loader.test.ts).
      vi.spyOn(URL, 'createObjectURL').mockImplementation(
        blob =>
          `data:text/javascript;base64,${Buffer.from((blob as unknown as { parts: string[] }).parts.join('')).toString('base64')}`
      )
      vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => undefined)
      vi.stubGlobal(
        'Blob',
        class {
          parts: string[]
          constructor(parts: string[]) {
            this.parts = parts
          }
        }
      )

      expect(installBrowserDesktopBridge()).toBe(true)
      await discoverRuntimePlugins()

      expect($pluginRecords.get().notes).toMatchObject({ file: `${FOLDER}\\plugin.js`, kind: 'disk', status: expected })
      expect(register).toHaveBeenCalledTimes(expected === 'loaded' ? 1 : 0)
      expect(requested.filter(route => route.startsWith('/api/fs/'))).toEqual([])
    }
  )

  it('names the desktop halves the server refused, so the install tab does not report them installed', async () => {
    const api = vi.fn(async () => ({ refused: [{ name: 'radar', reason: 'links are not installed' }], touched: [] }))
    const files = { readDir: vi.fn(), readFileText: vi.fn() }
    const bridge = createBrowserDesktopPluginsBridge({ api: api as never, files: files as never })

    await expect(bridge.reconcileDesktopPluginsReport?.()).resolves.toEqual({
      published: [],
      refused: [{ name: 'radar', reason: 'links are not installed' }]
    })
    expect(api).toHaveBeenCalledWith({ method: 'POST', path: '/api/desktop-plugins/reconcile' })
  })

  it('treats an older server that only sends touched paths as refusing nothing', async () => {
    const api = vi.fn(async () => ({ touched: ['/plugins/radar'] }))
    const files = { readDir: vi.fn(), readFileText: vi.fn() }
    const bridge = createBrowserDesktopPluginsBridge({ api: api as never, files: files as never })

    await expect(bridge.reconcileDesktopPlugins?.()).resolves.toEqual(['/plugins/radar'])
    await expect(bridge.reconcileDesktopPluginsReport?.()).resolves.toEqual({
      published: ['/plugins/radar'],
      refused: []
    })
  })

  it('intercepts plugin-folder watches without calling previews while delegating workspace files', async () => {
    const api = vi.fn(async () => ({ root: '/srv/.hermes/desktop-plugins' }))
    const files = { readDir: vi.fn(), readFileText: vi.fn() }
    const previews = {
      onPreviewFileChanged: vi.fn(() => () => undefined),
      stopPreviewFileWatch: vi.fn(async () => true),
      watchPreviewFile: vi.fn(async (url: string) => ({ id: 'preview-1', path: url }))
    }
    const bridge = createBrowserDesktopPluginsBridge({ api: api as never, files: files as never, previews })

    await bridge.desktopPluginsRoot?.()
    const pluginWatch = await bridge.watchPreviewFile?.('/srv/.hermes/desktop-plugins/notes/plugin.js')
    expect(pluginWatch).toEqual({
      id: 'desktop-plugin:/srv/.hermes/desktop-plugins/notes/plugin.js',
      path: '/srv/.hermes/desktop-plugins/notes/plugin.js'
    })
    expect(previews.watchPreviewFile).not.toHaveBeenCalled()
    await expect(
      bridge.stopPreviewFileWatch?.('desktop-plugin:/srv/.hermes/desktop-plugins/notes/plugin.js')
    ).resolves.toBe(true)
    expect(previews.stopPreviewFileWatch).not.toHaveBeenCalled()

    await expect(bridge.watchPreviewFile?.('file:///srv/workspace/report.html')).resolves.toEqual({
      id: 'preview-1',
      path: 'file:///srv/workspace/report.html'
    })
    expect(previews.watchPreviewFile).toHaveBeenCalledWith('file:///srv/workspace/report.html', undefined)
    await expect(bridge.stopPreviewFileWatch?.('preview-1')).resolves.toBe(true)
    expect(previews.stopPreviewFileWatch).toHaveBeenCalledWith('preview-1')
  })
})
