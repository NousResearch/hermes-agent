import { fileUrlToNativePath } from '@hermes/shared'

import type { HermesApiRequest, HermesReadFileTextResult } from '@/global'
import { createBrowserPluginWsUrl } from '@/lib/browser-plugin-ws'

type DesktopPreviewWatchBridge = Pick<
  Window['hermesDesktop'],
  'onPreviewFileChanged' | 'stopPreviewFileWatch' | 'watchPreviewFile'
>

type DesktopPluginsBridge = Pick<
  Window['hermesDesktop'],
  | 'adoptDesktopHalf'
  | 'desktopPluginsRoot'
  | 'desktopPluginPackageEnabledByDefault'
  | 'getPluginWsUrl'
  | 'readDir'
  | 'readFileText'
  | 'readPluginSource'
  | 'reconcileDesktopPlugins'
  | 'reconcileDesktopPluginsReport'
> &
  Partial<DesktopPreviewWatchBridge>

interface BrowserDesktopPluginsOptions {
  api: <T>(request: HermesApiRequest) => Promise<T>
  /** The page's /api/fs readers, kept for every path outside the plugins folder. */
  files: Pick<Window['hermesDesktop'], 'readDir' | 'readFileText'>
  /** The page's /api/fs/stat preview watcher, kept for every path outside the plugins folder. */
  previews?: DesktopPreviewWatchBridge
}

/** The runtime loader's disk door, answered by the server that serves this page: its app-level
 *  desktop-plugins folder (hermes_cli/web_routers/desktop_plugins.py). /api/fs is the wrong
 *  reader there: it follows the profile's SSH workspace and truncates at the preview cap. */
export function createBrowserDesktopPluginsBridge({
  api,
  files,
  previews
}: BrowserDesktopPluginsOptions): DesktopPluginsBridge {
  let root: null | string = null
  let defaultEnabledPackages = new Set<string>()

  const get = <T>(route: string, path: string) =>
    api<T>({ path: `/api/desktop-plugins/${route}?${new URLSearchParams({ path })}` })

  // The server resolves the folder and builds every path it returns from it, so a path is inside
  // exactly when it starts with the root and a separator. The loader asks for the root first.
  const inside = (path: string) =>
    root !== null && (path === root || path.startsWith(`${root}/`) || path.startsWith(`${root}\\`))

  const isPluginWatchTarget = (urlOrPath: string) => {
    if (inside(urlOrPath)) {
      return true
    }

    if (/^file:/i.test(urlOrPath)) {
      const native = fileUrlToNativePath(urlOrPath)

      return native !== null && inside(native)
    }

    return false
  }

  const readFile = (path: string) => get<HermesReadFileTextResult>('read', path)

  const reconcile = () =>
    api<{ refused?: { name: string; reason: string }[]; touched: string[] }>({
      method: 'POST',
      path: '/api/desktop-plugins/reconcile'
    })

  return {
    adoptDesktopHalf: async ({ name, profile }) => {
      const { published } = await api<{ published: string[] }>({
        body: { name, profile },
        method: 'POST',
        path: '/api/desktop-plugins/adopt'
      })

      return { published, refused: [] }
    },
    desktopPluginsRoot: async () => {
      const host = await api<{ root: string; defaultEnabledPackages?: string[] }>({ path: '/api/desktop-plugins/root' })
      root = host.root
      defaultEnabledPackages = new Set(host.defaultEnabledPackages)

      return root
    },
    desktopPluginPackageEnabledByDefault: packageName => defaultEnabledPackages.has(packageName),
    getPluginWsUrl: createBrowserPluginWsUrl({ api }),
    ...(previews
      ? {
          onPreviewFileChanged: previews.onPreviewFileChanged,
          stopPreviewFileWatch: id =>
            id.startsWith('desktop-plugin:') ? Promise.resolve(true) : previews.stopPreviewFileWatch(id),
          watchPreviewFile: (url, options) =>
            isPluginWatchTarget(url)
              ? Promise.resolve({ id: `desktop-plugin:${url}`, path: url })
              : previews.watchPreviewFile(url, options)
        }
      : {}),
    readDir: path => (inside(path) ? get('list', path) : files.readDir(path)),
    readFileText: (path, options) => (inside(path) ? readFile(path) : files.readFileText(path, options)),
    readPluginSource: readFile,
    // The server copies agent+desktop packages' desktop halves into the folder, as Electron does, and
    // names the ones it refused, so an install whose half was refused is not reported as installed.
    reconcileDesktopPlugins: async () => (await reconcile()).touched,
    reconcileDesktopPluginsReport: async () => {
      const { refused = [], touched } = await reconcile()

      return { published: touched, refused }
    }
  }
}
