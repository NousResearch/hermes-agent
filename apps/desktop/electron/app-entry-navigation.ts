/**
 * In-window navigation scope for every BrowserWindow (`will-navigate`,
 * `will-redirect`).
 *
 * Each window carries the `hermesDesktop` preload bridge, and the preload runs
 * again on whatever document the window navigates to. So a window may only
 * navigate to the app's own entry document: an http(s) URL on the dev server's
 * origin in dev, or the renderer's index.html when packaged. Query and hash
 * are free (they carry the window kind and the route); the document is not.
 * Any other URL, including some other local file, is refused here; only web
 * and mail links continue to the system browser.
 */

import path from 'node:path'
import { fileURLToPath } from 'node:url'

export interface AppEntry {
  /** HERMES_DESKTOP_DEV_SERVER when set; its origin is the whole app in dev. */
  devServer?: string
  /** Every index.html a window may load in packaged mode. */
  rendererIndexes: readonly string[]
}

interface NavigationEventLike {
  preventDefault(): void
  /** Set on will-redirect; false for a subframe. */
  isMainFrame?: boolean
}

interface NavigatingContents {
  on(event: 'will-navigate', listener: (event: NavigationEventLike, url: string) => void): unknown
  on(event: 'will-redirect', listener: (event: NavigationEventLike, url: string) => void): unknown
}

const WEB_PROTOCOLS = new Set(['http:', 'https:'])
const OUTSIDE_PROTOCOLS = new Set([...WEB_PROTOCOLS, 'mailto:'])

function parseUrl(raw: string): URL | null {
  try {
    return new URL(raw)
  } catch {
    return null
  }
}

// Chromium canonicalizes a Windows drive letter in a file: URL to upper case,
// while the path we built the URL from may carry it lower case.
function comparablePath(filePath: string): string {
  return path.resolve(filePath).replace(/^[a-z]:/, drive => drive.toUpperCase())
}

function fileUrlPath(target: URL): string | null {
  try {
    return comparablePath(fileURLToPath(target))
  } catch {
    // e.g. a file URL naming a remote host on POSIX
    return null
  }
}

/**
 * True when `url` is the app's own entry document. Compares parsed origins and
 * resolved paths, never string prefixes: a prefix test admits
 * `http://localhost:5174.example.net/` for a `http://localhost:5174` base and
 * every file on disk for a `file:` base.
 */
export function isAppEntryUrl(url: string, entry: AppEntry): boolean {
  const target = parseUrl(url)

  if (!target) {
    return false
  }

  if (entry.devServer) {
    const base = parseUrl(entry.devServer)

    // blob: shares its creator's origin but is not the dev server's document.
    return base !== null && WEB_PROTOCOLS.has(target.protocol) && target.origin === base.origin
  }

  if (target.protocol !== 'file:') {
    return false
  }

  const targetPath = fileUrlPath(target)

  return targetPath !== null && entry.rendererIndexes.some(index => comparablePath(index) === targetPath)
}

/**
 * Keep `contents` on the app's entry document. Every other navigation, and
 * every top-level redirect off it, is cancelled; only a cancelled web or mail
 * link is passed on to `openOutside` (the system browser), as before. A local
 * file or any other scheme is just dropped. `entry` is read per navigation so
 * a renderer repair that switches bundle copies is honoured.
 */
export function installAppEntryNavigationGuard(
  contents: NavigatingContents,
  entry: () => AppEntry,
  openOutside: (url: string) => unknown
): void {
  contents.on('will-navigate', (event, url) => {
    if (isAppEntryUrl(url, entry())) {
      return
    }

    event.preventDefault()

    if (OUTSIDE_PROTOCOLS.has(parseUrl(url)?.protocol ?? '')) {
      void openOutside(url)
    }
  })

  // A server redirect never passes through will-navigate. Subframe redirects
  // belong to embeds and are not this window's document.
  contents.on('will-redirect', (event, url) => {
    if (event.isMainFrame !== false && !isAppEntryUrl(url, entry())) {
      event.preventDefault()
    }
  })
}
