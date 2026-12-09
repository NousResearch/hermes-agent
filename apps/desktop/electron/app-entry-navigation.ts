/**
 * In-window navigation scope for every BrowserWindow (`will-navigate`).
 *
 * Each window carries the `hermesDesktop` preload bridge, and the preload runs
 * again on whatever document the window navigates to. So a window may only
 * navigate to the app's own entry document: the dev server's origin in dev,
 * or the renderer's index.html when packaged. Query and hash are free (they
 * carry the window kind and the route); the document is not. Any other URL,
 * including some other local file, is refused here and handed to the
 * external-open route instead.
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
}

interface NavigatingContents {
  on(event: 'will-navigate', listener: (event: NavigationEventLike, url: string) => void): unknown
}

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

    return base !== null && base.origin !== 'null' && target.origin === base.origin
  }

  if (target.protocol !== 'file:') {
    return false
  }

  const targetPath = fileUrlPath(target)

  return targetPath !== null && entry.rendererIndexes.some(index => comparablePath(index) === targetPath)
}

/**
 * Keep `contents` on the app's entry document; every other navigation is
 * cancelled and passed to `openOutside`. `entry` is read per navigation so a
 * renderer repair that switches bundle copies is honoured.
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
    void openOutside(url)
  })
}
