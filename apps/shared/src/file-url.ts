/**
 * Reading a `file:` URL back into the path it names. Desktop meets these URLs
 * in agent output, preview targets and the media pipeline, in the renderer and
 * in Electron main; every surface decodes them with this one rule so a URL
 * names the same file everywhere.
 */

// Drive letter after the path's leading slash. Node's win32 `fileURLToPath`
// tests the decoded path too, so `/C%3A/...` is a drive path.
const DRIVE_PATH_RE = /^\/[a-z]:/i

// A decoded segment that one more decode turns into `.` or `..`.
const ENCODED_DOT_SEGMENT_RE = /^(?:\.|%2e){1,2}$/i

/**
 * Whether the decoded path still encodes a separator (`%2f`; `%5c` too in a
 * Windows path) or a dot-segment. A reader that decodes it again, as the
 * gateway does for a path that is missing as written, would find another
 * folder in it than the one the URL names.
 */
function encodesAnotherPath(path: string, windows: boolean): boolean {
  if (/%2f/i.test(path) || (windows && /%5c/i.test(path))) {
    return true
  }

  return path.split(windows ? /[\\/]/ : '/').some(segment => ENCODED_DOT_SEGMENT_RE.test(segment))
}

/**
 * The native path a `file:` URL names, read the way Node's `fileURLToPath`
 * reads it on the OS the URL itself implies: a UNC host or a drive letter can
 * only be Windows (`\\host\share\...`, `C:\...`), anything else is POSIX.
 *
 * The URL decides, not the OS this code runs on: the file may live on a remote
 * gateway or a WSL backend, so a host-platform reading would refuse the POSIX
 * URLs a Windows desktop receives from them, and a key derived from the path
 * would differ by desktop OS.
 *
 * Null when the value is not a parseable `file:` URL, does not percent-decode,
 * or encodes a separator: `%2f` anywhere, `%5c` in a Windows path (a POSIX
 * name may hold a literal backslash). The same goes for a separator or a
 * dot-segment that is still encoded after decoding (`..%252f`).
 */
export function fileUrlToNativePath(value: string): null | string {
  try {
    const { hostname, pathname, protocol } = new URL(value)

    // Decoding an encoded separator would add a segment the URL parser never normalized.
    if (protocol !== 'file:' || /%2f/i.test(pathname)) {
      return null
    }

    const path = decodeURIComponent(pathname)
    const windows = Boolean(hostname) || DRIVE_PATH_RE.test(path)

    if (encodesAnotherPath(path, windows)) {
      return null
    }

    if (!windows) {
      return path
    }

    if (/%5c/i.test(pathname)) {
      return null
    }

    return (hostname ? `//${hostname}${path}` : path.slice(1)).replace(/\//g, '\\')
  } catch {
    return null
  }
}

/**
 * Convert a native POSIX, Windows drive, or UNC path into a `file:` URL,
 * percent-encoding each segment. Already-schemed `http:`, `https:`, `data:`,
 * and `blob:` URLs pass through unchanged.
 */
export function pathToFileUrl(path: string): string {
  if (/^(?:blob:|data:|https?:)/i.test(path)) {
    return path
  }

  const isWindowsUnc = path.startsWith('\\\\')
  const normalized = isWindowsUnc || /^[a-z]:[\\/]/i.test(path) ? path.replace(/\\/g, '/') : path

  const encoded = normalized
    .split('/')
    .map(part => encodeURIComponent(part))
    .join('/')

  if (isWindowsUnc) {
    return `file://${encoded.slice(2)}`
  }

  return `file://${encoded.startsWith('/') ? encoded : `/${encoded}`}`
}

/**
 * Whether a path is rooted at a single `/`, as a Docker agent's `/workspace/…` is. A second
 * separator, in either spelling or percent-encoded, starts a network share on Windows
 * (`/\host\share`), which no automatic read may open.
 */
export function isRootedPosixPath(path: string): boolean {
  return /^\/(?![\\/]|%2f|%5c)/i.test(path)
}

const LINE_REFERENCE_RE = /(?::(\d+)(?:(?::\d+)|-(\d+))?|#L(\d+)(?:-L?(\d+))?)$/i

// The number ending a web address (`localhost:5173`), or a file URL's query or named section
// (`page.html?t=12:30`, `page.html#section:3`), is not a line.
const NOT_A_LINE_RE = /^(?:https?:|file:[^?#]*(?:\?|#(?!L\d)))/i

/** Lines of a file, counted from 1, both ends included. */
export interface LineRange {
  end: number
  start: number
}

/**
 * A path's trailing line reference (`main.py:42`, `main.py:42:3`,
 * `main.py#L42-L58`): the file it names and the lines, or null when it has
 * none. `:` and `#` are legal in file names, so a caller that can look tries
 * the path as written first.
 */
export function lineReference(path: string): ({ path: string } & LineRange) | null {
  const match = LINE_REFERENCE_RE.exec(path)

  if (!match?.index || NOT_A_LINE_RE.test(path)) {
    return null
  }

  const first = Math.max(1, Number(match[1] ?? match[3]))
  const last = Math.max(1, Number(match[2] ?? match[4] ?? first))

  return { end: Math.max(first, last), path: path.slice(0, match.index), start: Math.min(first, last) }
}

/** `path` without its trailing line reference, or null when it has none. */
export function withoutLineReference(path: string): null | string {
  return lineReference(path)?.path ?? null
}
