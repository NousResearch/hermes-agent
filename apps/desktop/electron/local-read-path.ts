import { resolveLocalReadPath } from './wsl-path-bridge'

// Where a refusal says nothing about the file: a WSL share, and another user's `/root` on Linux.
const UNREACHABLE_ROOT_RE = /^(?:\\\\(?:wsl\.localhost|wsl\$)\\|\/root\/)/i

// Path preparation shared by the file-read boundaries that hand a backend-
// reported target to the hardening resolvers. On a Windows host with a WSL
// backend the target is a WSL/POSIX path (`/home/...`, `/mnt/c/...`) the
// Windows fs can't open as-is, so each boundary must route the raw path
// through resolveLocalReadPath (a no-op off Windows / for already-Windows
// paths) before it reaches the resolver. Kept here — mirroring fs-read-dir —
// so the wiring is exercised in isolation instead of buried in main.ts.

/**
 * hermes-media:// stream handler's `resolveLocalFile` dependency: the protocol
 * handler already percent-decoded the request pathname into `filePath`
 * (`parseMediaProtocolTarget` in media-protocol.ts), so this boundary only
 * bridges. Decoding or stripping leading slashes again would turn an absolute
 * POSIX path (`/home/...`) into a cwd-relative one that ENOENTs into the
 * handler's silent 404, and a second `decodeURIComponent` throws on filenames
 * containing a literal `%`.
 */
export function resolveMediaStreamFile(filePath: unknown): Promise<string> {
  return resolveLocalReadPath(String(filePath ?? ''))
}

/**
 * Runs `read` on the bridged path. A WSL share answers a path outside the distro user's reach
 * (`/root/…`) with a refusal, and one of an unknown distro with UNKNOWN; Linux refuses `/root/…`
 * the same way. None proves a file is there, and a Docker agent uses the same paths, so they count
 * as missing (#174094).
 */
export async function readBridged<T>(bridgedPath: string, read: (path: string) => Promise<T>): Promise<T> {
  try {
    return await read(bridgedPath)
  } catch (error) {
    const code = String((error as NodeJS.ErrnoException)?.code)

    if (UNREACHABLE_ROOT_RE.test(bridgedPath) && ['EACCES', 'EPERM', 'UNKNOWN'].includes(code)) {
      throw Object.assign(new Error((error as Error).message, { cause: error }), { code: 'ENOENT' })
    }

    throw error
  }
}

/**
 * hermes:readFileDataUrl / hermes:readFileDataUrlForAttach / hermes:readFileText
 * IPC handlers: a renderer-supplied path → a bridged fs path.
 */
export function resolveIpcFileReadPath(filePath: unknown): Promise<string> {
  return resolveLocalReadPath(String(filePath ?? ''))
}

/**
 * previewFileTarget: `file:` URLs pass through untouched, plain targets get `~`
 * expanded, and the result is bridged before it reaches resolveRequestedPathForIpc.
 */
export function resolvePreviewTargetPath(
  rawTarget: string,
  expandUserPath: (value: string) => string
): Promise<string> {
  return resolveLocalReadPath(/^file:/i.test(rawTarget) ? rawTarget : expandUserPath(rawTarget))
}
