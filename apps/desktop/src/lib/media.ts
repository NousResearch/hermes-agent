import { fileUrlToNativePath, LOCAL_CONNECTION_ID, withoutLineReference } from '@hermes/shared'

import {
  ambientOwnerConnectionId,
  capabilityScoped,
  hermesApi,
  type OwnerScope,
  sessionFileOwnerScope
} from '@/api/client'
import type { HermesConnection } from '@/global'
import { translateNow } from '@/i18n'
import { resolveAgentHostPath } from '@/lib/agent-path'
import { desktopFsCacheKey, type DesktopFsSessionScope, isReadFileErrorResult, readDesktopFileDataUrl } from '@/lib/desktop-fs'
import { hostHas } from '@/lib/host-capabilities'
import { LruCache } from '@/lib/lru-cache'
import { LANGUAGE_BY_EXT } from '@/lib/preview-file-target'
import { profileRunsElsewhere } from '@/lib/profile-override'
import { capitalize } from '@/lib/text'
import { notify, notifyError } from '@/store/notifications'
import { $connection } from '@/store/session'

export type MediaKind = 'audio' | 'image' | 'video' | 'file'

interface MediaInfo {
  kind: MediaKind
  mime: string
}

const MEDIA_BY_EXT: Record<string, MediaInfo> = {
  avi: { kind: 'video', mime: 'video/x-msvideo' },
  bmp: { kind: 'image', mime: 'image/bmp' },
  flac: { kind: 'audio', mime: 'audio/flac' },
  gif: { kind: 'image', mime: 'image/gif' },
  jpeg: { kind: 'image', mime: 'image/jpeg' },
  jpg: { kind: 'image', mime: 'image/jpeg' },
  m4a: { kind: 'audio', mime: 'audio/mp4' },
  mkv: { kind: 'video', mime: 'video/x-matroska' },
  mov: { kind: 'video', mime: 'video/quicktime' },
  mp3: { kind: 'audio', mime: 'audio/mpeg' },
  mp4: { kind: 'video', mime: 'video/mp4' },
  ogg: { kind: 'audio', mime: 'audio/ogg' },
  opus: { kind: 'audio', mime: 'audio/ogg; codecs=opus' },
  png: { kind: 'image', mime: 'image/png' },
  svg: { kind: 'image', mime: 'image/svg+xml' },
  wav: { kind: 'audio', mime: 'audio/wav' },
  webm: { kind: 'video', mime: 'video/webm' },
  webp: { kind: 'image', mime: 'image/webp' }
}

// A native path may contain a literal `#` or `?` (`C:\Music\track #07.mp3`).
// Cutting the path there drops the extension, so a playable file is typed as
// a plain file. A real URL still loses its query and fragment first.
function pathExtension(path: string, known: (ext: string) => boolean): string | undefined {
  const extOf = (value: string): string | undefined => {
    const base = value.split(/[\\/]/).pop() ?? ''
    const dot = base.lastIndexOf('.')

    if (dot <= 0 || dot === base.length - 1) {
      return undefined
    }

    return base.slice(dot + 1).toLowerCase()
  }

  const isUrl = /^[a-z][a-z0-9+.-]*:/i.test(path) && !/^[a-z]:[\\/]/i.test(path)

  if (isUrl) {
    return extOf(path.split(/[?#]/, 1)[0] ?? '')
  }

  const literal = extOf(path)

  if (literal && known(literal)) {
    return literal
  }

  return extOf(path.split(/[?#]/, 1)[0] ?? '')
}

function mediaInfo(path: string): MediaInfo | undefined {
  const ext = pathExtension(path, value => Object.prototype.hasOwnProperty.call(MEDIA_BY_EXT, value))

  return ext ? MEDIA_BY_EXT[ext] : undefined
}

// A genuinely extensionless remote (http/https) URL — `images.unsplash.com/photo-…`,
// `picsum.photos/200` — is almost always an image, but `mediaInfo`'s extension
// strip (which also drops any query string) finds no extension and falls through
// to `file`, so MediaAttachment blocks it as "Image blocked". Treat those as
// images. A remote URL that *does* carry an extension (`.pdf`, `.txt`, …) stays a
// `file`: coercing a document to an image would bypass MediaAttachment's file
// path and fail thumbnail loading.
function isExtensionlessRemoteUrl(path: string): boolean {
  if (!/^https?:/i.test(path)) {
    return false
  }

  try {
    const segment = new URL(path).pathname.split('/').filter(Boolean).pop() ?? ''

    return !segment.includes('.')
  } catch {
    return false
  }
}

export function mediaKind(path: string): MediaKind {
  const info = mediaInfo(path)

  if (info) {
    return info.kind
  }

  return isExtensionlessRemoteUrl(path) ? 'image' : 'file'
}

// Markdown is renderable content, not an opaque download: the preview rail
// already knows how to render a `.md` file (rendered/source toggle), so the
// MEDIA delivery path routes these to a preview instead of a download link.
const MARKDOWN_EXTENSIONS = new Set(['md', 'markdown', 'mdown', 'mkd'])

// Documents and data files the preview rail and media pipeline both know how to
// open, so a link to one needs no inline player — only a view-time door.
const FILE_LINK_EXTENSIONS = new Set([
  ...MARKDOWN_EXTENSIONS,
  ...Object.keys(MEDIA_BY_EXT),
  ...Object.keys(LANGUAGE_BY_EXT).map(ext => ext.slice(1)),
  '7z',
  'bz2',
  'cfg',
  'conf',
  'csv',
  'doc',
  'docx',
  'gz',
  'htm',
  'html',
  'ini',
  'json',
  'log',
  'odt',
  'pdf',
  'ppt',
  'pptx',
  'rtf',
  'tar',
  'toml',
  'tsv',
  'txt',
  'xls',
  'xlsx',
  'xml',
  'yaml',
  'yml',
  'zip'
])

export function isMarkdownDocumentPath(path: string): boolean {
  const ext = pathExtension(path, value => MARKDOWN_EXTENSIONS.has(value))

  return ext ? MARKDOWN_EXTENSIONS.has(ext) : false
}

// Any `scheme:` prefix — `https:`, `mailto:`, `file:`, `data:`. A target that
// carries one is a URI, never a workspace-relative file path.
const URI_SCHEME_RE = /^[a-z][a-z0-9+.-]*:/i

// `github.com/org/repo/README.md`: a web address written without its scheme.
const HOST_FIRST_RE = /^[\w-]+(?:\.[\w-]+)+[\\/]/

/**
 * True when `path` is a workspace-relative destination to a file the agent
 * could have written: `docs/report.md`, `./notes.txt`, `../src/app.ts:42`.
 *
 * Such a link names a file on the AGENT's machine, so it goes through the
 * preview pipeline like an absolute path (#131842). It is resolved at VIEW time
 * against the session's cwd, so one transcript opens from any machine.
 *
 * The known-extension requirement separates a file from a web-style relative
 * link: `[plans](pricing)` and `[release](release.v2)` name routes and labels.
 */
export function isRelativeFileLinkTarget(path: string): boolean {
  const target = path.trim()
  const file = withoutLineReference(target) ?? target

  if (/^(?:[#~\\/]|$)/.test(file) || URI_SCHEME_RE.test(file) || HOST_FIRST_RE.test(file)) {
    return false
  }

  const ext = file.split(/[?#]/, 1)[0]?.split('.').pop()?.toLowerCase()

  return ext ? FILE_LINK_EXTENSIONS.has(ext) : false
}

export function mediaMime(path: string): string {
  const info = mediaInfo(path)

  if (info) {
    return info.mime
  }

  // Mirror mediaKind: only genuinely extensionless remote URLs are images.
  return isExtensionlessRemoteUrl(path) ? 'image/' : 'application/octet-stream'
}

export function mediaName(path: string): string {
  // `C:\Users\…` parses as a URL with scheme `c:`; a drive letter is a path, not a scheme.
  if (!/^[A-Za-z]:[\\/]/.test(path)) {
    try {
      return new URL(path).pathname.split('/').filter(Boolean).pop() || path
    } catch {
      // not a URL — fall through to the path split
    }
  }

  return path.split(/[\\/]/).filter(Boolean).pop() || path
}

export function mediaMarkdownHref(path: string): string {
  return `#media:${encodeURIComponent(path)}`
}

const MEDIA_IMAGE_HREF_PREFIX = '#media-image:'
const LOCAL_FILESYSTEM_IMAGE_TARGET_RE = /^(?:\/(?!(?:[/\\]|%2f|%5c))|~\/|[a-z]:[\\/])/i
const REMOTE_UNC_OR_MIXED_PREFIX_RE = /^(?:[\\/]{2}|[\\/](?:%2f|%5c))/i

/** Whether a markdown or tool image path targets the local filesystem rather
 *  than a remote UNC/SMB share (`\\host\share`, `file://host/...`,
 *  `file:////host/...`, `/\host\...`). Auto-rendered images must never open
 *  outbound SMB sessions on Windows. */
export function isLocalFilesystemImageTarget(target: string): boolean {
  const trimmed = target.trim()

  if (!trimmed) {
    return false
  }

  if (/^file:/i.test(trimmed)) {
    if (!/^file:\/\/\//i.test(trimmed)) {
      return false
    }

    try {
      const parsed = new URL(trimmed)

      if (parsed.protocol !== 'file:' || parsed.hostname !== '') {
        return false
      }

      if (!parsed.pathname.startsWith('/') || parsed.pathname.startsWith('//')) {
        return false
      }
    } catch {
      return false
    }

    const nativePath = fileUrlToNativePath(trimmed)

    return Boolean(nativePath && !REMOTE_UNC_OR_MIXED_PREFIX_RE.test(nativePath))
  }

  return LOCAL_FILESYSTEM_IMAGE_TARGET_RE.test(trimmed)
}

/** Whether a candidate image/media src names a remote UNC/SMB or remote-host
 *  `file://` path (including mixed `\/`, `/\`, and percent-encoded separator
 *  prefixes) that must not be auto-fetched on render. */
export function isBlockedRemoteFileMediaPath(target: string): boolean {
  const trimmed = target.trim()

  if (!trimmed) {
    return false
  }

  if (REMOTE_UNC_OR_MIXED_PREFIX_RE.test(trimmed)) {
    return true
  }

  return isFileMediaPath(trimmed) && !isLocalFilesystemImageTarget(trimmed)
}

export function mediaImageMarkdownHref(path: string): string {
  // Escape `~` and parentheses so home-relative paths (`~/...`) and filenames
  // like `Screenshot (1).png` cannot trigger GFM strikethrough, lone-tilde
  // escaping, or premature Markdown link termination.
  return `${MEDIA_IMAGE_HREF_PREFIX}${encodeURIComponent(path)
    .replace(/~/g, '%7E')
    .replace(/\(/g, '%28')
    .replace(/\)/g, '%29')}`
}

/**
 * Escape only the URL-structural characters in a filesystem path so the
 * WHATWG parser (and Node's `fileURLToPath` in the main process) keeps the
 * whole path: a raw `#`/`?` is parsed as fragment/query and truncates the
 * path, and a raw `%` that isn't a valid hex escape makes decoding throw.
 * Spaces, unicode, Windows drive letters and a leading `~/` stay literal for
 * the main process to expand (#84361).
 */
export function pathToLocalFileUrl(path: string): string {
  if (/^file:/i.test(path)) {
    return path
  }

  const escaped = path.replace(/%/g, '%25').replace(/#/g, '%23').replace(/\?/g, '%3F')

  return `file://${escaped}`
}

export function isInlineMediaSrc(path: string): boolean {
  return /^(?:https?|data):/i.test(path)
}

export function isArtifactFilePath(path: string): boolean {
  return /^(?:file:|\/|[~.][\\/]|\.\.[\\/]|[a-z]:[\\/]|\\\\)/i.test(path)
}

export function isFileMediaPath(path: string): boolean {
  return /^(?:file:|\/|~\/|[a-z]:[\\/]|\\\\)/i.test(path)
}

// Native previews can read local WSL files through the Windows bridge.
export function deferNetworkPreview(target: string): boolean {
  const localWsl = /^[\\/]{2}(?:wsl\$|wsl\.localhost)[\\/]/i.test(filePathFromMediaPath(target))

  const localDrive = /^file:/i.test(target) && /^[a-z]:[\\/]/i.test(fileUrlToNativePath(target) ?? '')

  return !localWsl && !localDrive && isBlockedRemoteFileMediaPath(target)
}

type NativeReadFileDataUrl = NonNullable<NonNullable<typeof window.hermesDesktop>['readFileDataUrl']>

export type MediaReadIntent = 'automatic' | 'open'

async function readNativeHostMediaDataUrl(
  readFileDataUrl: NativeReadFileDataUrl,
  path: string,
  intent: MediaReadIntent,
  scope: DesktopFsSessionScope
): Promise<string> {
  if (intent === 'automatic' && deferNetworkPreview(path)) {
    return ''
  }

  const filePath = filePathFromMediaPath(path)
  const readIntent = intent === 'open' ? undefined : 'automatic'
  let dataUrl = await readFileDataUrl(filePath, readIntent)

  // A docker agent's container path misses on this disk; retry once with its host path (#143098).
  if (isReadFileErrorResult(dataUrl)) {
    const hostPath = await resolveAgentHostPath(filePath, scope)
    dataUrl = hostPath ? await readFileDataUrl(hostPath, readIntent) : dataUrl
  }

  if (isReadFileErrorResult(dataUrl)) {
    throw new Error(dataUrl.message || `Media file read failed: ${dataUrl.error}`)
  }

  return dataUrl
}

async function readOwnerMediaDataUrl(path: string, via: OwnerScope, sessionId?: string): Promise<string> {
  const query = `path=${encodeURIComponent(filePathFromMediaPath(path))}${
    sessionId ? `&session_id=${encodeURIComponent(sessionId)}` : ''
  }`

  const result = await hermesApi<string | { dataUrl?: string }>({
    path: `/api/fs/read-data-url?${query}`,
    ...(via.connectionId ? { connectionId: via.connectionId } : {}),
    ...(via.profile ? { profile: via.profile } : {})
  })

  return typeof result === 'string' ? result : result.dataUrl || ''
}

function ownedFsScope(via: OwnerScope | undefined, sessionId?: string): DesktopFsSessionScope {
  return { owner: { connectionId: via?.connectionId ?? undefined, profile: via?.profile ?? undefined }, sessionId }
}

function mediaSessionOwner(sessionId?: string, indexedOwner?: OwnerScope): null | OwnerScope {
  const indexed = indexedOwner?.profile ? indexedOwner : null

  return sessionId ? (sessionFileOwnerScope(sessionId) ?? indexed) : null
}

// sessionFileOwnerScope omits connectionId when the session lives on the
// ambient connection, so restore LOCAL_CONNECTION_ID on local Electron
// sessions to keep them on the native reader (honoring Settings size limits).
function sessionReadOwner(sessionId?: string, indexedOwner?: OwnerScope): null | OwnerScope {
  const session = mediaSessionOwner(sessionId, indexedOwner)

  return session && !session.connectionId && !isRemoteGateway()
    ? { ...session, connectionId: LOCAL_CONNECTION_ID }
    : session
}

export async function resolveMediaDisplaySrc(
  path: string,
  owner?: OwnerScope,
  sessionId?: string,
  intent: MediaReadIntent = 'automatic',
  /** `owner` is known to own `sessionId` (an indexed chat), even when no chat list here has it. */
  ownsSession = false
): Promise<string> {
  if (isInlineMediaSrc(path) || !isFileMediaPath(path)) {
    return path
  }

  // A Docker agent's /workspace is its session's own sandbox. Only send
  // session_id alongside the profile/connection proven to own it; when the
  // owner is unknown, keep the read sessionless (#0ecbd041526).
  const session = sessionReadOwner(sessionId, ownsSession ? owner : undefined)
  const via = session ?? owner
  const scopedSessionId = session ? sessionId : undefined
  const nativeReader = window.hermesDesktop?.readFileDataUrl

  // An explicit local owner is this device, even with a remote foreground,
  // unless its profile has a remote override: that gateway has the file (#174620).
  // Keep the native reader and its configured size cap; the backend preview
  // endpoint has a separate fixed limit. A browser page's local connection is
  // the serving backend instead, whose bridge reads follow the foreground
  // profile; it takes the owner-pinned read below.
  const scope = ownedFsScope(via, scopedSessionId)

  if (
    via?.connectionId === LOCAL_CONNECTION_ID &&
    hostHas('nativeHostFiles') &&
    nativeReader &&
    !(await profileRunsElsewhere(via.profile))
  ) {
    return readNativeHostMediaDataUrl(nativeReader, path, intent, scope)
  }

  // A tile can belong to a different gateway than the foreground. Pin both
  // halves at read admission rather than resolving them when the read settles.
  if (window.hermesDesktop && (via?.connectionId || via?.profile)) {
    return readOwnerMediaDataUrl(path, via, scopedSessionId)
  }

  if (window.hermesDesktop && isRemoteGateway()) {
    return gatewayMediaDataUrl(path, scopedSessionId ? { sessionId: scopedSessionId } : undefined)
  }

  if (!nativeReader) {
    return mediaExternalUrl(path, via, scopedSessionId)
  }

  return readNativeHostMediaDataUrl(nativeReader, path, intent, scope)
}

export interface MediaImageDimensions {
  width: number
  height: number
}

// Decoded geometry only: never retain image bytes/data URLs for every visited
// transcript. A miss costs a letterboxed first display, not a collapsed row.
// 'broken' remembers a failed load so a remount starts as a text line instead
// of reserving a frame that collapses again.
const imageDimensions = new LruCache<string, 'broken' | MediaImageDimensions>(512)

export function mediaImageKey(
  path: string,
  connection: HermesConnection | null,
  owner?: OwnerScope,
  sessionId?: string
): string {
  // File reads ignore URL query/fragment, but callers can use them to identify
  // a new revision. Keep them in the geometry key while joining proven aliases.
  const revision = /^file:/i.test(path) ? (path.match(/[?#].*$/)?.[0] ?? '') : ''

  return JSON.stringify([
    owner?.connectionId ||
      connection?.connectionId ||
      desktopFsCacheKey(connection && { ...connection, profile: owner?.profile ?? connection.profile }),
    owner?.profile ?? connection?.profile ?? '',
    mediaSourceIdentity(path),
    revision,
    ...(sessionId ? [sessionId] : [])
  ])
}

// Inline sources are the bytes themselves (often megabytes) and this key is
// rebuilt every render. Length plus head (format header, usually the size)
// and tail keeps it small and cacheable; a collision can only borrow another
// image's frame shape, never its pixels.
function mediaSourceIdentity(path: string): string {
  return /^data:/i.test(path) && path.length > 512
    ? `data#${path.length}:${path.slice(0, 160)}:${path.slice(-96)}`
    : filePathFromMediaPath(path)
}

export function validImageDimensions(width: unknown, height: unknown): MediaImageDimensions | undefined {
  const w = Number(width)
  const h = Number(height)

  return Number.isFinite(w) && w > 0 && Number.isFinite(h) && h > 0 ? { width: w, height: h } : undefined
}

export function getMediaImageDimensions(key: string): MediaImageDimensions | undefined {
  const entry = imageDimensions.get(key)

  return entry === 'broken' ? undefined : entry
}

export function isKnownBrokenMediaImage(key: string): boolean {
  return imageDimensions.get(key) === 'broken'
}

// A pathological URL can still make a huge key; keep this metadata cache from
// becoming a second copy of it.
function rememberMediaImage(key: string, entry: 'broken' | MediaImageDimensions): void {
  if (key.length <= 4096) {
    imageDimensions.set(key, entry)
  }
}

export function rememberMediaImageDimensions(key: string, width: number, height: number): void {
  const dimensions = validImageDimensions(width, height)

  if (dimensions) {
    rememberMediaImage(key, dimensions)
  }
}

export function rememberMediaImageFailure(key: string): void {
  rememberMediaImage(key, 'broken')
}

// Audio/video need a seekable source instead of a whole-file data URL. Keep
// remote URLs untouched. The Webapp supplies an authenticated HTTP source;
// Electron's media protocol reads local files or proxies remote gateways.
export async function resolveMediaPlaybackSrc(
  path: string,
  owner?: OwnerScope,
  sessionId?: string,
  /** As in `resolveMediaDisplaySrc`: `owner` is known to own `sessionId`, even when no chat list here has it. */
  ownsSession = false
): Promise<string> {
  if (isInlineMediaSrc(path)) {
    return path
  }

  if (window.hermesDesktop && ['audio', 'video'].includes(mediaKind(path))) {
    // A Docker agent's /workspace is its session's own sandbox. The session id goes only with
    // the profile that owns it; with no known owner the clip names no session.
    const session = mediaSessionOwner(sessionId, ownsSession ? owner : undefined)
    const inheritOwnerConnection = Boolean(
      session &&
        !session.connectionId &&
        owner?.connectionId &&
        !ambientOwnerConnectionId() &&
        (!owner.profile || owner.profile === session.profile)
    )
    const via: OwnerScope | undefined = session
      ? { ...session, ...(inheritOwnerConnection ? { connectionId: owner?.connectionId } : {}) }
      : owner

    if (window.hermesDesktop.getGatewayFileStreamUrl) {
      const conn = $connection.get()

      // A tile keeps its owner's profile for every ticket, renewals included, as its image reads do.
      return window.hermesDesktop.getGatewayFileStreamUrl({
        connectionId: via?.connectionId || conn?.connectionId,
        // The gateway OS owns file-URI conversion, including drive letters and UNC hosts.
        path,
        profile: via?.profile || conn?.profile,
        ...(session ? { sessionId } : {})
      })
    }

    // A pinned owner, `local` included, may follow a profile SSH/URL override, so main resolves
    // that owner's backend before reading the clip from this disk or its gateway.
    const ownedSessionId = session ? sessionId : undefined

    if (via?.connectionId?.trim() || isRemoteGateway()) {
      return mediaGatewayStreamUrl(path, via, ownedSessionId)
    }

    // The disk-first URL would play this computer's file at the same path (#174620).
    return (await profileRunsElsewhere(via?.profile))
      ? mediaGatewayStreamUrl(path, { ...via, connectionId: LOCAL_CONNECTION_ID }, ownedSessionId)
      : mediaStreamUrl(path, via, ownedSessionId)
  }

  return resolveMediaDisplaySrc(path, owner, sessionId, 'automatic', ownsSession)
}

// Resolve a media path to a URL the shell can open. Remote mode rewrites
// gateway-local paths to an authenticated /api/files/download URL (the file
// lives on the gateway, not this disk); local mode keeps the file:// form.
// The owner's profile and session id ride along: the gateway resolves an
// agent's container path in the profile that owns the session.
// The browser-hosted Desktop's token grants host shells and never enters a
// URL: its gateway files save through the ticketed bridge
// (downloadGatewayMediaFile) instead. A data: or blob: URL is no gateway
// path: it stays as it is, on every host.
export function mediaExternalUrl(path: string, owner?: OwnerScope, sessionId?: string): string {
  if (/^(?:https?|data|blob):/i.test(path)) {
    return path
  }

  if (isRemoteGateway()) {
    const conn = $connection.get()

    if (conn?.baseUrl && conn.token && hostHas('urlTokenAuth')) {
      const file = encodeURIComponent(filePathFromMediaPath(path))
      // The gateway resolves an agent's container path in the profile that owns
      // the session; without that scope it reads the launch profile's sandbox.
      // A scope that names another gateway is not this URL's.
      const ownerConnection = owner?.connectionId?.trim()
      const ownGateway = !ownerConnection || !conn.connectionId || ownerConnection === conn.connectionId.trim()
      const scope = [
        `path=${file}`,
        `token=${encodeURIComponent(conn.token)}`,
        ownGateway && owner?.profile ? `profile=${encodeURIComponent(owner.profile)}` : '',
        ownGateway && sessionId ? `session_id=${encodeURIComponent(sessionId)}` : ''
      ].filter(Boolean)

      return `${conn.baseUrl}/api/files/download?${scope.join('&')}`
    }
  }

  return /^file:/i.test(path) ? path : pathToLocalFileUrl(path)
}

// Remote gateway audio/video is proxied by the Electron main process. OAuth
// connections intentionally expose no static token to the renderer, so a bare
// HTTPS source cannot authenticate reliably. The custom protocol keeps secrets
// out of renderer URLs while forwarding Range requests to /api/files/stream.
// `sessionId` (only with the profile that owns the session) lets the gateway
// resolve a session-relative path, which it refuses without one (#167008), and
// a path only the chat's Docker sandbox has.
export function mediaGatewayStreamUrl(path: string, owner?: OwnerScope, sessionId?: string): string {
  const conn = $connection.get()
  const ownerConnectionId = owner?.connectionId?.trim() || undefined
  const ownerProfile = owner?.profile?.trim() || undefined

  if (ownerConnectionId || isRemoteGateway()) {
    const file = encodeURIComponent(path)
    const connectionId = ownerConnectionId ?? conn?.connectionId
    const profile = ownerConnectionId ? ownerProfile : ownerProfile || conn?.profile

    const scope = [
      connectionId ? `connectionId=${encodeURIComponent(connectionId)}` : '',
      profile ? `profile=${encodeURIComponent(profile)}` : '',
      sessionId ? `sessionId=${encodeURIComponent(sessionId)}` : ''
    ]
      .filter(Boolean)
      .join('&')

    return `hermes-media://remote/${file}${scope ? `?${scope}` : ''}`
  }

  return mediaExternalUrl(path)
}

// Custom Electron scheme (registered in electron/main.ts) that streams a local
// file with Range support. Used for audio/video so playback bypasses the data
// URL size cap and supports seeking. `path` may be a plain path or `file://…`.
// The owning chat rides along for a path only its Docker sandbox has.
export function mediaStreamUrl(path: string, owner?: OwnerScope, sessionId?: string): string {
  const query = sessionId ? `?${new URLSearchParams({ profile: owner?.profile || 'default', sessionId })}` : ''

  return `hermes-media://stream/${encodeURIComponent(filePathFromMediaPath(path))}${query}`
}

export function mediaPathFromMarkdownHref(href?: string): string | null {
  if (!href?.startsWith('#media:')) {
    return null
  }

  try {
    return decodeURIComponent(href.slice('#media:'.length))
  } catch {
    return null
  }
}

export function mediaImagePathFromMarkdownHref(href?: string): string | null {
  if (!href?.startsWith(MEDIA_IMAGE_HREF_PREFIX)) {
    return null
  }

  try {
    const decoded = decodeURIComponent(href.slice(MEDIA_IMAGE_HREF_PREFIX.length))

    // Only accept local filesystem destinations that `rewriteFilesystemImages`
    // emits; reject hand-authored remote/protocol-relative/data URLs and UNC or
    // remote-host file:// targets so they cannot bypass Streamdown's hardening
    // or trigger zero-click Windows SMB authentication.
    return isLocalFilesystemImageTarget(decoded) ? decoded.trim() : null
  } catch {
    return null
  }
}

// A drive or UNC URL becomes its Windows path (`C:\…`, `\\host\share\…`): the
// desktop fs bridge and the gateway's fs routes open those on Windows, while
// the URL's own `/C:/…` pathname opens nothing there. A URL that does not
// decode, or encodes a separator, keeps its text undecoded.
export function filePathFromMediaPath(path: string): string {
  if (!/^file:/i.test(path)) {
    return path
  }

  return fileUrlToNativePath(path) ?? path.replace(/^file:\/\//i, '')
}

// True when this desktop shell is wired to a remote gateway. Local media paths
// then live on the gateway machine, not this disk, so we fetch them over the API.
export function isRemoteGateway(): boolean {
  return $connection.get()?.mode === 'remote'
}

// Fetch gateway-local media as a data URL via the authenticated desktop FS
// bridge. Remote Desktop artifacts can live anywhere the gateway can read
// (workspace, skills, ~/.hermes/cache, etc.); /api/media is intentionally
// narrower and rejects non-images plus images outside its media roots.
export async function gatewayMediaDataUrl(path: string, scope?: DesktopFsSessionScope): Promise<string> {
  return readDesktopFileDataUrl(filePathFromMediaPath(path), scope)
}

/** Retry an inline remote image through the gateway's authenticated proxy
 * (#74564). A client on a restricted network cannot reach the image CDN
 * directly, but the gateway that GENERATED the image can; ask it to fetch the
 * bytes and hand them back as a data URL. Returns '' when the gateway rejects
 * or cannot fetch the URL (unknown host, not an image, too large) — the caller
 * keeps the failed direct src so the row still renders its fallback. */
export async function gatewayImageProxyDataUrl(url: string, owner?: OwnerScope): Promise<string> {
  if (!/^https?:/i.test(url)) {
    return ''
  }

  try {
    const result = await hermesApi<string | { dataUrl?: string }>({
      path: `/api/media/proxy?url=${encodeURIComponent(url)}`,
      ...(owner?.connectionId ? { connectionId: owner.connectionId } : {}),
      ...(owner?.profile ? { profile: owner.profile } : {})
    })

    return typeof result === 'string' ? result : result.dataUrl || ''
  } catch {
    return ''
  }
}

export interface GatewayFileSaveResult {
  canceled?: boolean
  path?: string
  saved: boolean
}

export interface GatewayFileOrigin {
  /** Backend that owns `path`, fixed when the path was read (see
   *  `captureGatewayFileDownload`). It replaces the window's active connection
   *  outright: an absent `connectionId` keeps legacy profile-pool routing, and
   *  an explicit `local` stays pinned when the registry primary is remote. */
  owner?: OwnerScope
  /** Profile of the session that produced the file (artifacts). */
  profile?: string
  sessionId?: string
  suggestedName?: string
}

// Replacement for opening gateway-local file paths with file://. The host bridge
// handles authentication and saving: Electron uses its native save dialog, while
// the Webapp uses the browser's download manager. Neither path loads the file
// through the capped data-URL preview endpoint. Every renderer gateway-file save
// resolves its backend here.
export async function downloadGatewayMediaFile(
  path: string,
  origin: GatewayFileOrigin = {}
): Promise<GatewayFileSaveResult> {
  // URI conversion belongs to the gateway OS, not the renderer's URL parser.
  if (!path?.trim()) {
    throw new Error('Missing gateway file path')
  }

  if (!window.hermesDesktop?.saveGatewayFile) {
    throw new Error('Desktop file download bridge is unavailable')
  }

  const conn = $connection.get()
  // A session id travels with the profile that owns the session: the gateway looks it up there.
  // A pinned owner or profile is the caller's answer; an unknown owner keeps the window's profile.
  const session = origin.sessionId && !origin.owner && !origin.profile ? sessionFileOwnerScope(origin.sessionId) : null

  const owner = origin.owner ?? {
    connectionId: session?.connectionId || conn?.connectionId,
    profile: session?.profile ?? origin.profile ?? conn?.profile
  }

  return window.hermesDesktop.saveGatewayFile({
    ...(owner.connectionId ? { connectionId: owner.connectionId } : {}),
    path,
    ...(owner.profile ? { profile: owner.profile } : {}),
    ...(origin.sessionId ? { sessionId: origin.sessionId } : {}),
    suggestedName:
      origin.suggestedName ||
      mediaName(path).replace(/(?:%[0-9a-f]{2})+/gi, encoded => {
        try {
          return decodeURIComponent(encoded)
        } catch {
          return encoded
        }
      })
  })
}

/** A user-initiated gateway file save with the shared feedback: a brief
 *  "Saved" toast, a "Download failed" toast carrying the reason, and silence
 *  when the user cancels the save dialog. Never rejects. */
export async function downloadGatewayFileWithFeedback(path: string, origin?: GatewayFileOrigin): Promise<void> {
  try {
    const result = await downloadGatewayMediaFile(path, origin)

    if (result.saved) {
      notify({ durationMs: 1500, kind: 'info', message: translateNow('fileMenu.downloadSaved') })
    }
  } catch (error) {
    notifyError(error, translateNow('fileMenu.downloadFailed'))
  }
}

/** Capture a gateway file download alongside a REST read, never at click time:
 *  a cached resource belongs to the connection/profile that returned it, not
 *  to whichever backend is focused when the user clicks. The path stays on the
 *  gateway; only Electron's authenticated save bridge sees it. */
export function captureGatewayFileDownload() {
  const { connectionId, profile } = capabilityScoped()

  return (path: string, suggestedName: string) =>
    downloadGatewayFileWithFeedback(path, { owner: { connectionId, profile }, suggestedName })
}

export function mediaDisplayLabel(path: string): string {
  const escaped = mediaName(path).replace(/[[\]\\]/g, '\\$&')
  const kind = mediaKind(path)

  return `${capitalize(kind)}: ${escaped}`
}
