import { fileUrlToNativePath, LOCAL_CONNECTION_ID } from '@hermes/shared'

import {
  ambientOwnerConnectionId,
  capabilityScoped,
  hermesApi,
  type OwnerScope,
  sessionFileOwnerScope
} from '@/api/client'
import type { HermesConnection } from '@/global'
import { translateNow } from '@/i18n'
import {
  desktopFsCacheKey,
  type DesktopFsSessionScope,
  isReadFileErrorResult,
  readDesktopFileDataUrl
} from '@/lib/desktop-fs'
import { hostHas } from '@/lib/host-capabilities'
import { LruCache } from '@/lib/lru-cache'
import {
  hasAmbiguousRootedPrefix,
  hasAsciiControlChar,
  KNOWN_FILE_LINK_EXTENSIONS,
  MAX_FILE_LINK_TARGET_LENGTH,
  normalizeUrlForPrefixCheck,
  stripFileLinkFragment,
  trimAsciiSpaces
} from '@/lib/preview-targets'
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

export function mediaKind(path: string): MediaKind {
  return mediaInfo(path)?.kind ?? 'file'
}

// Markdown is renderable content, not an opaque download: the preview rail
// already knows how to render a `.md` file (rendered/source toggle), so the
// MEDIA delivery path routes these to a preview instead of a download link.
const MARKDOWN_EXTENSIONS = new Set(['md', 'markdown', 'mdown', 'mkd'])

const FILE_LINK_EXTENSIONS = new Set([...KNOWN_FILE_LINK_EXTENSIONS, ...Object.keys(MEDIA_BY_EXT)])

const URI_SCHEME_RE = /^[a-z][a-z0-9+.-]*:/i

// Common web TLDs rejected when they appear on the first path segment of a
// multi-segment relative link without `./` or `../` (`example.com/file.md`,
// `github.com/org/repo/README.md`) so scheme-less host/path strings are not
// mistaken for workspace directories.
const COMMON_HOST_TLDS = new Set([
  'ai',
  'app',
  'au',
  'biz',
  'ca',
  'cloud',
  'cn',
  'co',
  'com',
  'de',
  'dev',
  'edu',
  'eu',
  'fr',
  'gg',
  'gov',
  'info',
  'io',
  'jp',
  'me',
  'net',
  'nl',
  'org',
  'page',
  'site',
  'so',
  'tech',
  'to',
  'tv',
  'uk',
  'xyz'
])

function hasHostLikeFirstSegment(filePart: string): boolean {
  const slashIndex = filePart.search(/[\\/]/)

  if (slashIndex <= 0) {
    return false
  }

  const first = filePart.slice(0, slashIndex)

  if (first.startsWith('.')) {
    return false
  }

  const dot = first.lastIndexOf('.')

  return dot > 0 && COMMON_HOST_TLDS.has(first.slice(dot + 1).toLowerCase())
}

/**
 * True when `path` is a workspace-relative destination naming a file in the
 * session's working directory (`docs/guide.md`, `docs/project-status.md#todo`,
 * `./notes.txt`, `../other.md`).
 *
 * The known-extension check keeps web-style relative links and version labels
 * (`[plans](pricing)`, `[release](release.v2)`, `example.com/file.md`) out of
 * the preview pipeline. Bare single-segment filenames sharing a real TLD
 * (such as `README.md`, `setup.sh`, `main.rs`) remain eligible so root-level
 * workspace files resolve cleanly; prefer explicit `https://` for web URLs.
 */
export function isRelativeFileLinkTarget(path: string): boolean {
  if (!path || path.length > MAX_FILE_LINK_TARGET_LENGTH || hasAsciiControlChar(path)) {
    return false
  }

  const target = trimAsciiSpaces(path)
  const prefixCheck = normalizeUrlForPrefixCheck(target)

  if (
    !prefixCheck ||
    prefixCheck !== target ||
    prefixCheck.startsWith('#') ||
    /^www\./i.test(prefixCheck) ||
    URI_SCHEME_RE.test(prefixCheck) ||
    /^(?:[\\/]|~(?:[\\/]|$))/.test(prefixCheck) ||
    isBlockedRemoteFileMediaPath(target)
  ) {
    return false
  }

  const filePart = stripFileLinkFragment(prefixCheck)

  if (filePart.includes('?') || hasHostLikeFirstSegment(filePart)) {
    return false
  }

  const base = filePart.split(/[\\/]/).pop() ?? ''
  const dot = base.lastIndexOf('.')

  if (dot <= 0 || dot === base.length - 1) {
    return false
  }

  return FILE_LINK_EXTENSIONS.has(base.slice(dot + 1).toLowerCase())
}

export function isMarkdownDocumentPath(path: string): boolean {
  const ext = pathExtension(path, value => MARKDOWN_EXTENSIONS.has(value))

  return ext ? MARKDOWN_EXTENSIONS.has(ext) : false
}

export function mediaMime(path: string): string {
  return mediaInfo(path)?.mime ?? 'application/octet-stream'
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
  return `#media:${encodeURIComponent(path).replace(/\(/g, '%28').replace(/\)/g, '%29')}`
}

const MEDIA_IMAGE_HREF_PREFIX = '#media-image:'
const LOCAL_FILESYSTEM_IMAGE_TARGET_RE = /^(?:\/(?!(?:[/\\]|%2f|%5c))|~\/|[a-z]:[\\/])/i

/** Whether a markdown or tool image/file path targets the local filesystem
 *  rather than a remote UNC/SMB share (`\\\\host\\share`, `file://host/...`,
 *  `file:////host/...`, `/\\host\\...`) or contains ASCII control characters.
 *  Auto-rendered images and preview cards must never open outbound SMB
 *  sessions on Windows. */
export function isLocalFilesystemImageTarget(target: string): boolean {
  if (!target || target.length > MAX_FILE_LINK_TARGET_LENGTH || hasAsciiControlChar(target)) {
    return false
  }

  const trimmed = trimAsciiSpaces(target)
  const normalized = normalizeUrlForPrefixCheck(trimmed)

  if (!trimmed || normalized !== trimmed || hasAmbiguousRootedPrefix(trimmed)) {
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

    // `file:///C:docs/x.md` parses with an empty host yet names a drive-relative
    // path, and `%00` decodes to a control character: judge the native form too.
    return Boolean(
      nativePath &&
      !hasAsciiControlChar(nativePath) &&
      LOCAL_FILESYSTEM_IMAGE_TARGET_RE.test(nativePath) &&
      !hasAmbiguousRootedPrefix(nativePath)
    )
  }

  return LOCAL_FILESYSTEM_IMAGE_TARGET_RE.test(trimmed)
}

/** Whether a candidate image/media/file target names a remote UNC/SMB,
 *  ambiguous dot-segment rooted (`/.//evil`, `/..//evil`, `/docs/..//evil`), or
 *  remote-host `file://` path (including mixed `\/`, `/\`, embedded tab/CR/LF,
 *  leading NBSP/bidi/invisible format chars, and percent-encoded separator
 *  prefixes) that must not be auto-fetched or auto-classified on render. */
export function isBlockedRemoteFileMediaPath(target: string): boolean {
  const trimmed = trimAsciiSpaces(target)
  const normalized = normalizeUrlForPrefixCheck(target)

  if (!trimmed && !normalized) {
    return false
  }

  if (hasAmbiguousRootedPrefix(trimmed) || hasAmbiguousRootedPrefix(normalized)) {
    return true
  }

  return (isFileMediaPath(trimmed) || isFileMediaPath(normalized)) && !isLocalFilesystemImageTarget(trimmed)
}

/** Shared consumer validator for decoded `#preview/...` targets in chat:
 *  accepts validated `http(s)` preview URLs, local filesystem paths, and
 *  (when enabled) eligible workspace-relative file links. Crafted targets like
 *  `#preview/pricing` or ambiguous `/docs/..//guide.md` stay inert. */
export function isEligibleChatPreviewTarget(target: string, options?: { allowRelative?: boolean }): boolean {
  if (!target || target.length > MAX_FILE_LINK_TARGET_LENGTH || hasAsciiControlChar(target)) {
    return false
  }

  const trimmed = trimAsciiSpaces(target)
  const normalized = normalizeUrlForPrefixCheck(trimmed)

  if (!trimmed || normalized !== trimmed || isBlockedRemoteFileMediaPath(trimmed)) {
    return false
  }

  if (/^https?:\/\//i.test(trimmed)) {
    try {
      const parsed = new URL(trimmed)

      return parsed.protocol === 'http:' || parsed.protocol === 'https:'
    } catch {
      return false
    }
  }

  if (isLocalFilesystemImageTarget(trimmed)) {
    return true
  }

  return options?.allowRelative !== false && isRelativeFileLinkTarget(trimmed)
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

type NativeReadFileDataUrl = NonNullable<NonNullable<typeof window.hermesDesktop>['readFileDataUrl']>

async function readNativeHostMediaDataUrl(readFileDataUrl: NativeReadFileDataUrl, path: string): Promise<string> {
  const dataUrl = await readFileDataUrl(filePathFromMediaPath(path))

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

export async function resolveMediaDisplaySrc(path: string, owner?: OwnerScope, sessionId?: string): Promise<string> {
  if (isInlineMediaSrc(path) || !isFileMediaPath(path)) {
    return path
  }

  // A Docker agent's /workspace is its session's own sandbox. Only send
  // session_id alongside the profile/connection proven to own it; when the
  // owner is unknown, keep the read sessionless (#0ecbd041526).
  // sessionFileOwnerScope omits connectionId when the session lives on the
  // ambient connection, so restore LOCAL_CONNECTION_ID on local Electron
  // sessions to keep them on the native reader (honoring Settings size limits).
  const session = sessionId ? sessionFileOwnerScope(sessionId) : null
  const via: OwnerScope | undefined = session
    ? {
        ...session,
        ...(!session.connectionId && !isRemoteGateway() ? { connectionId: LOCAL_CONNECTION_ID } : {})
      }
    : owner
  const scopedSessionId = session && sessionId ? sessionId : undefined
  const nativeReader = window.hermesDesktop?.readFileDataUrl

  // An explicit local owner is this device, even with a remote foreground.
  // Keep the native reader and its configured size cap; the backend preview
  // endpoint has a separate fixed limit. A browser page's local connection is
  // the serving backend instead, whose bridge reads follow the foreground
  // profile; it takes the owner-pinned read below.
  if (via?.connectionId === LOCAL_CONNECTION_ID && hostHas('nativeHostFiles') && nativeReader) {
    return readNativeHostMediaDataUrl(nativeReader, path)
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
    return mediaExternalUrl(path)
  }

  return readNativeHostMediaDataUrl(nativeReader, path)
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
export async function resolveMediaPlaybackSrc(path: string, owner?: OwnerScope, sessionId?: string): Promise<string> {
  if (isInlineMediaSrc(path)) {
    return path
  }

  if (window.hermesDesktop && ['audio', 'video'].includes(mediaKind(path))) {
    // A Docker agent's /workspace is its session's own sandbox. The session id goes only with
    // the profile that owns it; with no known owner the clip names no session.
    const session = sessionId ? sessionFileOwnerScope(sessionId) : null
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
    return via?.connectionId?.trim() || isRemoteGateway() ? mediaGatewayStreamUrl(path, via) : mediaStreamUrl(path)
  }

  return resolveMediaDisplaySrc(path, owner, sessionId)
}

// Resolve a media path to a URL the shell can open. Remote mode rewrites
// gateway-local paths to an authenticated /api/files/download URL (the file
// lives on the gateway, not this disk); local mode keeps the file:// form.
// The browser-hosted Desktop's token grants host shells and never enters a
// URL: its gateway files save through the ticketed bridge
// (downloadGatewayMediaFile) instead. A data: or blob: URL is no gateway
// path: it stays as it is, on every host.
export function mediaExternalUrl(path: string): string {
  if (/^(?:https?|data|blob):/i.test(path)) {
    return path
  }

  if (isRemoteGateway()) {
    const conn = $connection.get()

    if (conn?.baseUrl && conn.token && hostHas('urlTokenAuth')) {
      const file = encodeURIComponent(filePathFromMediaPath(path))

      return `${conn.baseUrl}/api/files/download?path=${file}&token=${encodeURIComponent(conn.token)}`
    }
  }

  return /^file:/i.test(path) ? path : pathToLocalFileUrl(path)
}

// Remote gateway audio/video is proxied by the Electron main process. OAuth
// connections intentionally expose no static token to the renderer, so a bare
// HTTPS source cannot authenticate reliably. The custom protocol keeps secrets
// out of renderer URLs while forwarding Range requests to /api/files/stream.
export function mediaGatewayStreamUrl(path: string, owner?: OwnerScope): string {
  const conn = $connection.get()
  const ownerConnectionId = owner?.connectionId?.trim() || undefined
  const ownerProfile = owner?.profile?.trim() || undefined

  if (ownerConnectionId || isRemoteGateway()) {
    const file = encodeURIComponent(path)
    const connectionId = ownerConnectionId ?? conn?.connectionId
    const profile = ownerConnectionId ? ownerProfile : ownerProfile || conn?.profile

    const scope = [
      connectionId ? `connectionId=${encodeURIComponent(connectionId)}` : '',
      profile ? `profile=${encodeURIComponent(profile)}` : ''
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
export function mediaStreamUrl(path: string): string {
  return `hermes-media://stream/${encodeURIComponent(filePathFromMediaPath(path))}`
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
    return isLocalFilesystemImageTarget(decoded) ? trimAsciiSpaces(decoded) : null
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
