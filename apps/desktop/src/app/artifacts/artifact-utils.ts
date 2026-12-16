import { fileUrlToNativePath, LOCAL_CONNECTION_ID } from '@hermes/shared'

import { userTurnAttachmentRefs } from '@/lib/chat-messages/hydration'
import { mediaTagValues } from '@/lib/chat-messages/parts'
import { hostHas } from '@/lib/host-capabilities'
import { splitFencedCode } from '@/lib/markdown-preprocess'
import {
  downloadGatewayMediaFile,
  type GatewayFileOrigin,
  isArtifactFilePath,
  isFileMediaPath,
  isRemoteGateway,
  mediaExternalUrl,
  mediaPathFromMarkdownHref,
  resolveMediaDisplaySrc
} from '@/lib/media'
import { notifyError } from '@/store/notifications'
import type { SessionInfo, SessionMessage, SessionMessagesResponse } from '@/types/hermes'

export type ArtifactKind = 'image' | 'file' | 'link'
export type ArtifactFilter = 'all' | ArtifactKind
export const ARTIFACT_FILTERS: readonly ArtifactFilter[] = ['all', 'image', 'file', 'link']

/** Where a record came from: a file the user attached to a turn, or one the agent delivered. */
export type ArtifactOrigin = 'generated' | 'uploaded'
export type ArtifactOriginFilter = 'any' | ArtifactOrigin
export const ARTIFACT_ORIGIN_FILTERS: readonly ArtifactOriginFilter[] = ['generated', 'uploaded', 'any']

/** What kind of document a record is, read from its media type or extension (never its label). */
export type ArtifactFormat =
  | 'archive'
  | 'audio'
  | 'document'
  | 'image'
  | 'other'
  | 'pdf'
  | 'presentation'
  | 'spreadsheet'
  | 'text'
  | 'video'
  | 'web'

export type ArtifactFormatFilter = 'any' | ArtifactFormat

export const ARTIFACT_FORMAT_FILTERS: readonly ArtifactFormatFilter[] = [
  'any',
  'pdf',
  'spreadsheet',
  'document',
  'presentation',
  'text',
  'image',
  'audio',
  'video',
  'archive',
  'web',
  'other'
]

export interface ArtifactRecord {
  id: string
  kind: ArtifactKind
  value: string
  href: string
  label: string
  sessionId: string
  profile?: string
  /** The connection (machine) whose chat named this record. Stamped by the item index from the chat
   *  it was read from; absent on a transcript read that has not been placed under an owner yet. */
  connectionId?: string
  sessionTitle: string
  timestamp: number
  /** Absent on records written before origins were indexed: those were all agent output. */
  origin?: ArtifactOrigin
  /** Report metadata the producing tool declared for this file (`report: {series, supersedes, status}`). */
  report?: ArtifactReportMeta
}

/** One edition of a briefing series, as its producer declared it. Never inferred from names or times. */
export interface ArtifactReportMeta {
  series: string
  /** The edition this one replaces, by path: the explicit successor link. */
  supersedes?: string
  /** A run that says it failed never becomes the current edition. */
  failed?: boolean
  /** When the producer made this declaration (ms, the unit of `ArtifactRecord.timestamp`). A record's
   *  timestamp moves to its newest mention; this stays at the declaration, so a later plain mention
   *  of the file never makes an older declaration look newer than a later one. */
  declaredAt?: number
}

/** Whether declaration `next` replaces `held` as a file's producer's last word: the later
 *  declaration wins; at the same moment a failure wins over success. */
export function reportSupersedes(next: ArtifactReportMeta, held: ArtifactReportMeta | undefined): boolean {
  if (!held) {
    return true
  }

  const nextAt = next.declaredAt ?? 0
  const heldAt = held.declaredAt ?? 0

  return nextAt > heldAt || (nextAt === heldAt && (Boolean(next.failed) || !held.failed))
}

export interface ArtifactLoadFailure {
  error: unknown
  session: SessionInfo
}

export interface ArtifactLoadResult {
  artifacts: ArtifactRecord[]
  failures: ArtifactLoadFailure[]
}

const ARTIFACT_MESSAGE_PAGE_SIZE = 100
const MAX_ARTIFACT_MESSAGE_PAGE_JSON_CHARS = 32_000_000

const MARKDOWN_IMAGE_RE = /!\[([^\]]*)\]\(([^)\s]+)\)/g
const MARKDOWN_LINK_RE = /\[([^\]]+)\]\(([^)\s]+)\)/g
const URL_RE = /https?:\/\/[^\s<>"')`]+/g
const PATH_RE = /(^|[\s("'`])((?:\/|~[\\/]|\.\.?[\\/]|\\\\)[^\s"'`<>]+(?:\.[a-z0-9]{1,8})?)/gi
const WINDOWS_PATH_RE = /(^|[\s("'`])([A-Za-z]:[\\/][^\s"'`<>]+(?:\.[a-z0-9]{1,8})?)/gi
const IMAGE_EXT_RE = /\.(?:png|jpe?g|gif|webp|svg|bmp)(?:\?.*)?$/i

const FILE_EXT_RE =
  /\.(?:png|jpe?g|gif|webp|svg|bmp|pdf|txt|json|md|csv|xlsx?|docx?|pptx?|html|zip|tar|gz|avi|flac|m4a|mkv|mp3|ogg|opus|wav|webm|mp4|mov)(?:\?.*)?$/i

const MAX_UNIX_SECONDS = 10_000_000_000

const ARTIFACT_PRODUCER_TOOL_RE =
  /(?:^|_)(?:creat(?:e|ion)|download|export|generat(?:e|ion)|render|save|speech|tts|write)(?:_|$)/i

const STRONG_TOOL_ARTIFACT_KEY_RE =
  /^(?:artifact_(?:file|image|path|url)|files?_(?:created|modified|written)|generated_(?:file|image|path|url)|media_tag|output_(?:file|path|url)|result_(?:file|path|url)|saved_to|screenshot_path)$/i

const PRODUCER_TOOL_ARTIFACT_KEY_RE =
  /^(?:artifact(?:s|_(?:file|image|path|url))?|attachment(?:s|_(?:file|image|path|url))?|download(?:s|_(?:file|path|url))?|(?:audio|image|video)(?:_(?:file|path|url))?|file_path|local_path|media(?:_(?:file|path|url))?|path)$/i

const SCREENSHOT_PATH_RE = /Screenshot path:\s*([^\r\n<>]+)/gi

// A bare path in prose or shell output is something the agent made only when its line says so before
// it ("Saved to /x/report.pdf", "wrote: /x/a.png"). Paths it read, listed, grepped or appended to are
// working files, not results for the user (#164214).
const CREATION_CUE_RE =
  /\b(?:creat(?:e|ed|es|ing)|wr(?:ote|itten)|sav(?:e|ed|es|ing)|generat(?:e|ed|es|ing)|export(?:ed|s|ing)?|render(?:ed|s|ing)?|produc(?:e|ed|es|ing))\b/i

// A pushValue callback plus whether the value is an explicit delivery the
// author asserted as an artifact (a raw `MEDIA:` tag), as opposed to a path
// scraped heuristically out of prose or a tool payload.
type PushValue = (value: string, explicit?: boolean) => void

// pip's own traffic, not session output (#52972): terminal output logs every
// download (`Downloading https://<index>/packages/…/pkg-1.0-py3-none-any.whl`,
// plus its `.whl.metadata`) and cached files live under pip's cache dir.
const PIP_CACHE_DIR_RE = /\/(?:\.cache\/pip|library\/caches\/pip|appdata\/local\/pip\/cache)\//
const WHEEL_RE = /\.whl(?:\.metadata)?$/
const PACKAGE_INDEX_DIST_RE = /\/packages\/.+\.(?:tar\.gz|tar\.bz2|zip|egg)(?:\.metadata)?$/

function artifactPathForFiltering(value: string): string {
  if (/^(?:https?|file):\/\//i.test(value)) {
    try {
      return decodeURIComponent(new URL(value).pathname).toLowerCase()
    } catch {
      // Malformed URL: fall through to plain string normalization.
    }
  }

  return value.replace(/\\/g, '/').toLowerCase()
}

function isPythonPackageDownload(value: string): boolean {
  const path = artifactPathForFiltering(value)

  return (
    PIP_CACHE_DIR_RE.test(path) ||
    WHEEL_RE.test(path) ||
    (/^https?:\/\//i.test(value) && PACKAGE_INDEX_DIST_RE.test(path))
  )
}

function looksLikeArtifact(value: string, explicit = false): boolean {
  if (!explicit && isPythonPackageDownload(value)) {
    return false
  }

  if (/^(?:https?:\/\/|data:image\/)/.test(value)) {
    return true
  }

  if (!looksLikePathOrUrl(value)) {
    return false
  }

  // An explicitly delivered file is an artifact by definition even when its
  // extension is unknown — it should be listed as an opaque `file` entry
  // rather than silently vanish. Extensionless bare paths scraped from prose
  // stay excluded.
  if (explicit) {
    return true
  }

  return IMAGE_EXT_RE.test(value) || FILE_EXT_RE.test(value)
}

const FORMAT_BY_EXTENSION: Record<string, ArtifactFormat> = {
  '7z': 'archive',
  bz2: 'archive',
  gz: 'archive',
  tar: 'archive',
  tgz: 'archive',
  zip: 'archive',
  flac: 'audio',
  m4a: 'audio',
  mp3: 'audio',
  ogg: 'audio',
  opus: 'audio',
  wav: 'audio',
  doc: 'document',
  docx: 'document',
  odt: 'document',
  rtf: 'document',
  bmp: 'image',
  gif: 'image',
  jpeg: 'image',
  jpg: 'image',
  png: 'image',
  svg: 'image',
  webp: 'image',
  pdf: 'pdf',
  key: 'presentation',
  odp: 'presentation',
  ppt: 'presentation',
  pptx: 'presentation',
  csv: 'spreadsheet',
  numbers: 'spreadsheet',
  ods: 'spreadsheet',
  tsv: 'spreadsheet',
  xls: 'spreadsheet',
  xlsx: 'spreadsheet',
  html: 'text',
  json: 'text',
  md: 'text',
  txt: 'text',
  xml: 'text',
  yaml: 'text',
  yml: 'text',
  avi: 'video',
  mkv: 'video',
  mov: 'video',
  mp4: 'video',
  webm: 'video'
}

const FORMAT_BY_MEDIA_TYPE: Array<[RegExp, ArtifactFormat]> = [
  [/^image\//, 'image'],
  [/^audio\//, 'audio'],
  [/^video\//, 'video'],
  [/^application\/pdf$/, 'pdf'],
  [/spreadsheet|ms-excel|^text\/csv$/, 'spreadsheet'],
  [/presentation|ms-powerpoint/, 'presentation'],
  [/wordprocessing|msword|opendocument\.text/, 'document'],
  [/zip|tar|gzip|x-7z/, 'archive'],
  [/^text\//, 'text']
]

/** A record's document format: a `data:` URL's media type when it has one, else the extension of
 *  the path it names. A web page with no file extension is `web`; anything unrecognised `other`. */
export function artifactFormat(value: string): ArtifactFormat {
  const mediaType = /^data:([^;,]+)/i.exec(value)?.[1]?.toLowerCase()

  if (mediaType) {
    return FORMAT_BY_MEDIA_TYPE.find(([re]) => re.test(mediaType))?.[1] ?? 'other'
  }

  const path = artifactPathForFiltering(value).replace(/[?#].*$/, '')
  const name = path.split('/').pop() ?? ''
  const ext = name.includes('.') ? name.split('.').pop() : undefined
  const known = ext ? FORMAT_BY_EXTENSION[ext] : undefined

  if (known) {
    return known
  }

  return /^https?:\/\//i.test(value) ? 'web' : 'other'
}

export const artifactOrigin = (record: Pick<ArtifactRecord, 'origin'>): ArtifactOrigin => record.origin ?? 'generated'

/** Whether a record passes the origin and format facets (each independent of the other). */
export function matchesArtifactFacets(
  record: Pick<ArtifactRecord, 'origin' | 'value'>,
  origin: ArtifactOriginFilter,
  format: ArtifactFormatFilter
): boolean {
  return (
    (origin === 'any' || artifactOrigin(record) === origin) &&
    (format === 'any' || artifactFormat(record.value) === format)
  )
}

export function artifactSessionTitle(session: SessionInfo): string {
  return session.title?.trim() || session.preview?.trim() || 'Untitled session'
}

function normalizeValue(value: string): string {
  let trimmed = value.trim()

  for (let i = 0; i < 3; i += 1) {
    const quote = trimmed[0]

    if (quote && quote === trimmed.at(-1) && ['"', "'", '`'].includes(quote)) {
      trimmed = trimmed.slice(1, -1).trim()

      continue
    }

    break
  }

  return trimmed.replace(/[`*]+$/g, '').replace(/[),.;]+$/, '')
}

// Chat renders file refs as `[label](#media:<encoded path>)`. Decode before
// classification so the Artifacts page keeps the path, not the href.
function decodeMediaHrefValue(value: string): string {
  return mediaPathFromMarkdownHref(value) ?? value
}

function unquoteMediaValue(value: string): string {
  let trimmed = value.trim()
  const quote = trimmed[0]

  if (quote && quote === trimmed.at(-1) && ['"', "'", '`'].includes(quote)) {
    return trimmed.slice(1, -1)
  }

  trimmed = trimmed.replace(/[`"'*_]{1,3}$/, '')

  return trimmed
}

function collectMediaValues(text: string, pushValue: PushValue): void {
  for (const value of mediaTagValues(text)) {
    pushValue(unquoteMediaValue(value), true)
  }
}

function parseMaybeJson(value: string): unknown {
  if (!value.trim()) {
    return null
  }

  try {
    return JSON.parse(value)
  } catch {
    return null
  }
}

function untrustedToolPayload(value: string): null | string {
  const trimmed = value.trim()
  const openTag = trimmed.match(/^<untrusted_tool_result\b[^>]*>\s*/)

  if (!openTag) {
    return null
  }

  const closeIndex = trimmed.lastIndexOf('</untrusted_tool_result>')

  if (closeIndex <= openTag[0].length) {
    return null
  }

  const wrapped = trimmed.slice(openTag[0].length, closeIndex).trim()
  const payloadStart = wrapped.indexOf('\n\n')

  return (payloadStart === -1 ? wrapped : wrapped.slice(payloadStart + 2)).trim()
}

function parseToolPayloads(text: string): unknown[] {
  const payloads: unknown[] = []

  for (const candidate of [text, untrustedToolPayload(text)]) {
    if (!candidate) {
      continue
    }

    const parsed = parseMaybeJson(candidate)

    if (parsed !== null) {
      payloads.push(parsed)
    }
  }

  return payloads
}

function isWindowsPath(value: string): boolean {
  return /^[A-Za-z]:[\\/]/.test(value) || value.startsWith('\\\\')
}

function looksLikePathOrUrl(value: string): boolean {
  return (
    value.startsWith('http://') ||
    value.startsWith('https://') ||
    value.startsWith('data:image/') ||
    isArtifactFilePath(value)
  )
}

function artifactKind(value: string): ArtifactKind {
  if (value.startsWith('data:image/') || IMAGE_EXT_RE.test(value)) {
    return 'image'
  }

  if (isArtifactFilePath(value)) {
    return 'file'
  }

  return 'link'
}

function artifactHref(value: string): string {
  if (value.startsWith('http://') || value.startsWith('https://') || value.startsWith('data:')) {
    return value
  }

  if (value.startsWith('file://') || value.startsWith('/') || isWindowsPath(value)) {
    return mediaExternalUrl(value)
  }

  return value
}

export async function artifactImageSrc(value: string): Promise<string> {
  // Delegate the whole local/remote ladder to the shared media resolver:
  // inline (http/data) stays as-is, remote gateway goes through the
  // authenticated fs bridge, local desktop through the Electron
  // readFileDataUrl, and bare non-path link values fall through untouched.
  // Reimplementing that ladder here would drift from resolveMediaDisplaySrc
  // and regress one of its legs (#83380).
  return resolveMediaDisplaySrc(value)
}

function artifactLabel(value: string): string {
  try {
    const url = new URL(value)
    const item = url.pathname.split('/').filter(Boolean).pop()

    return item || value
  } catch {
    const parts = value.split(/[\\/]/).filter(Boolean)

    return parts.pop() || value
  }
}

function normalizeArtifactTimestamp(timestamp: null | number | undefined): null | number {
  if (typeof timestamp !== 'number' || !Number.isFinite(timestamp) || timestamp <= 0) {
    return null
  }

  // Persisted session timestamps use Unix seconds. Values above the maximum
  // plausible Unix-seconds range are already milliseconds and stay unchanged.
  return timestamp < MAX_UNIX_SECONDS ? timestamp * 1000 : timestamp
}

function artifactTimestamp(message: SessionMessage, session: SessionInfo): number {
  return (
    normalizeArtifactTimestamp(message.timestamp) ??
    normalizeArtifactTimestamp(session.last_active) ??
    normalizeArtifactTimestamp(session.started_at) ??
    Date.now()
  )
}

function messageText(message: SessionMessage): string {
  if (typeof message.content === 'string' && message.content.trim()) {
    return message.content
  }

  if (typeof message.text === 'string' && message.text.trim()) {
    return message.text
  }

  if (typeof message.context === 'string' && message.context.trim()) {
    return message.context
  }

  return ''
}

function collectStringValues(
  value: unknown,
  keyPath: string,
  collector: (value: string, keyPath: string) => void
): void {
  if (typeof value === 'string') {
    collector(value, keyPath)

    return
  }

  if (Array.isArray(value)) {
    value.forEach((entry, index) => collectStringValues(entry, `${keyPath}.${index}`, collector))

    return
  }

  if (!value || typeof value !== 'object') {
    return
  }

  for (const [key, child] of Object.entries(value as Record<string, unknown>)) {
    collectStringValues(child, keyPath ? `${keyPath}.${key}` : key, collector)
  }
}

/** Whether the line holding `text[index]` announces a creation before that point. */
function createdAt(text: string, index: number): boolean {
  return CREATION_CUE_RE.test(text.slice(text.lastIndexOf('\n', index - 1) + 1, index))
}

/** Markdown links to a file or web page. A `#media:` link or a web URL is a delivery; a plain local
 *  path counts only as `collectArtifactsFromText` counts a bare one. */
function collectMarkdownLinks(text: string, pushValue: PushValue, produced: boolean): void {
  for (const match of text.matchAll(MARKDOWN_LINK_RE)) {
    const start = match.index ?? 0

    if (start > 0 && text[start - 1] === '!') {
      continue
    }

    const href = match[2] || ''
    const value = decodeMediaHrefValue(href)
    const delivered = value !== href || /^https?:\/\//i.test(value)

    if (looksLikeArtifact(value) && (delivered || produced || createdAt(text, start))) {
      pushValue(value)
    }
  }
}

/** `produced`: the text is a producer tool's own report, so every path in it is that tool's output.
 *  Elsewhere a bare local path or a markdown link to one counts only when `createdAt` says it was made;
 *  MEDIA tags, `#media:` links, embedded images and web links stay as they are. */
function collectArtifactsFromText(text: string, pushValue: PushValue, produced = false): void {
  collectMediaValues(text, pushValue)

  for (const match of text.matchAll(MARKDOWN_IMAGE_RE)) {
    pushValue(match[2] || '')
  }

  collectMarkdownLinks(text, pushValue, produced)

  for (const match of text.matchAll(URL_RE)) {
    const value = match[0] || ''

    if (looksLikeArtifact(value)) {
      pushValue(value)
    }
  }

  for (const re of [PATH_RE, WINDOWS_PATH_RE]) {
    for (const match of text.matchAll(re)) {
      // match[1] is the separator before the path (a newline at column 0); the cue check must
      // start at the path itself, or it reads the previous line.
      if (produced || createdAt(text, (match.index ?? 0) + (match[1]?.length ?? 0))) {
        pushValue(match[2] || '')
      }
    }
  }
}

function toolName(message: SessionMessage): string {
  return (message.tool_name || message.name || '').trim().toLowerCase()
}

function isArtifactProducerTool(name: string): boolean {
  // `bfl_flux3_*` tools were removed from the core toolset, but sessions
  // recorded while they existed still carry their tool messages — keep
  // matching so those artifacts stay visible in history.
  return ARTIFACT_PRODUCER_TOOL_RE.test(name) || name.startsWith('bfl_flux3_')
}

function isTerminalTool(name: string): boolean {
  return name === 'terminal'
}

// Shell-style tools report produced files as free text under generic keys
// (`output` / `stdout` / `path`). Their values are scanned as prose (MEDIA
// tags, markdown links, URLs, absolute paths) instead of being treated as a
// single path value.
const SHELL_OUTPUT_KEY_RE = /^(?:output|stdout|path)$/i

function explicitToolArtifactKey(keyPath: string, producerTool: boolean): boolean {
  return keyPath
    .split('.')
    .filter(segment => segment && !/^\d+$/.test(segment))
    .some(
      segment =>
        STRONG_TOOL_ARTIFACT_KEY_RE.test(segment) || (producerTool && PRODUCER_TOOL_ARTIFACT_KEY_RE.test(segment))
    )
}

function structuredToolPayload(message: SessionMessage): null | unknown {
  const content = message.content

  if (!content || typeof content !== 'object') {
    return null
  }

  if (!Array.isArray(content) && (content as Record<string, unknown>)._multimodal === true) {
    return (content as Record<string, unknown>).meta || null
  }

  return content
}

// A turn's uploads are exactly the refs its bubble shows in the attachment row (`userTurnAttachmentRefs`):
// the composer's leading `@file:` block, `@image:` lines, audio/video clip hints and `MEDIA:` files. A ref
// typed further down in prose, a path mentioned in passing, or one a tool read is not an upload.
const ATTACHMENT_REF_RE = /^@(?:file|image):(\S.*)$/
const ABSOLUTE_WORKSPACE_RE = /^(?:\/|[a-z]:[\\/])/i

/** `file.attach` refs a staged file by its workspace-relative path (`_attachment_ref_path`). It names a
 *  file only inside the session's own workspace: never resolved without one, never out of it. */
function workspaceAttachmentPath(value: string, workspace: null | string | undefined): null | string {
  const segments = value.split(/[\\/]/)

  // No home-relative refs (whose home?) and no `..` hop out of the folder a ref names.
  if (!value || value.startsWith('~') || segments.includes('..')) {
    return null
  }

  if (isFileMediaPath(value)) {
    return value
  }

  if (/^[a-z][a-z0-9+.-]*:/i.test(value)) {
    return null
  }

  const relative = segments.filter(segment => segment && segment !== '.')

  return workspace && ABSOLUTE_WORKSPACE_RE.test(workspace) && relative.length
    ? `${workspace.replace(/[\\/]+$/, '')}/${relative.join('/')}`
    : null
}

function collectUserAttachments(message: SessionMessage, pushValue: PushValue, workspace?: null | string): void {
  // Keep a non-directive line in place of examples so a later file block cannot become the header.
  const text = splitFencedCode(messageText(message))
    .map(segment => (segment.code ? '\n…\n' : segment.text))
    .join('')

  for (const ref of userTurnAttachmentRefs(text).refs ?? []) {
    const path = workspaceAttachmentPath(unquoteMediaValue(ATTACHMENT_REF_RE.exec(ref)?.[1] || ''), workspace)

    if (path) {
      pushValue(path, true)
    }
  }
}

const REPORT_PATH_KEYS = ['path', 'file_path', 'output_path', 'output_file', 'artifact_path'] as const
const MAX_REPORT_FIELD_CHARS = 512

function reportString(value: unknown): string {
  return typeof value === 'string' ? value.trim().slice(0, MAX_REPORT_FIELD_CHARS) : ''
}

/** Objects in a tool result that declare `report: { series, supersedes?, status? }` beside the path
 *  they wrote. Only this explicit shape makes a file an edition of a series. */
function collectReportDeclarations(
  value: unknown,
  onReport: (path: string, meta: ArtifactReportMeta) => void,
  depth = 0,
  runFailed = false
): void {
  if (depth > 6 || !value || typeof value !== 'object') {
    return
  }

  if (Array.isArray(value)) {
    value.forEach(entry => collectReportDeclarations(entry, onReport, depth + 1, runFailed))

    return
  }

  const record = value as Record<string, unknown>
  const report = record.report

  if (report && typeof report === 'object' && !Array.isArray(report)) {
    const meta = report as Record<string, unknown>
    const series = reportString(meta.series)
    const path = REPORT_PATH_KEYS.map(key => reportString(record[key])).find(Boolean)

    if (series && path) {
      const supersedes = reportString(meta.supersedes)
      const status = reportString(meta.status).toLowerCase()
      const failed =
        runFailed || status === 'failed' || status === 'error' || record.success === false || Boolean(record.error)

      onReport(normalizeValue(path), { series, ...(supersedes ? { supersedes } : {}), ...(failed ? { failed } : {}) })
    }
  }

  for (const child of Object.values(record)) {
    collectReportDeclarations(child, onReport, depth + 1, runFailed)
  }
}

/** What `execute_code` appends after the script's stdout in `output`: its stderr / traceback
 *  (`tools/code_kernel.py`, `_finish_remote_kernel_result`) and its timeout notice. */
const CODE_RUN_STDOUT_END = ['\n--- stderr ---\n', '\n\n⏰ '] as const

/** `execute_code` returns `{status, output, ...}`, its script's stdout in `output`. That stdout
 *  declares a report only when the whole of it is one JSON value (`print(json.dumps({path, report}))`);
 *  JSON inside other output never does. A run whose status is not `success` (error, timeout,
 *  interrupted) fails every edition its stdout declares, whatever the declaration says. */
function collectCodeRunDeclarations(
  payload: unknown,
  onReport: (path: string, meta: ArtifactReportMeta) => void
): void {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    return
  }

  const { output, status } = payload as Record<string, unknown>

  if (typeof output !== 'string' || typeof status !== 'string') {
    return
  }

  const stdoutEnd = Math.min(
    ...CODE_RUN_STDOUT_END.map(marker => output.indexOf(marker)).filter(index => index !== -1),
    output.length
  )

  const stdout = parseMaybeJson(output.slice(0, stdoutEnd))

  if (stdout && typeof stdout === 'object') {
    collectReportDeclarations(stdout, onReport, 0, status.trim().toLowerCase() !== 'success')
  }
}

function collectArtifactsFromMessage(
  message: SessionMessage,
  workspace: null | string | undefined,
  pushValue: PushValue,
  onReport?: (path: string, meta: ArtifactReportMeta) => void
): void {
  const text = messageText(message)

  if (message.role === 'user') {
    collectUserAttachments(message, pushValue, workspace)

    return
  }

  if (message.role === 'assistant' && text) {
    collectArtifactsFromText(text, pushValue)

    return
  }

  if (message.role !== 'tool') {
    return
  }

  const name = toolName(message)
  const producerTool = isArtifactProducerTool(name)
  const terminalTool = isTerminalTool(name)
  const payloads = parseToolPayloads(text)

  // A terminal result that parses is read field by field below: its raw JSON would put key names
  // (`"output": "/x/notes.md"`) in front of every path as if they were prose.
  if (text && (producerTool || (terminalTool && payloads.length === 0))) {
    collectArtifactsFromText(text, pushValue, producerTool)
  }

  if (name === 'browser_vision' && text) {
    for (const match of text.matchAll(SCREENSHOT_PATH_RE)) {
      pushValue(match[1] || '')
    }
  }

  const structured = structuredToolPayload(message)

  if (structured) {
    payloads.push(structured)
  }

  const declare = (path: string, meta: ArtifactReportMeta) => {
    pushValue(path, true)
    onReport?.(path, meta)
  }

  for (const parsed of payloads) {
    // `execute_code` declares only through its script's whole stdout; its envelope is not the script's.
    if (onReport && name === 'execute_code') {
      collectCodeRunDeclarations(parsed, declare)
    } else if (onReport) {
      collectReportDeclarations(parsed, declare)
    }

    collectStringValues(parsed, 'tool_result', (value, keyPath) => {
      // Drop bare numeric array indices from the key path *intentionally*:
      // array-of-results payloads (e.g. `outputs.0.output`) must match via
      // their non-index segments, and with no index the shell-output/explicit
      // key tests match the last real segment. Do NOT switch this to
      // exact-key matching — it would silently stop indexing those shapes.
      const segments = keyPath.split('.').filter(segment => segment && !/^\d+$/.test(segment))

      const shellOutput = terminalTool && segments.some(segment => SHELL_OUTPUT_KEY_RE.test(segment))

      if (!shellOutput && !explicitToolArtifactKey(keyPath, producerTool)) {
        return
      }

      if (shellOutput) {
        // A shell result is free text: scan it for MEDIA tags, markdown
        // references, URLs and absolute paths rather than treating the
        // whole value as one path.
        //
        // False-positive budget: noisy stdout (`curl -v`, build logs) is
        // kept from flooding the panel because every candidate is filtered
        // through `looksLikeArtifact`, which requires a file/image extension
        // (IMAGE_EXT_RE / FILE_EXT_RE) or an explicit http(s)/data: scheme —
        // a bare error URL or un-extensioned path fails. Local file display
        // then resolves existence through the media ladder
        // (`artifactImageSrc` → `resolveMediaDisplaySrc`), so a candidate
        // whose file no longer exists is resolved to its fallback rather
        // than surfaced as a broken artifact. A bare path in it counts only
        // where its line says it was made (`createdAt`); a result field that
        // is one path (`path`) is the command's own report of its output.
        const single = normalizeValue(value)

        if (segments.at(-1)?.toLowerCase() === 'path' && isArtifactFilePath(single)) {
          pushValue(single)
        } else if (value) {
          collectArtifactsFromText(value, pushValue)
        }

        return
      }

      collectMediaValues(value, pushValue)

      const normalized = normalizeValue(decodeMediaHrefValue(value))

      if (normalized && looksLikeArtifact(normalized)) {
        pushValue(normalized)
      }
    })
  }
}

/** The file a record names, whatever its spelling: `file://` URLs, doubled slashes and `.`/`..`
 *  segments resolve, and Windows paths compare without case or slash direction. Web links and
 *  unresolvable (`~`, relative) paths stay as written. The Library lists one row per identity. */
export function artifactIdentity(value: string): string {
  // `file://host/share/x` keeps its server: it is the UNC path `\\host\share\x`.
  const path = /^file:\/\//i.test(value) ? fileUrlToNativePath(value) : value

  if (path === null) {
    return value
  }

  const windows = isWindowsPath(path)

  if (!windows && !path.startsWith('/')) {
    return path
  }

  const [root = '', ...rest] = (windows ? path.replace(/\\/g, '/') : path).split('/')
  const parts: string[] = []

  for (const part of rest) {
    if (part === '..') {
      parts.pop()
    } else if (part && part !== '.') {
      parts.push(part)
    }
  }

  // A UNC share (`\\host\share`) keeps its leading double slash.
  const resolved = `${path.startsWith('\\\\') ? '/' : ''}${root}/${parts.join('/')}`

  return windows ? resolved.toLowerCase() : resolved
}

/** A record's id: one per chat, file and origin, so a file the user uploaded and the agent then
 *  wrote at the same path keeps both rows. Agent output keeps the id it had before origins. */
export function artifactRecordId(sessionId: string, value: string, origin: ArtifactOrigin): string {
  const id = `${sessionId}:${artifactIdentity(value)}`

  return origin === 'generated' ? id : `${id}\n${origin}`
}

export function collectArtifactsForSession(
  session: SessionInfo,
  messages: SessionMessage[],
  occurrence: 'first' | 'latest' = 'first'
): ArtifactRecord[] {
  const found = new Map<string, ArtifactRecord>()
  const reports = new Map<string, ArtifactReportMeta>()
  const title = artifactSessionTitle(session)

  for (const message of messages) {
    if (message.role !== 'assistant' && message.role !== 'tool' && message.role !== 'user') {
      continue
    }

    const origin: ArtifactOrigin = message.role === 'user' ? 'uploaded' : 'generated'
    const declaredAt = artifactTimestamp(message, session)

    // Messages run oldest first, so a later declaration of a file (a failed rewrite) replaces it.
    const onReport = (path: string, meta: ArtifactReportMeta) => {
      const identity = artifactIdentity(path)
      const report = { ...meta, declaredAt }

      if (reportSupersedes(report, reports.get(identity))) {
        reports.set(identity, report)
      }
    }

    collectArtifactsFromMessage(
      message,
      session.cwd,
      (candidate, explicit = false) => {
        const value = normalizeValue(decodeMediaHrefValue(candidate))

        if (!value || !looksLikeArtifact(value, explicit)) {
          return
        }

        const key = artifactRecordId(session.id, value, origin)

        const timestamp = artifactTimestamp(message, session)
        const previous = found.get(key)

        if (previous) {
          if (occurrence === 'latest' && timestamp > previous.timestamp) {
            previous.timestamp = timestamp
          }
          return
        }

        found.set(key, {
          id: key,
          kind: artifactKind(value),
          value,
          href: artifactHref(value),
          label: artifactLabel(value),
          sessionId: session.id,
          profile: session.profile,
          sessionTitle: title,
          timestamp,
          origin
        })
      },
      origin === 'generated' ? onReport : undefined
    )
  }

  // A report is agent output: the declaration names the generated row at that path, never an upload.
  for (const record of found.values()) {
    const report = record.origin === 'generated' ? reports.get(artifactIdentity(record.value)) : undefined

    if (report) {
      record.report = report
    }
  }

  return Array.from(found.values())
}

export async function loadArtifactsForSessions(
  sessions: SessionInfo[],
  loadPage: (
    session: SessionInfo,
    page: { limit: number; offset: number }
  ) => Promise<Pick<SessionMessagesResponse, 'messages' | 'pagination'>>,
  options: {
    occurrence?: 'first' | 'latest'
    maxPageJsonChars?: number
    onProgress?: (artifacts: ArtifactRecord[]) => void
  } = {}
): Promise<ArtifactLoadResult> {
  const artifacts: ArtifactRecord[] = []
  const failures: ArtifactLoadFailure[] = []
  const maxPageJsonChars = options.maxPageJsonChars ?? MAX_ARTIFACT_MESSAGE_PAGE_JSON_CHARS
  let published = 0

  // Keep only one transcript page resident at a time. Recent sessions can each
  // be tens of megabytes, so retaining complete transcripts exhausts the
  // Desktop renderer even when transport requests are paginated.
  for (const [index, session] of sessions.entries()) {
    try {
      const sessionArtifacts = new Map<string, ArtifactRecord>()
      let offset = 0

      while (true) {
        const page = await loadPage(session, { limit: ARTIFACT_MESSAGE_PAGE_SIZE, offset })
        const pageJsonChars = (JSON.stringify(page.messages) ?? '').length

        if (pageJsonChars > maxPageJsonChars) {
          throw new Error(
            'Session transcript page exceeds the Desktop safe-load limit; use the Web Dashboard export for this session.'
          )
        }

        for (const artifact of collectArtifactsForSession(session, page.messages, options.occurrence)) {
          const previous = sessionArtifacts.get(artifact.id)
          if (!previous) {
            sessionArtifacts.set(artifact.id, artifact)
            continue
          }

          if (options.occurrence === 'latest') {
            previous.timestamp = Math.max(previous.timestamp, artifact.timestamp)
          }

          // A declaration on a later page (a rewrite, a failure) is the producer's last word on it.
          if (artifact.report && reportSupersedes(artifact.report, previous.report)) {
            previous.report = artifact.report
          }
        }

        // Legacy backends ignore pagination and return the full transcript.
        if (!page.pagination || page.messages.length === 0 || page.messages.length < page.pagination.limit) {
          break
        }

        offset += page.messages.length
      }

      artifacts.push(...sessionArtifacts.values())
    } catch (error) {
      failures.push({ error, session })
    }

    // Only publish complete sessions that added rows. A later page can still fail the safe-load check.
    if (index + 1 < sessions.length && artifacts.length > published) {
      published = artifacts.length
      options.onProgress?.(artifacts.slice())
    }
  }

  return { artifacts, failures }
}

/** Page numbers to show for `page` of `pageCount`: all of them up to seven, else the first, the
 *  last and the current one's neighbours, with gaps between. */
export function paginationItems(page: number, pageCount: number): Array<number | 'ellipsis'> {
  if (pageCount <= 7) {
    return Array.from({ length: pageCount }, (_, index) => index + 1)
  }

  const pages: Array<number | 'ellipsis'> = [1]
  const start = Math.max(2, page - 1)
  const end = Math.min(pageCount - 1, page + 1)

  if (start > 2) {
    pages.push('ellipsis')
  }

  for (let nextPage = start; nextPage <= end; nextPage += 1) {
    pages.push(nextPage)
  }

  if (end < pageCount - 1) {
    pages.push('ellipsis')
  }

  pages.push(pageCount)

  return pages
}

/** Open a file or link record (classic's Artifacts page and the redesign's Library). */
export async function openArtifactRecord(
  artifact: ArtifactRecord,
  origin: GatewayFileOrigin,
  failedLabel: string
): Promise<void> {
  try {
    // A gateway-local file resolves to file:// in remote mode (the file
    // lives on the gateway, not this disk). Opening that locally fails —
    // and an OAuth remote connection has no query token to build a download
    // URL. Fetch the bytes over the authenticated fs bridge instead.
    // Tilde/relative hrefs have no file URL form. Keep them gateway-owned:
    // expanding them on the client would target the wrong home or cwd.
    const connectionId = origin.owner?.connectionId ?? artifact.connectionId
    const remote = connectionId
      ? connectionId !== LOCAL_CONNECTION_ID || !hostHas('nativeHostFiles')
      : isRemoteGateway()
    if (remote && isArtifactFilePath(artifact.value)) {
      await downloadGatewayMediaFile(
        artifact.value,
        connectionId
          ? { ...origin, owner: { ...origin.owner, connectionId, profile: origin.owner?.profile ?? origin.profile } }
          : origin
      )

      return
    }

    if (window.hermesDesktop?.openExternal) {
      await window.hermesDesktop.openExternal(artifact.href)
    } else {
      window.open(artifact.href, '_blank', 'noopener,noreferrer')
    }
  } catch (err) {
    notifyError(err, failedLabel)
  }
}
