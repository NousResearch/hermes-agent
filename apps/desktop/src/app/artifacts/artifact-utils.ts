import { fileUrlToNativePath } from '@hermes/shared'

import { mediaTagValues } from '@/lib/chat-messages/parts'
import { calledOnUserDevice } from '@/lib/local-file'
import {
  downloadGatewayMediaFile,
  type GatewayFileOrigin,
  isArtifactFilePath,
  isRemoteGateway,
  mediaExternalUrl,
  mediaPathFromMarkdownHref,
  resolveMediaDisplaySrc
} from '@/lib/media'
import type { ToolCallLike } from '@/lib/tool-media-renderers'
import { untrustedToolPayload } from '@/lib/untrusted-tool-result'
import { notifyError } from '@/store/notifications'
import type { SessionInfo, SessionMessage, SessionMessagesResponse } from '@/types/hermes'

export type ArtifactKind = 'image' | 'file' | 'link'
export type ArtifactFilter = 'all' | ArtifactKind
export const ARTIFACT_FILTERS: readonly ArtifactFilter[] = ['all', 'image', 'file', 'link']

export interface ArtifactRecord {
  id: string
  kind: ArtifactKind
  value: string
  href: string
  label: string
  sessionId: string
  profile?: string
  sessionTitle: string
  timestamp: number
  /** An agent on another machine put this file on the user's computer (`lib/local-file.ts`). */
  onUserDevice?: boolean
  /** A deliberate delivery (MEDIA tag or a structured tool key such as output_file / saved_to); exempt from ignore rules. */
  explicit?: boolean
}

export interface ArtifactLoadFailure {
  error: unknown
  session: SessionInfo
}

export interface ArtifactLoadResult {
  artifacts: ArtifactRecord[]
  failures: ArtifactLoadFailure[]
}

export interface ArtifactCollectionOptions {
  ignore?: readonly RegExp[]
}

// Match the backend's 500-message page cap (hermes_cli/web_routers/sessions.py,
// already requested by getAllSessionMessages) so long transcripts take 5x fewer
// serial round trips. Servers clamping lower report their limit in pagination.
export const ARTIFACT_MESSAGE_PAGE_SIZE = 500
const FALLBACK_ARTIFACT_MESSAGE_PAGE_SIZE = 100
const MAX_ARTIFACT_MESSAGE_PAGE_JSON_CHARS = 32_000_000

// CommonMark link destination: `<…>` (may contain spaces — how a path like
// `~/My Pictures/x.png` has to be written) or a bare run with one level of
// balanced parens, then an optional title. Group 2 = bracketed, 3 = bare.
const MARKDOWN_DESTINATION = String.raw`\(\s*(?:<([^<>\n]+)>|((?:[^\s()]|\([^\s()]*\))+))(?:\s+(?:"[^"\n]*"|'[^'\n]*'))?\s*\)`
const MARKDOWN_IMAGE_RE = new RegExp(String.raw`!\[([^\]]*)\]` + MARKDOWN_DESTINATION, 'g')
const MARKDOWN_LINK_RE = new RegExp(String.raw`\[([^\]]+)\]` + MARKDOWN_DESTINATION, 'g')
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

export function artifactSessionTitle(session: SessionInfo): string {
  return session.title?.trim() || session.preview?.trim() || 'Untitled session'
}

/** The shared no-rules value: an equal identity lets nanostores skip re-publishing "no rules" on
 *  every ArtifactsView mount, which would otherwise replay the classic scan for nothing. */
const EMPTY_IGNORE_RULES: readonly RegExp[] = Object.freeze([])

/** Compile the configured `desktop.artifacts.ignore` patterns: entries that are not non-empty
 *  strings and patterns that do not compile are skipped, never fatal. */
export function compileArtifactIgnoreRules(patterns: unknown): readonly RegExp[] {
  if (!Array.isArray(patterns)) {
    return EMPTY_IGNORE_RULES
  }

  const rules: RegExp[] = []

  for (const pattern of patterns) {
    if (typeof pattern !== 'string' || !pattern) {
      continue
    }

    try {
      rules.push(new RegExp(pattern, 'i'))
    } catch {
      // A malformed regular expression is dropped, not an error.
    }
  }

  return rules
}

/** Whether a record is hidden by the ignore rules: a deliberate delivery never is. */
export function isArtifactIgnored(
  record: Pick<ArtifactRecord, 'value' | 'explicit'>,
  ignore: readonly RegExp[]
): boolean {
  return !record.explicit && ignore.some(rule => rule.test(record.value))
}

export function filterIgnoredArtifacts(
  records: readonly ArtifactRecord[],
  ignore: readonly RegExp[]
): ArtifactRecord[] {
  return records.filter(record => !isArtifactIgnored(record, ignore))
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

export function artifactHref(value: string, profile?: string, sessionId?: string): string {
  if (value.startsWith('http://') || value.startsWith('https://') || value.startsWith('data:')) {
    return value
  }

  if (value.startsWith('file://') || value.startsWith('/') || isWindowsPath(value)) {
    return mediaExternalUrl(value, profile ? { profile } : undefined, sessionId)
  }

  return value
}

export async function artifactImageSrc(value: string, profile?: string, sessionId?: string): Promise<string> {
  // Delegate the whole local/remote ladder to the shared media resolver:
  // inline (http/data) stays as-is, remote gateway goes through the
  // authenticated fs bridge, local desktop through the Electron
  // readFileDataUrl, and bare non-path link values fall through untouched.
  // Reimplementing that ladder here would drift from resolveMediaDisplaySrc
  // and regress one of its legs (#83380).
  return resolveMediaDisplaySrc(value, profile ? { profile } : undefined, sessionId, 'automatic', true)
}

function artifactLabel(value: string): string {
  // `new URL('C:\\x\\y.png')` parses `c:` as a scheme and keeps the
  // backslashes in pathname, so a Windows path would label as `\x\y.png`.
  if (isWindowsPath(value)) {
    return value.split(/[\\/]/).filter(Boolean).pop() || value
  }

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

/** The string values of parsed tool payloads, one per line: their text without JSON's escapes. */
function decodedPayloadText(payloads: unknown[]): string {
  const values: string[] = []

  for (const payload of payloads) {
    collectStringValues(payload, '', value => values.push(value))
  }

  return values.join('\n')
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

    const href = match[2] || match[3] || ''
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
    pushValue(match[2] || match[3] || '')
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

/** What the turn itself wrote. A compaction summary quotes files of earlier turns, which were indexed
 *  from those turns. The stored row says it is one (`_compressed_summary`), so text that merely quotes
 *  a summary keeps its files; a reply the summary was merged into is read from `display_content`. */
function ownMessage(message: SessionMessage): null | SessionMessage {
  if (!message._compressed_summary) {
    return message
  }

  return message.display_content === undefined ? null : { ...message, content: message.display_content }
}

function collectArtifactsFromMessage(stored: SessionMessage, pushValue: PushValue): void {
  const message = ownMessage(stored)

  if (!message) {
    return
  }

  const text = messageText(message)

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
  // (`"output": "/x/notes.md"`) in front of every path as if they were prose. A producer's report
  // that parses is scanned as its decoded strings: raw JSON doubles every backslash, and that
  // spelling of a Windows path would be the one the row keeps and copies (#175973).
  if (text && (producerTool || (terminalTool && payloads.length === 0))) {
    collectArtifactsFromText(payloads.length ? decodedPayloadText(payloads) : text, pushValue, producerTool)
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

  for (const parsed of payloads) {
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
        // A structured tool key (output_file, saved_to, …) is the tool's own report of what it
        // delivered, so it is exempt from ignore rules like MEDIA tags are.
        pushValue(normalized, true)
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

/** The tool calls in these rows, oldest first, with the arguments each result row answers. */
function storedToolCalls(messages: SessionMessage[]): ToolCallLike[] {
  const args = new Map<string, unknown>()
  const calls: ToolCallLike[] = []

  for (const message of messages) {
    for (const call of Array.isArray(message.tool_calls) ? message.tool_calls : []) {
      const { function: fn, id } = (call ?? {}) as { function?: { arguments?: unknown }; id?: string }

      if (id) {
        args.set(id, typeof fn?.arguments === 'string' ? parseMaybeJson(fn.arguments) : fn?.arguments)
      }
    }

    if (message.role === 'tool') {
      calls.push({
        args: message.args ?? args.get(message.tool_call_id ?? ''),
        result: message.content ?? message.text,
        toolName: message.tool_name || message.name
      })
    }
  }

  return calls
}

export function collectArtifactsForSession(
  session: SessionInfo,
  messages: SessionMessage[],
  options: ArtifactCollectionOptions = {}
): ArtifactRecord[] {
  const found = new Map<string, ArtifactRecord>()
  const title = artifactSessionTitle(session)
  const calls = storedToolCalls(messages)

  for (const message of messages) {
    if (message.role !== 'assistant' && message.role !== 'tool') {
      continue
    }

    collectArtifactsFromMessage(message, (candidate, explicit = false) => {
      const value = normalizeValue(decodeMediaHrefValue(candidate))

      if (!value || !looksLikeArtifact(value, explicit)) {
        return
      }

      // Ignore rules affect heuristic discoveries only. Explicit deliveries
      // must remain visible even when a broad rule matches them.
      if (!explicit && options.ignore?.some(rule => rule.test(value))) {
        return
      }

      const key = `${session.id}:${artifactIdentity(value)}`

      const existing = found.get(key)

      if (existing) {
        // The same value met first as a heuristic find and later delivered on purpose: upgrade it.
        if (explicit && !existing.explicit) {
          found.set(key, { ...existing, explicit: true })
        }

        return
      }

      found.set(key, {
        id: key,
        kind: artifactKind(value),
        value,
        href: artifactHref(value, session.profile, session.id),
        label: artifactLabel(value),
        sessionId: session.id,
        profile: session.profile,
        sessionTitle: title,
        timestamp: artifactTimestamp(message, session),
        ...(isArtifactFilePath(value) && calledOnUserDevice(calls, value) ? { onUserDevice: true } : {}),
        ...(explicit ? { explicit: true } : {})
      })
    })
  }

  return Array.from(found.values())
}

type SessionMessagePageLoader = (
  session: SessionInfo,
  page: { limit: number; offset: number }
) => Promise<Pick<SessionMessagesResponse, 'messages' | 'pagination'>>

export async function loadArtifactsForSessions(
  sessions: SessionInfo[],
  loadPage: SessionMessagePageLoader,
  options: {
    maxPageJsonChars?: number
    onProgress?: (artifacts: ArtifactRecord[]) => void
    ignore?: readonly RegExp[]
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
    const read = await readSessionArtifacts(session, loadPage, { ignore: options.ignore, maxPageJsonChars })

    if (read.failures.length) {
      failures.push(...read.failures)
    } else {
      artifacts.push(...read.artifacts)
    }

    // Only publish complete sessions that added rows. A later page can still fail the safe-load check.
    if (index + 1 < sessions.length && artifacts.length > published) {
      published = artifacts.length
      options.onProgress?.(artifacts.slice())
    }
  }

  return { artifacts, failures }
}

export interface SessionArtifactReadResult {
  artifacts: ArtifactRecord[]
  failures: ArtifactLoadFailure[]
  /** The rows were read from the cursor's overlap anchor, not from offset 0. */
  incremental: boolean
  /** Rows consumed when the backend paginated, for the next tail read's cursor. */
  indexedCount?: number
  lastRowId?: number
}

interface SessionPageScan {
  artifacts: ArtifactRecord[]
  indexedCount?: number
  lastRowId?: number
}

function numericRowId(message: SessionMessage | undefined): number | undefined {
  return typeof message?.id === 'number' && Number.isFinite(message.id) ? message.id : undefined
}

const UNSAFE_ARTIFACT_PAGE_MESSAGE =
  'Session transcript page exceeds the Desktop safe-load limit; use the Web Dashboard export for this session.'

/** Walk one session's oldest-first pages from `anchor - 1` (or offset 0 without an anchor),
 *  collecting each page's unique items and the cursor a tail read resumes from. Returns null when
 *  an anchored scan cannot prove append-only continuity; throws on an unsafe page. */
function resolveOversizedArtifactPage(hasAnchor: boolean, hasPagination: boolean, pageSize: number, messageCount: number): null | number {
  if (hasAnchor) {return null}
  if (hasPagination && pageSize > FALLBACK_ARTIFACT_MESSAGE_PAGE_SIZE && messageCount > FALLBACK_ARTIFACT_MESSAGE_PAGE_SIZE) {
    return FALLBACK_ARTIFACT_MESSAGE_PAGE_SIZE
  }
  throw new Error(UNSAFE_ARTIFACT_PAGE_MESSAGE)
}

function isRetryableLargePageError(error: unknown): boolean {
  const message = String(error)

  return (
    message.includes('Timed out connecting to Hermes backend after') ||
    message.includes('Response body exceeded maximum JSON size')
  )
}

export async function loadArtifactPageWithFallback(
  session: SessionInfo,
  loadPage: SessionMessagePageLoader,
  offset: number,
  pageSize: number
): Promise<{ page: Awaited<ReturnType<SessionMessagePageLoader>>; pageSize: number }> {
  try {
    return { page: await loadPage(session, { limit: pageSize, offset }), pageSize }
  } catch (error) {
    if (pageSize <= FALLBACK_ARTIFACT_MESSAGE_PAGE_SIZE || !isRetryableLargePageError(error)) {
      throw error
    }

    return {
      page: await loadPage(session, { limit: FALLBACK_ARTIFACT_MESSAGE_PAGE_SIZE, offset }),
      pageSize: FALLBACK_ARTIFACT_MESSAGE_PAGE_SIZE
    }
  }
}

async function scanSessionPages(
  session: SessionInfo,
  loadPage: SessionMessagePageLoader,
  options: { anchor?: { indexedCount: number; lastRowId: number }; ignore?: readonly RegExp[]; maxPageJsonChars: number }
): Promise<null | SessionPageScan> {
  const { anchor, maxPageJsonChars } = options
  const found = new Map<string, ArtifactRecord>()
  let pageSize = ARTIFACT_MESSAGE_PAGE_SIZE
  let offset = anchor ? anchor.indexedCount - 1 : 0
  let firstPage = true
  let lastRowId = anchor?.lastRowId
  let sawPagination = false

  while (true) {
    const loaded = await loadArtifactPageWithFallback(session, loadPage, offset, pageSize)
    const { page } = loaded
    pageSize = loaded.pageSize

    const pageJsonChars = (JSON.stringify(page.messages) ?? '').length

    if (pageJsonChars > maxPageJsonChars) {
      const next = resolveOversizedArtifactPage(Boolean(anchor), Boolean(page.pagination), pageSize, page.messages.length)
      if (next === null) {return null}
      pageSize = next
      continue
    }

    if (anchor && firstPage) {
      // Continuity proof requires pagination metadata + an exact anchor row id match at offset - 1.
      // The overlap row stays in the scan so an updated tail row (e.g. recovered blank assistant
      // reply) is re-indexed; duplicate records are dropped on insert.
      if (!page.pagination || page.messages.length === 0 || numericRowId(page.messages[0]) !== anchor.lastRowId) {
        return null
      }
    }

    firstPage = false

    for (const artifact of collectArtifactsForSession(session, page.messages, { ignore: options.ignore })) {
      if (!found.has(artifact.id)) {
        found.set(artifact.id, artifact)
      }
    }

    if (page.messages.length > 0) {
      lastRowId = numericRowId(page.messages[page.messages.length - 1])
    }
    if (page.pagination) {
      sawPagination = true
    }

    offset += page.messages.length

    // Legacy backends ignore pagination and return the whole transcript.
    if (!page.pagination || page.messages.length === 0 || page.messages.length < page.pagination.limit) {
      break
    }
  }

  return {
    artifacts: Array.from(found.values()),
    ...(sawPagination && lastRowId !== undefined ? { indexedCount: offset, lastRowId } : {})
  }
}

/** Read one session's artifacts from oldest-first pages: the one reader behind the Library's paged
 *  load and the item index's tail read. Without a `cursor` it scans from offset 0. With one, it
 *  starts 1 row before the old tail to verify append-only continuity
 *  (`page.messages[0].id === cursor.lastRowId`) and fetches only new rows; broken continuity
 *  (compaction rewrite, rewind, delete) falls back to a full scan from offset 0. */
export async function readSessionArtifacts(
  session: SessionInfo,
  loadPage: SessionMessagePageLoader,
  options: { cursor?: { indexedCount?: number; lastRowId?: number }; ignore?: readonly RegExp[]; maxPageJsonChars?: number } = {}
): Promise<SessionArtifactReadResult> {
  const maxPageJsonChars = options.maxPageJsonChars ?? MAX_ARTIFACT_MESSAGE_PAGE_JSON_CHARS
  const cursor = options.cursor

  // A tail read only pays off past one full page: a shorter chat re-reads from 0 in that same
  // single request while also catching any earlier-row edit, so it never uses the cursor.
  const anchor =
    cursor?.indexedCount !== undefined &&
    cursor.indexedCount >= ARTIFACT_MESSAGE_PAGE_SIZE &&
    cursor.lastRowId !== undefined
      ? { indexedCount: cursor.indexedCount, lastRowId: cursor.lastRowId }
      : undefined

  try {
    if (anchor) {
      const tail = await scanSessionPages(session, loadPage, { anchor, ignore: options.ignore, maxPageJsonChars })

      if (tail) {
        return { ...tail, failures: [], incremental: true }
      }
    }

    const full = await scanSessionPages(session, loadPage, { ignore: options.ignore, maxPageJsonChars })

    return full ? { ...full, failures: [], incremental: false } : { artifacts: [], failures: [], incremental: false }
  } catch (error) {
    return { artifacts: [], failures: [{ error, session }], incremental: false }
  }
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
    if (isRemoteGateway() && isArtifactFilePath(artifact.value)) {
      await downloadGatewayMediaFile(artifact.value, origin)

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
