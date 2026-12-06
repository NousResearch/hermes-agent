/**
 * Bounded, force-redacted in-memory client log capture for the browser Webapp.
 *
 * Native Electron captures renderer errors, `[boot]` timings, `notifyError`
 * details, and identity traces into `HERMES_HOME/logs/desktop.log`. A browser
 * tab has no main process or local log file, so `getRecentLogs()` previously
 * returned `[]` and omitted browser-side diagnostics from both Send Diagnostics
 * and the boot-failure recovery log view.
 *
 * This module keeps an in-memory ring buffer scoped to the current tab — zero
 * disk, localStorage, or background network persistence — and force-redacts
 * credentials before any line enters the buffer.
 */
import { formatLogStamp } from '../../electron/desktop-log-line'
import { formatRendererBoundaryReport } from '../../electron/renderer-log'

export const BROWSER_CLIENT_LOG_MAX_LINES = 500
export const BROWSER_CLIENT_LOG_MAX_LINE_CHARS = 2_000
export const BROWSER_CLIENT_LOG_MAX_TOTAL_CHARS = 128_000
const MAX_LINES_PER_EVENT = 20
const MAX_ARG_CHARS = 1_000
const MAX_FORMAT_DEPTH = 3
const MAX_OBJECT_KEYS = 20
const REDACTED = '[REDACTED]'
const REDACTED_EMAIL = '[REDACTED_EMAIL]'
const REDACTION_UNAVAILABLE = '[redaction unavailable]'

const SENSITIVE_URL_PARAM_NAMES = new Set([
  'accesstoken',
  'apikey',
  'auth',
  'authtoken',
  'clientsecret',
  'code',
  'hermessession',
  'idtoken',
  'jwt',
  'key',
  'passwd',
  'password',
  'privatekey',
  'refreshtoken',
  'secret',
  'secretkey',
  'securitytoken',
  'session',
  'sessiontoken',
  'sig',
  'signature',
  'ticket',
  'token',
  'usertoken',
  'wsticket',
  'xamzsecuritytoken',
  'xamzsignature',
  'xgoogsignature'
])

const SENSITIVE_HEADER_PATTERN = [
  'authorization',
  'proxy-authorization',
  'set-cookie',
  'cookie',
  'x-hermes-session-token',
  'x-api-key',
  'x-auth-token',
  'x-access-token',
  'x-goog-api-key',
  'api-key',
  'apikey'
].join('|')

const SENSITIVE_ASSIGNMENT_KEYS = [
  'hermes_dashboard_session_token',
  'hermes-session',
  'api_?key',
  'access_?token',
  'refresh_?token',
  'id_?token',
  'auth_?token',
  'session_?token',
  'ws_?ticket',
  'client_?secret',
  'private_?key',
  'secret_?key',
  'passphrase',
  'password',
  'passwd',
  'token',
  'ticket',
  'secret'
].join('|')

const SENSITIVE_OBJECT_KEY_NAMES = new Set([
  'accesstoken',
  'apikey',
  'authorization',
  'authtoken',
  'clientsecret',
  'cookie',
  'hermesdashboardsessiontoken',
  'hermessession',
  'idtoken',
  'passphrase',
  'passwd',
  'password',
  'privatekey',
  'proxyauthorization',
  'refreshtoken',
  'secret',
  'secretkey',
  'sessiontoken',
  'setcookie',
  'ticket',
  'token',
  'wsticket',
  'xaccesstoken',
  'xapikey',
  'xauthtoken',
  'xgoogapikey',
  'xhermessessiontoken'
])

const URL_USERINFO_RE = /((?:https?|wss?|ftp):\/\/[^/\s:@"'<>]+:)([^/\s@"'<>]+)(@)/gi
// Anchored to token start so long non-matching tokens scan once instead of quadratically.
const SSH_PASSWORD_TARGET_RE = /(?<!\S)([^\s@]+@[^\s:@]+):(?!\d+\b|\[REDACTED\])[^\s:]+/g
// Single-pass token-anchored scan for `?` tokens; callback checks `/api` path segment in O(1) without backtracking.
const API_QUERY_TOKEN_RE = /(?<=^|[\s"'<>(=[])[^\s?#"'<>]+\?[^\s#"'<>]*/g
const API_PATH_SEGMENT_RE = /(?:^|\/)api(?:\/|$)/i
const RAW_URL_PARAM_RE = /([?#&;])([A-Za-z0-9_.~+%-]+)=([^?#&;\s"'<>]*)/g
const ENCODED_URL_PARAM_RE =
  /(%(?:25)?(?:3f|23|26|3b))((?:(?!%(?:25)?3d|%(?:25)?(?:3f|23|26|3b))[^\s"'<>]){1,160}?)(%(?:25)?3d|=)(.*?)(?=%(?:25)?(?:3f|23|26|3b)|[\s"'<>]|$)/gi
// Match double- and single-quoted secrets independently (allowing the opposite quote inside),
// and fail closed when a closing quote was stripped by an upstream length cap or line break.
const QUOTED_SECRET_VALUE = `(?:(")(?!\\[REDACTED\\]")(?:\\\\[^\\r\\n]|[^"\\\\\\r\\n])*\\\\?"?|(')(?!\\[REDACTED\\]')(?:\\\\[^\\r\\n]|[^'\\\\\\r\\n])*\\\\?'?)`
const NEXT_KV_LOOKAHEAD = '[A-Za-z_][A-Za-z0-9_.-]*(?:[ \\t]*=|:[ \\t])'
// Disjoint non-whitespace + horizontal-space runs: linear-time capture of multi-word bare values.
// Reject opening quotes (handled by QUOTED_*_RE) while allowing quotes/apostrophes inside bare values,
// stopping cleanly before structural delimiters, newlines, or the next `key=val` / `key: val` pair.
const BARE_VALUE_SEGMENT = `[^\\s,}\\]"';][^\\s,}\\];]*(?:[ \\t]+(?!${NEXT_KV_LOOKAHEAD})[^\\s,}\\];]+)*`
const QUOTED_HEADER_RE = new RegExp(
  `(["']?(?:${SENSITIVE_HEADER_PATTERN})["']?[ \\t]*[:=][ \\t]*)${QUOTED_SECRET_VALUE}`,
  'gi'
)
const COOKIE_HEADER_PAIRS_RE = /(\b(?:set-)?cookie\s*:\s*)(?!\[REDACTED\])([!#$%&'*+\-.^_`|~0-9A-Za-z]+=[^\r\n}"']+)/gi
const BARE_HEADER_RE = new RegExp(
  `(\\b(?:${SENSITIVE_HEADER_PATTERN})\\b[ \\t]*[:=][ \\t]*)(?:(?:bearer|basic|digest)[ \\t]+)?(?!\\[REDACTED\\](?=$|[\\s,}\\]"';]))(${BARE_VALUE_SEGMENT})`,
  'gi'
)
const BEARER_BASIC_RE =
  /(\b(?:Bearer|Basic)\s+)(?!(?:realm|scope|error|error_description|error_uri)=)(?!\[REDACTED\])([A-Za-z0-9._~+/=-]{8,}(?::[A-Za-z0-9._~+/=-]+)*)/gi
const QUOTED_ASSIGNMENT_RE = new RegExp(
  `(["']?\\b(?:${SENSITIVE_ASSIGNMENT_KEYS})\\b["']?[ \\t]*[:=][ \\t]*)${QUOTED_SECRET_VALUE}`,
  'gi'
)
const BARE_ASSIGNMENT_RE = new RegExp(
  `(\\b(?:${SENSITIVE_ASSIGNMENT_KEYS})\\b[ \\t]*[:=][ \\t]*)(?!\\[REDACTED\\](?=$|[\\s,}\\]"';])|(?:undefined|null|true|false)(?=$|[\\r\\n,}\\]"';]|[ \\t]+${NEXT_KV_LOOKAHEAD}))(${BARE_VALUE_SEGMENT})`,
  'gi'
)
const VENDOR_TOKEN_RE =
  /(?<![A-Za-z0-9_])(?:sk-[A-Za-z0-9_-](?:\.?[A-Za-z0-9_-]){9,}|ctx7sk-[A-Za-z0-9_-]{10,}|sk_(?:live|test)_[A-Za-z0-9]{10,}|sk_[A-Za-z0-9_]{10,}|rk_live_[A-Za-z0-9]{10,}|gh[pousr]_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{10,}|xox[abprs]-[A-Za-z0-9-]{8,}|xapp-\d+-[A-Za-z0-9-]{10,}|AIza[A-Za-z0-9_-]{30,}|GOCSPX-[A-Za-z0-9_-]{8,}|ya29\.(?:[a-z]\.)?[A-Za-z0-9_-]{20,}|AQ\.[A-Za-z0-9_-]{40,}|1\/\/0[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16}|hf_[A-Za-z0-9]{10,}|npm_[A-Za-z0-9]{10,}|pypi-[A-Za-z0-9_-]{10,}|pplx-[A-Za-z0-9]{10,}|xai-[A-Za-z0-9]{30,}|gsk_[A-Za-z0-9]{10,}|ntn_[A-Za-z0-9]{10,}|fw[-_][A-Za-z0-9]{30,}|r8_[A-Za-z0-9]{10,}|eyJ[A-Za-z0-9_-]{10,}(?:\.[A-Za-z0-9_=-]{4,}){1,2})/g
const EMAIL_ADDRESS_RE =
  /(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?![A-Za-z0-9.-]+\.(?:service|slice|scope|socket|mount|timer)(?![A-Za-z0-9._%+-]))[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9._%+-])/g

function canonicalParamName(rawKey: string): string {
  let decoded = rawKey

  for (let pass = 0; pass < 2; pass += 1) {
    try {
      const next = decodeURIComponent(decoded.replaceAll('+', ' '))

      if (next === decoded) {
        break
      }

      decoded = next
    } catch {
      break
    }
  }

  return decoded.toLowerCase().replace(/[^a-z0-9]/g, '')
}

function redactApiQueryStrings(input: string): string {
  if (!input.includes('?')) {
    return input
  }

  return input.replace(API_QUERY_TOKEN_RE, token => {
    const queryIdx = token.indexOf('?')
    const pathPart = token.slice(0, queryIdx)
    const queryPart = token.slice(queryIdx + 1)

    if (!API_PATH_SEGMENT_RE.test(pathPart) || queryPart === REDACTED) {
      return token
    }

    return `${pathPart}?${REDACTED}`
  })
}

function redactUrlParams(input: string): string {
  if (!input.includes('=') && !input.includes('%')) {
    return input
  }

  let text = input

  // Up to 4 passes handle nested redirect URLs without recursive parsing.
  for (let pass = 0; pass < 4; pass += 1) {
    const rawScrubbed = text.replace(RAW_URL_PARAM_RE, (match, sep: string, key: string, value: string) => {
      if (!SENSITIVE_URL_PARAM_NAMES.has(canonicalParamName(key))) {
        return match
      }

      return value === REDACTED ? match : `${sep}${key}=${REDACTED}`
    })

    const encodedScrubbed = rawScrubbed.includes('%')
      ? rawScrubbed.replace(
          ENCODED_URL_PARAM_RE,
          (match, sep: string, key: string, eq: string, value: string) => {
            if (!SENSITIVE_URL_PARAM_NAMES.has(canonicalParamName(key))) {
              return match
            }

            const mask = eq === '=' ? '***' : `${eq.slice(0, -2)}2A`.repeat(3)

            return value === mask ? match : `${sep}${key}${eq}${mask}`
          }
        )
      : rawScrubbed

    if (encodedScrubbed === text) {
      break
    }

    text = encodedScrubbed
  }

  return text
}

function replaceQuotedSecret(_match: string, prefix: string, doubleQuote?: string, singleQuote?: string): string {
  const quote = doubleQuote ?? singleQuote ?? '"'

  return `${prefix}${quote}${REDACTED}${quote}`
}

function isSensitiveObjectKey(key: string): boolean {
  return SENSITIVE_OBJECT_KEY_NAMES.has(key.toLowerCase().replace(/[^a-z0-9]/g, ''))
}

/** Force-redact credentials, session tokens, `/api/` queries, vendor keys, and emails. */
export function redactBrowserLogText(input: string): string {
  if (!input) {
    return ''
  }

  try {
    let text = input

    if (text.includes('://')) {
      text = text.replace(URL_USERINFO_RE, `$1${REDACTED}$3`)
    }

    if (text.includes('@')) {
      text = text.replace(SSH_PASSWORD_TARGET_RE, `$1:${REDACTED}`)
    }

    text = redactApiQueryStrings(text)
    text = redactUrlParams(text)
    text = text.replace(QUOTED_HEADER_RE, replaceQuotedSecret)
    text = text.replace(COOKIE_HEADER_PAIRS_RE, `$1${REDACTED}`)
    text = text.replace(BARE_HEADER_RE, `$1${REDACTED}`)
    text = text.replace(BEARER_BASIC_RE, `$1${REDACTED}`)
    text = text.replace(QUOTED_ASSIGNMENT_RE, replaceQuotedSecret)
    text = text.replace(BARE_ASSIGNMENT_RE, `$1${REDACTED}`)
    text = text.replace(VENDOR_TOKEN_RE, REDACTED)

    if (text.includes('@')) {
      text = text.replace(EMAIL_ADDRESS_RE, REDACTED_EMAIL)
    }

    return text
  } catch {
    return REDACTION_UNAVAILABLE
  }
}

function clampString(text: string, maxChars: number): string {
  if (text.length <= maxChars) {
    return text
  }

  return maxChars > 1 ? `${text.slice(0, maxChars - 1)}…` : text.slice(0, maxChars)
}

type DescriptorRead =
  | { kind: 'accessor'; enumerable: boolean }
  | { kind: 'missing' }
  | { kind: 'unreadable' }
  | { kind: 'value'; enumerable: boolean; value: unknown }

function readOwnDescriptor(target: object, key: PropertyKey): DescriptorRead {
  try {
    const desc = Object.getOwnPropertyDescriptor(target, key)

    if (!desc) {
      return { kind: 'missing' }
    }

    if (!('value' in desc)) {
      return { enumerable: Boolean(desc.enumerable), kind: 'accessor' }
    }

    return { enumerable: Boolean(desc.enumerable), kind: 'value', value: desc.value }
  } catch {
    return { kind: 'unreadable' }
  }
}

function formatObjectPropertyValue(key: string, prop: unknown, depth: number, seen: WeakSet<object>): string {
  if (isSensitiveObjectKey(key) && prop !== null && prop !== undefined && typeof prop !== 'boolean') {
    return REDACTED
  }

  return formatUnknown(prop, depth + 1, seen)
}

function formatDescriptorValue(read: DescriptorRead, key: string | null, depth: number, seen: WeakSet<object>): string {
  if (read.kind === 'unreadable') {
    return '[unreadable]'
  }

  if (read.kind === 'accessor') {
    return key && isSensitiveObjectKey(key) ? REDACTED : '[Getter]'
  }

  if (read.kind === 'missing') {
    return 'undefined'
  }

  return key ? formatObjectPropertyValue(key, read.value, depth, seen) : formatUnknown(read.value, depth + 1, seen)
}

function formatArray(value: readonly unknown[], depth: number, seen: WeakSet<object>): string {
  if (value.length === 2) {
    const first = readOwnDescriptor(value, 0)

    if (first.kind === 'value' && typeof first.value === 'string' && isSensitiveObjectKey(first.value)) {
      const second = readOwnDescriptor(value, 1)

      return `[${first.value}, ${formatDescriptorValue(second, first.value, depth, seen)}]`
    }
  }

  const limit = Math.min(value.length, MAX_OBJECT_KEYS)
  const items: string[] = []

  for (let i = 0; i < limit; i += 1) {
    items.push(formatDescriptorValue(readOwnDescriptor(value, i), null, depth, seen))
  }

  if (value.length > MAX_OBJECT_KEYS) {
    items.push(`…+${value.length - MAX_OBJECT_KEYS}`)
  }

  return `[${items.join(', ')}]`
}

function readUrlHref(value: URL): string {
  try {
    const getter = Object.getOwnPropertyDescriptor(URL.prototype, 'href')?.get

    if (getter) {
      const href = getter.call(value)

      if (typeof href === 'string') {
        return href
      }
    }
  } catch {
    // Fall through to safe placeholder if brand check fails.
  }

  return '[URL]'
}

function safeSerializeObject(value: object, depth: number, seen: WeakSet<object>): string {
  if (value instanceof URL) {
    return readUrlHref(value)
  }

  if (ArrayBuffer.isView(value)) {
    return '[ArrayBufferView]'
  }

  if (value instanceof ArrayBuffer) {
    return '[ArrayBuffer]'
  }

  if (seen.has(value)) {
    return '[Circular]'
  }

  if (depth >= MAX_FORMAT_DEPTH) {
    return Array.isArray(value) ? '[Array]' : '[Object]'
  }

  seen.add(value)

  try {
    if (Array.isArray(value)) {
      return formatArray(value, depth, seen)
    }

    const names = Object.getOwnPropertyNames(value)
    const parts: string[] = []
    let inspected = 0

    for (const key of names) {
      if (parts.length >= MAX_OBJECT_KEYS || inspected >= MAX_OBJECT_KEYS * 5) {
        parts.push('…')
        break
      }

      inspected += 1
      const read = readOwnDescriptor(value, key)

      if (read.kind === 'missing') {
        continue
      }

      if (read.kind !== 'unreadable' && !read.enumerable) {
        continue
      }

      parts.push(`${key}: ${formatDescriptorValue(read, key, depth, seen)}`)
    }

    return `{${parts.join(', ')}}`
  } catch {
    return '[unserializable]'
  } finally {
    seen.delete(value)
  }
}

let cachedNativeErrorStackGetter: (() => unknown) | null | undefined

function getNativeErrorStackGetter(): (() => unknown) | null {
  if (cachedNativeErrorStackGetter !== undefined) {
    return cachedNativeErrorStackGetter
  }

  try {
    const sample = new Error('probe')
    cachedNativeErrorStackGetter =
      Object.getOwnPropertyDescriptor(sample, 'stack')?.get ??
      Object.getOwnPropertyDescriptor(Error.prototype, 'stack')?.get ??
      null
  } catch {
    cachedNativeErrorStackGetter = null
  }

  return cachedNativeErrorStackGetter
}

function readErrorStringField(target: object, key: 'message' | 'name'): { isAccessor: boolean; value: string } {
  let current: object | null = target

  for (let hop = 0; current && hop < 8; hop += 1) {
    let desc: PropertyDescriptor | undefined

    try {
      desc = Object.getOwnPropertyDescriptor(current, key)
    } catch {
      return { isAccessor: true, value: '' }
    }

    if (desc) {
      if (!('value' in desc)) {
        return { isAccessor: true, value: '' }
      }

      return { isAccessor: false, value: typeof desc.value === 'string' ? desc.value : '' }
    }

    try {
      current = Object.getPrototypeOf(current) as object | null
    } catch {
      return { isAccessor: true, value: '' }
    }
  }

  return { isAccessor: false, value: '' }
}

function readErrorStack(error: Error, canInvokeNativeStack: boolean): string {
  let current: object | null = error

  for (let hop = 0; current && hop < 8; hop += 1) {
    let desc: PropertyDescriptor | undefined

    try {
      desc = Object.getOwnPropertyDescriptor(current, 'stack')
    } catch {
      return ''
    }

    if (desc) {
      if ('value' in desc) {
        return typeof desc.value === 'string' ? desc.value : ''
      }

      if (!canInvokeNativeStack || !desc.get) {
        return ''
      }

      const nativeGetter = getNativeErrorStackGetter()

      if (!nativeGetter || desc.get !== nativeGetter) {
        return ''
      }

      try {
        const raw = desc.get.call(error)

        return typeof raw === 'string' ? raw : ''
      } catch {
        return ''
      }
    }

    try {
      current = Object.getPrototypeOf(current) as object | null
    } catch {
      return ''
    }
  }

  return ''
}

function formatError(error: Error, depth: number, seen: WeakSet<object>): string {
  const nameRead = readErrorStringField(error, 'name')
  const messageRead = readErrorStringField(error, 'message')
  const name = nameRead.value || 'Error'
  const message = messageRead.value
  const header = message ? `${name}: ${message}` : name
  const rawStack = readErrorStack(error, !nameRead.isAccessor && !messageRead.isAccessor)
  const stack = rawStack.trim() ? rawStack.trim() : header
  const base = !message || stack.includes(message) ? stack : `${header}\n${stack}`

  if (depth < MAX_FORMAT_DEPTH) {
    const cause = readOwnDescriptor(error, 'cause')

    if (cause.kind === 'value' && cause.value !== undefined) {
      return `${base} [cause: ${formatUnknown(cause.value, depth + 1, seen)}]`
    }

    if (cause.kind === 'accessor') {
      return `${base} [cause: [Getter]]`
    }
  }

  return base
}

function readDomExceptionField(value: DOMException, key: 'message' | 'name'): string {
  try {
    const getter = Object.getOwnPropertyDescriptor(DOMException.prototype, key)?.get

    if (getter) {
      const raw = getter.call(value)

      return typeof raw === 'string' ? raw : ''
    }
  } catch {
    return ''
  }

  return ''
}

function formatDomException(value: DOMException, depth: number, seen: WeakSet<object>): string {
  const name = readDomExceptionField(value, 'name') || 'DOMException'
  const message = readDomExceptionField(value, 'message')
  const header = message ? `${name}: ${message}` : name
  const canInvokeNativeStack =
    readOwnDescriptor(value, 'name').kind !== 'accessor' && readOwnDescriptor(value, 'message').kind !== 'accessor'
  const rawStack = readErrorStack(value as unknown as Error, canInvokeNativeStack)
  const stack = rawStack.trim() ? rawStack.trim() : header
  const base = !message || stack.includes(message) ? stack : `${header}\n${stack}`

  if (depth < MAX_FORMAT_DEPTH) {
    const cause = readOwnDescriptor(value, 'cause')

    if (cause.kind === 'value' && cause.value !== undefined) {
      return `${base} [cause: ${formatUnknown(cause.value, depth + 1, seen)}]`
    }

    if (cause.kind === 'accessor') {
      return `${base} [cause: [Getter]]`
    }
  }

  return base
}

function formatUnknown(value: unknown, depth = 0, seen = new WeakSet<object>()): string {
  if (typeof value === 'string') {
    return value
  }

  if (value === null || value === undefined || typeof value === 'number' || typeof value === 'boolean') {
    return String(value)
  }

  if (typeof value === 'bigint' || typeof value === 'symbol' || typeof value === 'function') {
    return typeof value === 'function' ? `[Function ${value.name || 'anonymous'}]` : String(value)
  }

  if (typeof DOMException !== 'undefined' && value instanceof DOMException) {
    return formatDomException(value, depth, seen)
  }

  if (value instanceof Error) {
    return formatError(value, depth, seen)
  }

  if (typeof value === 'object') {
    return safeSerializeObject(value, depth, seen)
  }

  return '[unknown]'
}

const CONSOLE_FORMAT_SPEC_RE = /%([%sdifoOc])/g

function safeFormatArg(arg: unknown): string {
  let text: string

  try {
    text = formatUnknown(arg)
  } catch {
    text = '[unserializable]'
  }

  // Bound per-argument length generously so redaction still sees whole tokens before final clamping.
  return text.length > MAX_ARG_CHARS * 3 ? text.slice(0, MAX_ARG_CHARS * 3) : text
}

function formatConsoleNumber(arg: unknown, integer: boolean): string {
  if (typeof arg !== 'number' && typeof arg !== 'bigint' && typeof arg !== 'string' && typeof arg !== 'boolean') {
    return 'NaN'
  }

  const num = Number(arg)

  if (!Number.isFinite(num)) {
    return String(num)
  }

  return integer ? String(Math.trunc(num)) : String(num)
}

function applyConsoleFormatString(template: string, args: readonly unknown[]): { formatted: string; nextIndex: number } {
  let nextIndex = 1
  const formatted = template.replace(CONSOLE_FORMAT_SPEC_RE, (spec, code: string) => {
    if (code === '%') {
      return '%'
    }

    if (nextIndex >= args.length) {
      return spec
    }

    const value = args[nextIndex]
    nextIndex += 1

    if (code === 'c') {
      return ''
    }

    if (code === 'd' || code === 'i') {
      return formatConsoleNumber(value, true)
    }

    if (code === 'f') {
      return formatConsoleNumber(value, false)
    }

    return safeFormatArg(value)
  })

  return { formatted, nextIndex }
}

function formatConsoleArgs(args: readonly unknown[]): string {
  if (args.length === 0) {
    return ''
  }

  const parts: string[] = []
  let startIndex = 0

  if (args.length > 1 && typeof args[0] === 'string' && args[0].includes('%')) {
    const templateTruncated = args[0].length > MAX_ARG_CHARS * 3
    const template = templateTruncated ? args[0].slice(0, MAX_ARG_CHARS * 3) : args[0]
    const { formatted, nextIndex } = applyConsoleFormatString(template, args)

    if (formatted) {
      parts.push(formatted)
    }

    // Drop trailing arguments when the format template was truncated so credentials whose
    // label/placeholder fell beyond the cutoff cannot be appended unlabelled.
    startIndex = templateTruncated ? args.length : nextIndex
  }

  for (let i = startIndex; i < args.length; i += 1) {
    const text = safeFormatArg(args[i])

    if (text) {
      parts.push(text)
    }
  }

  return parts.join(' ').trim()
}

export interface BrowserClientLogsOptions {
  maxLineChars?: number
  maxLines?: number
  maxTotalChars?: number
  now?: () => Date
  targetConsole?: Pick<Console, 'error' | 'warn'>
  targetWindow?: Pick<Window, 'addEventListener' | 'removeEventListener'>
}

export interface BrowserClientLogsController {
  bridge: Pick<Window['hermesDesktop'], 'getRecentLogs' | 'logLine' | 'reportRendererError'>
  clear: () => void
  dispose: () => void
  getLines: () => string[]
  logLine: (line: string) => void
  reportRendererError: NonNullable<Window['hermesDesktop']['reportRendererError']>
}

let activeGlobalController: BrowserClientLogsController | null = null

/** Dispose any previously installed global browser client-log capture (for clean re-installs and tests). */
export function disposeActiveBrowserClientLogs(): void {
  activeGlobalController?.dispose()
  activeGlobalController = null
}

interface RingBuffer {
  clear: () => void
  getLines: () => string[]
  push: (tag: string, rawText: string) => void
}

function createBoundedRingBuffer(
  maxLines: number,
  maxLineChars: number,
  maxTotalChars: number,
  now: () => Date
): RingBuffer {
  const buffer: string[] = []
  let totalChars = 0

  return {
    clear: () => {
      buffer.length = 0
      totalChars = 0
    },
    getLines: () => buffer.slice(),
    push: (tag: string, rawText: string) => {
      const trimmed = rawText.trim()

      if (!trimmed) {
        return
      }

      // Bound scrub input before redaction (3x line cap per allowed line) so mega-strings stay fast
      // while tokens straddling `maxLineChars` are still fully redacted prior to truncation.
      const scrubWindow = trimmed.slice(0, maxLineChars * 3 * MAX_LINES_PER_EVENT)
      const redacted = redactBrowserLogText(scrubWindow)
      const stamp = formatLogStamp(now())
      const rawLines = redacted.split(/\r?\n/).filter(line => line.trim().length > 0)

      for (const line of rawLines.slice(0, MAX_LINES_PER_EVENT)) {
        const formatted = clampString(`${stamp} ${tag} ${line}`, maxLineChars)
        buffer.push(formatted)
        totalChars += formatted.length

        while (buffer.length > maxLines || (buffer.length > 1 && totalChars > maxTotalChars)) {
          const evicted = buffer.shift()

          if (evicted) {
            totalChars -= evicted.length
          }
        }
      }
    }
  }
}

function formatWindowErrorEvent(event: Event): string {
  const errEvent = event as ErrorEvent

  if (errEvent.error instanceof Error) {
    return formatUnknown(errEvent.error)
  }

  const loc = errEvent.filename
    ? ` (${errEvent.filename}:${String(errEvent.lineno ?? 0)}:${String(errEvent.colno ?? 0)})`
    : ''

  return `${String(errEvent.message || 'Uncaught error')}${loc}`
}

function installConsoleTap(
  targetConsole: Pick<Console, 'error' | 'warn'> | undefined,
  method: 'error' | 'warn',
  tag: string,
  onArgs: (tag: string, args: readonly unknown[]) => void,
  canRecord: () => boolean,
  setRecording: (active: boolean) => void
): () => void {
  const original = targetConsole?.[method]

  if (!targetConsole || !original) {
    return () => undefined
  }

  const wrapped: Console['warn'] = function consoleTap(this: unknown, ...args: unknown[]) {
    if (!canRecord()) {
      return Reflect.apply(original, this, args)
    }

    setRecording(true)

    try {
      onArgs(tag, args)

      return Reflect.apply(original, this, args)
    } finally {
      setRecording(false)
    }
  }

  targetConsole[method] = wrapped

  return () => {
    // Restore only if nothing else (e.g. a later test spy) has already replaced the console method.
    if (targetConsole[method] === wrapped) {
      targetConsole[method] = original
    }
  }
}

/**
 * Create and install a bounded, force-redacted browser client-log ring buffer.
 *
 * Captures `console.warn`, `console.error`, `window` `error` / `unhandledrejection`,
 * and structured Desktop `logLine` / `reportRendererError` calls.
 */
export function createBrowserClientLogs(options: BrowserClientLogsOptions = {}): BrowserClientLogsController {
  const maxLines = Math.max(1, options.maxLines ?? BROWSER_CLIENT_LOG_MAX_LINES)
  const maxLineChars = Math.max(32, options.maxLineChars ?? BROWSER_CLIENT_LOG_MAX_LINE_CHARS)
  const maxTotalChars = Math.max(maxLineChars, options.maxTotalChars ?? BROWSER_CLIENT_LOG_MAX_TOTAL_CHARS)
  const now = options.now ?? (() => new Date())
  const isGlobalDefault = !options.targetConsole && !options.targetWindow

  // Prevent stacked console wrappers / window listeners when re-installed without an intervening unload.
  if (isGlobalDefault && activeGlobalController) {
    activeGlobalController.dispose()
  }

  const targetConsole = options.targetConsole ?? (typeof console !== 'undefined' ? console : undefined)
  const targetWindow = options.targetWindow ?? (typeof window !== 'undefined' ? window : undefined)
  const ring = createBoundedRingBuffer(maxLines, maxLineChars, maxTotalChars, now)

  let recording = false
  let disposed = false

  const canRecord = () => !disposed && !recording

  const recordSafely = (tag: string, produce: () => string): void => {
    if (!canRecord()) {
      return
    }

    recording = true

    try {
      const text = produce()

      if (text) {
        ring.push(tag, text)
      }
    } catch {
      // Never break app execution or DevTools output if formatting fails.
    } finally {
      recording = false
    }
  }

  const captureConsoleArgs = (tag: string, args: readonly unknown[]): void => {
    try {
      const text = formatConsoleArgs(args)

      if (text) {
        ring.push(tag, text)
      }
    } catch {
      // Keep pass-through working even on hostile argument getters.
    }
  }

  const restoreWarn = installConsoleTap(targetConsole, 'warn', '[browser warn]', captureConsoleArgs, canRecord, v => {
    recording = v
  })

  const restoreError = installConsoleTap(
    targetConsole,
    'error',
    '[browser error]',
    captureConsoleArgs,
    canRecord,
    v => {
      recording = v
    }
  )

  const onWindowError = (event: Event): void => {
    recordSafely('[browser uncaught]', () => formatWindowErrorEvent(event))
  }

  const onUnhandledRejection = (event: Event): void => {
    const rejEvent = event as PromiseRejectionEvent

    recordSafely('[browser rejection]', () => formatUnknown(rejEvent.reason ?? 'Unhandled promise rejection'))
  }

  targetWindow?.addEventListener('error', onWindowError)
  targetWindow?.addEventListener('unhandledrejection', onUnhandledRejection)

  const logLine = (line: string): void => {
    if (typeof line !== 'string' || !line.trim()) {
      return
    }

    recordSafely('[browser]', () => line.slice(0, 6_000))
  }

  const reportRendererError: NonNullable<Window['hermesDesktop']['reportRendererError']> = report => {
    if (!report || typeof report !== 'object') {
      return
    }

    recordSafely('[browser]', () =>
      formatRendererBoundaryReport(report.label, report.boundary, report.message, report.componentStack)
    )
  }

  const dispose = (): void => {
    if (disposed) {
      return
    }

    disposed = true
    restoreWarn()
    restoreError()
    targetWindow?.removeEventListener('error', onWindowError)
    targetWindow?.removeEventListener('unhandledrejection', onUnhandledRejection)

    if (activeGlobalController === controller) {
      activeGlobalController = null
    }
  }

  const controller: BrowserClientLogsController = {
    bridge: {
      getRecentLogs: async () => ({ lines: ring.getLines(), path: '' }),
      logLine,
      reportRendererError
    },
    clear: ring.clear,
    dispose,
    getLines: ring.getLines,
    logLine,
    reportRendererError
  }

  if (isGlobalDefault) {
    activeGlobalController = controller
  }

  return controller
}
