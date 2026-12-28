/**
 * Force-redaction rules for browser Webapp client logs.
 *
 * Runs before any captured line enters the tab-local ring buffer. All patterns
 * are anchored or disjoint so hostile/oversized inputs redact in linear time.
 */

export const BROWSER_LOG_REDACTED = '[REDACTED]'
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
  /(?<![A-Za-z0-9_])(?:sk-[A-Za-z0-9_-](?:\.?[A-Za-z0-9_-]){9,}|ctx7sk-[A-Za-z0-9_-]{10,}|sk_(?:live|test)_[A-Za-z0-9]{10,}|sk_[A-Za-z0-9_]{10,}|rk_live_[A-Za-z0-9]{10,}|gh[pousr]_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{10,}|xoxd-[A-Za-z0-9%+/=-]{8,}|xox[a-eprs]-[A-Za-z0-9-]{8,}|xapp-\d+-[A-Za-z0-9-]{10,}|AIza[A-Za-z0-9_-]{30,}|GOCSPX-[A-Za-z0-9_-]{8,}|ya29\.(?:[a-z]\.)?[A-Za-z0-9_-]{20,}|AQ\.[A-Za-z0-9_-]{40,}|1\/\/0[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16}|hf_[A-Za-z0-9]{10,}|npm_[A-Za-z0-9]{10,}|pypi-[A-Za-z0-9_-]{10,}|pplx-[A-Za-z0-9]{10,}|xai-[A-Za-z0-9]{30,}|gsk_[A-Za-z0-9]{10,}|ntn_[A-Za-z0-9]{10,}|fw[-_][A-Za-z0-9]{30,}|r8_[A-Za-z0-9]{10,}|eyJ[A-Za-z0-9_-]{10,}(?:\.[A-Za-z0-9_=-]{4,}){1,2})/g
const EMAIL_ADDRESS_RE =
  /(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?![A-Za-z0-9.-]+\.(?:service|slice|scope|socket|mount|timer)(?!\.?[A-Za-z0-9_%+-]))[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?!\.?[A-Za-z0-9_%+-])/g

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

    if (!API_PATH_SEGMENT_RE.test(pathPart) || queryPart === BROWSER_LOG_REDACTED) {
      return token
    }

    return `${pathPart}?${BROWSER_LOG_REDACTED}`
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

      return value === BROWSER_LOG_REDACTED ? match : `${sep}${key}=${BROWSER_LOG_REDACTED}`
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

  return `${prefix}${quote}${BROWSER_LOG_REDACTED}${quote}`
}

export function isSensitiveObjectKey(key: string): boolean {
  return SENSITIVE_OBJECT_KEY_NAMES.has(key.toLowerCase().replace(/[^a-z0-9]/g, ''))
}

/** Force-redact credentials, session tokens, `/api/` queries, vendor keys, and emails. */
export function redactBrowserLogText(input: string): string {
  return input ? redactShapes(input, true) : ''
}

/** Whether `text` holds a credential shape (a vendor key, a bearer token, `password=…`, URL
 *  userinfo…). Emails and `/api/` query strings alone are not credentials. Fails closed. */
export function hasCredentialShape(text: string): boolean {
  return Boolean(text) && redactShapes(text, false) !== text
}

function redactShapes(input: string, logOnly: boolean): string {
  try {
    let text = input

    if (text.includes('://')) {
      text = text.replace(URL_USERINFO_RE, `$1${BROWSER_LOG_REDACTED}$3`)
    }

    if (text.includes('@')) {
      text = text.replace(SSH_PASSWORD_TARGET_RE, `$1:${BROWSER_LOG_REDACTED}`)
    }

    if (logOnly) {
      text = redactApiQueryStrings(text)
    }

    text = redactUrlParams(text)
    text = text.replace(QUOTED_HEADER_RE, replaceQuotedSecret)
    text = text.replace(COOKIE_HEADER_PAIRS_RE, `$1${BROWSER_LOG_REDACTED}`)
    text = text.replace(BARE_HEADER_RE, `$1${BROWSER_LOG_REDACTED}`)
    text = text.replace(BEARER_BASIC_RE, `$1${BROWSER_LOG_REDACTED}`)
    text = text.replace(QUOTED_ASSIGNMENT_RE, replaceQuotedSecret)
    text = text.replace(BARE_ASSIGNMENT_RE, `$1${BROWSER_LOG_REDACTED}`)
    text = text.replace(VENDOR_TOKEN_RE, BROWSER_LOG_REDACTED)

    if (logOnly && text.includes('@')) {
      text = text.replace(EMAIL_ADDRESS_RE, REDACTED_EMAIL)
    }

    return text
  } catch {
    return REDACTION_UNAVAILABLE
  }
}

const PEM_KEY_RE = /-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)/g
// Tighter than BARE_ASSIGNMENT_RE: this one paints over live UI text, so the value needs a digit
// ("API key: configured" is a status, not a key).
const VISIBLE_ASSIGNMENT_RE =
  /((?:api[_-]?key|token|secret|passw(?:or)?d|passphrase)["']?\s*[:=]\s*["']?)(?=[^\s"',;]*\d)[^\s"',;]{8,}/gi

/** `text` with every private span replaced, for places a highlight cannot reach (the tab title). */
export function maskPrivateText(text: string): string {
  return privateTextSpans(text).reduce(
    (masked, [start, end]) => masked.slice(0, start) + '•'.repeat(end - start) + masked.slice(end),
    text
  )
}

/** Where `text` shows an email address or a credential, as [start, end) offsets (streamer mode). */
export function privateTextSpans(text: string): (readonly [number, number])[] {
  // `git@github.com:…` is a remote every checkout shows, not somebody's address.
  return [EMAIL_ADDRESS_RE, VENDOR_TOKEN_RE, PEM_KEY_RE, VISIBLE_ASSIGNMENT_RE].flatMap(pattern =>
    [...text.matchAll(pattern)]
      .filter(match => !match[0].startsWith('git@'))
      .map(match => [match.index + (match[1]?.length ?? 0), match.index + match[0].length] as const)
  )
}
