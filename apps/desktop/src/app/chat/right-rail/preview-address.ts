/**
 * What the text in the address field means: an address to open, or words to
 * search for. The rules are a browser's, decided from the text alone plus the
 * hosts this person has already opened (`openedOrigin`).
 */

/** The one search site. It cannot be shown in a frame, so the Webapp opens it in a tab. */
const SEARCH_URL = 'https://duckduckgo.com/?q='

export interface TypedAddress {
  search: boolean
  url: string
}

/** The origin a bare host was opened with before, or null: `devbox` → `http://devbox`. */
export type OpenedOrigin = (host: string) => null | string

// `about:blank`, not `about: the film`.
const KNOWN_SCHEME = /^(?:about|blob|chrome|data|devtools|file|ftp|https?|javascript|view-source):(?=\S)/i

// Script-bearing schemes run INSIDE the page the user is looking at (or mint a
// document with an attacker-chosen body): that's injection wearing a
// navigation's clothes, and no browser's address bar honors it either.
const REFUSED = /^(?:view-source:)*(?:data|javascript):/i

// Links another app opens. With `//` any scheme is one (`postgresql://`).
const APP_SCHEME =
  /^(?:bitcoin|callto|cid|ethereum|facetime|geo|intent|jdbc|ldap|lightning|magnet|mailto|mid|otpauth|sftp|sips?|skype|sms|ssh|tel|urn|vbscript|webcal|xmpp):\S/i

/**
 * Addresses, paths and sign-ins in any state of repair. When such text cannot
 * be opened it is refused: only words may reach the search site.
 */
const NOT_WORDS = [
  /:\/\//,
  // `//host/path`, and files: `/home/me/x`, `~/x`, `\\nas\share`, `C:\x`.
  /^(?:~?\/\S|\\\\|[a-z]:[\\/])/i,
  // `name:password@host`, `name@host:port`.
  /^[^\s:/?#@]+:\S[^@]*@\S|\S:\S+@|\S@[^\s/]+:\S/,
  // `host:port/path`, but not `4:3/16:9`.
  /^[^\s/?#]*[\p{L}.\]][^\s/?#]*:\d{1,5}[/?#]/u,
  /^\S*\?[^\s=]+=/
]

// Typed names of files, not hosts. None of these is a top-level domain.
const FILE_NAME = /\.(?:css|csv|exe|gif|html?|jpe?g|jsx?|json|log|pdf|png|svg|toml|tsx?|txt|ya?ml)$/i

interface HostParts {
  host: string
  port: string
  rest: string
}

/** URL parsing ignores tabs, line breaks and leading control characters, so a refusal must too. */
// eslint-disable-next-line no-control-regex
const refused = (text: string) => REFUSED.test(text.replace(/[\u0000-\u001f\u007f]|^[\u0000-\u0020]+/g, ''))

function parsed(url: string): null | string {
  try {
    void new URL(url)

    return url
  } catch {
    return null
  }
}

function hostParts(text: string): HostParts | null {
  const [, authority = '', rest = ''] = /^([^/?#]*)(.*)$/s.exec(text) ?? []
  const [, host = '', port = ''] = /^(\[[\da-f:.]+\]|[^:[\]]+)(?::(\d{1,5}))?$/i.exec(authority.replace(/^.*@/, '')) ?? []

  return host ? { host: host.toLowerCase(), port, rest } : null
}

const IPV4 = /^\d{1,3}(?:\.\d{1,3}){3}$/

function ipv4(host: string): null | number[] {
  const parts = IPV4.test(host) ? host.split('.').map(Number) : []

  return parts.length && parts.every(part => part < 256) ? parts : null
}

/** `127.1` is `127.0.0.1`, written short. */
function fullHost(host: string): string {
  return /^\d+(?:\.\d+){1,2}$/.test(host) && parsed(`http://${host}`) ? new URL(`http://${host}`).hostname : host
}

/** A host only a private network can answer: nothing public issues it a
 *  certificate, so without a typed scheme it opens as plain `http`. */
function isPrivateHost(typed: string): boolean {
  const host = fullHost(typed)
  const ip = ipv4(host)

  if (ip) {
    const [a, b] = ip

    return (
      a === 0 ||
      a === 10 ||
      a === 127 ||
      (a === 100 && b >= 64 && b < 128) ||
      (a === 169 && b === 254) ||
      (a === 172 && b >= 16 && b < 32) ||
      (a === 192 && b === 168)
    )
  }

  if (host.startsWith('[')) {
    return /^\[(?:::1\]|f[cd][\da-f]{2}:|fe[89ab][\da-f]:)/.test(host)
  }

  return !host.includes('.') || /\.(?:local|localhost)\.?$/.test(host)
}

const isLabel = (label: string) => /^[\p{L}\p{N}_](?:[\p{L}\p{N}\p{M}_-]*[\p{L}\p{N}\p{M}_])?$/u.test(label)

function isPlausibleHost(host: string): boolean {
  if (host.startsWith('[') || ipv4(host)) {
    return true
  }

  const labels = host.replace(/\.$/, '').split('.')
  const last = labels[labels.length - 1]

  // `16:9` is a ratio and `3.14` a number; a top-level domain is letters.
  return labels.every(isLabel) && (labels.length > 1 ? /^(?:\p{L}{2,}|xn--.+)$/u : /\p{L}/u).test(last)
}

/** No scheme was typed. Does the text name a place anyway? */
function looksLikeAddress(text: string, { host, port, rest }: HostParts): boolean {
  const authority = text.slice(0, text.length - rest.length)
  // `?name=value` is never words.
  const located = Boolean(port) || /\?[^\s=]+=/.test(rest)

  // `127.1:5173` is a host, `3.14` a number.
  if (/\s/.test(authority) || !isPlausibleHost(located ? fullHost(host) : host)) {
    return false
  }

  // `me@example.com` is a mail address; with a password, port or path it is a sign-in.
  if (authority.includes('@')) {
    return located || authority.includes(':') || !/^\??$/.test(rest)
  }

  if (located || rest === '/' || host.startsWith('[') || ipv4(host) || /^(?:.+\.)?(?:localhost|local)\.?$/.test(host)) {
    return true
  }

  // `tcp/ip`, `example.com?` and `example.com/a or b` are words; `example.com/a` is a place.
  return host.includes('.') && !/\s|^\?$/.test(rest) && (rest !== '' || !FILE_NAME.test(host))
}

function withGuessedScheme(text: string, parts: HostParts, openedOrigin?: OpenedOrigin): null | string {
  const known = parts.host.includes('.') || parts.port ? null : openedOrigin?.(parts.host)
  const scheme = known ? new URL(known).protocol : isPrivateHost(parts.host) ? 'http:' : 'https:'

  return parsed(`${scheme}//${text}`)
}

/**
 * What the user typed, as something a webview can load, or `null` if it isn't
 * an address. Everything a browser normally loads, including `about:blank` and
 * `file://`, goes through, because this IS a browser and the person typing
 * already owns the machine it runs on.
 */
export function normalizePreviewAddress(value: string, openedOrigin?: OpenedOrigin): null | string {
  const text = value.trim()

  if (!text || refused(text)) {
    return null
  }

  if (KNOWN_SCHEME.test(text)) {
    return parsed(text)
  }

  if (APP_SCHEME.test(text) && !/^(?!tel:|sms:)[a-z]+:\d{1,5}(?:[/?#]|$)/i.test(text)) {
    return null
  }

  // `//host/path` leaves only the scheme open.
  const relative = text.startsWith('//')
  const place = relative ? text.slice(2) : text
  const parts = hostParts(place)

  if (!parts) {
    return null
  }

  if (relative) {
    return isPlausibleHost(fullHost(parts.host)) ? withGuessedScheme(place, parts, openedOrigin) : null
  }

  const openedBefore = !parts.port && /^(?:\/\S*)?$/.test(parts.rest) && Boolean(openedOrigin?.(parts.host))

  return openedBefore || looksLikeAddress(text, parts) ? withGuessedScheme(text, parts, openedOrigin) : null
}

/** What pressing Enter on `value` opens; null when there is nothing to open. */
export function resolveTypedAddress(value: string, openedOrigin?: OpenedOrigin): null | TypedAddress {
  const text = value.trim()
  const address = normalizePreviewAddress(text, openedOrigin)

  if (address) {
    return { search: false, url: address }
  }

  const words = !KNOWN_SCHEME.test(text) && !APP_SCHEME.test(text) && !NOT_WORDS.some(shape => shape.test(text))

  if (!text || refused(text) || !words) {
    return null
  }

  return { search: true, url: SEARCH_URL + encodeURIComponent(text) }
}
