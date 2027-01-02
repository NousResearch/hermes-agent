/**
 * What the text in the address field means: an address to open, words to search
 * for, or neither. Only what is plainly words is ever sent to the search site;
 * the rest opens or is refused. Decided from the text alone, plus the hosts this
 * person has already opened (`openedOrigin`).
 */

/** The one search site. It cannot be shown in a frame, so the Webapp opens it in a tab. */
const SEARCH_URL = 'https://duckduckgo.com/?q='
const MAX_SEARCH = 512

/** Searches for `text` whatever it looks like: the user picked it on a page. */
export const searchAddress = (text: string): string =>
  SEARCH_URL + encodeURIComponent([...text.trim().replace(/\s+/g, ' ')].slice(0, MAX_SEARCH).join(''))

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

/** One word or name: `weather`, `c++`, `3.14`, `rock'n'roll`. */
const WORD = /^[\p{L}\p{M}\p{N}.'’&+-]*[\p{L}\p{N}][\p{L}\p{M}\p{N}.'’&+-]*$/u
/** Longer than any word: a key or a token. Scripts written without spaces are not. */
const TOO_LONG = /[!-~]{46}/
const MAX_SLASHED = 8

/** Text with a space is a search, unless it holds an address or starts as a path. */
const NOT_A_SEARCH = /:\/\/|\S@\S|^(?:~|[a-z]:)?[\\/]/i

/**
 * Without a space, the only text that may reach the search site: a word, or two
 * or three short ones joined by a slash (`tcp/ip`, `MM/DD/YYYY`).
 */
function isWords(text: string): boolean {
  const pieces = text.replace(/(?:[?!？！؟]+|#)$/, '').split('/')

  return (
    pieces.every(piece => WORD.test(piece)) &&
    (pieces.length === 1
      ? !TOO_LONG.test(text)
      : pieces.length < 4 && pieces.every(piece => piece.length <= MAX_SLASHED))
  )
}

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
  const [, host = '', port = ''] =
    /^(\[[\da-f:.]+\]|[^:[\]]+)(?::(\d{1,5}))?$/i.exec(authority.replace(/^.*@/, '')) ?? []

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

/** No scheme was typed. Can the text be opened as a place? */
function looksLikeAddress(text: string, { host, port, rest }: HostParts): boolean {
  const authority = text.slice(0, text.length - rest.length)
  // `?name=value` is never words.
  const located = Boolean(port) || /\?[^\s=]+=/.test(rest)
  const maybeWords = /\s/.test(text) || isWords(text)

  // `@name` and `mailto:` lead to a person. `127.1/x` is a host, `3.14` a number.
  if (/\s|^(?:@|mailto:)/i.test(authority) || !isPlausibleHost(located || !maybeWords ? fullHost(host) : host)) {
    return false
  }

  if (located || rest === '/' || host.startsWith('[') || ipv4(host) || /^(?:.+\.)?(?:localhost|local)\.?$/.test(host)) {
    return true
  }

  if (!maybeWords) {
    return host.includes('.') || rest !== '' || authority.includes('@')
  }

  // `node.js`, `example.com?` and `example.com/a or b` are words; `example.com/a` is a place.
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

  if (refused(text) || KNOWN_SCHEME.test(text)) {
    return null
  }

  const search = /\s/.test(text) ? !NOT_A_SEARCH.test(text) : isWords(text)

  return search ? { search, url: SEARCH_URL + encodeURIComponent(text) } : null
}
