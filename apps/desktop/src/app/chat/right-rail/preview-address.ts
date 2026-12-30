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

function ipv4(host: string): null | number[] {
  const parts = /^\d{1,3}(?:\.\d{1,3}){3}$/.test(host) ? host.split('.').map(Number) : []

  return parts.length && parts.every(part => part < 256) ? parts : null
}

/** A host only a private network can answer: nothing public issues it a
 *  certificate, so without a typed scheme it opens as plain `http`. */
function isPrivateHost(host: string): boolean {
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
function looksLikeAddress(text: string, parts: HostParts): boolean {
  const { host, port, rest } = parts

  if (/\s|\?$/.test(text) || !isPlausibleHost(host)) {
    return false
  }

  // `me@example.com` is a mail address. `name:password@host` is a sign-in and
  // must reach its host, never a search site.
  if (/^[^/?#]*@/.test(text)) {
    return /^(?!mailto:)[^/?#@]+:[^/?#]*@/i.test(text)
  }

  // `tcp/ip` is words; `router/` and `example.com/a` are places.
  if (port || rest === '/' || (rest.startsWith('/') && host.includes('.')) || host.startsWith('[') || ipv4(host) || /^(?:.+\.)?localhost$/.test(host)) {
    return true
  }

  return host.includes('.') && !FILE_NAME.test(host)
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

  const parts = hostParts(text)

  if (!parts) {
    return null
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

  // A half-typed `http://` is neither an address nor words.
  if (!text || refused(text) || (KNOWN_SCHEME.test(text) && !/\s/.test(text))) {
    return null
  }

  return { search: true, url: SEARCH_URL + encodeURIComponent(text) }
}
