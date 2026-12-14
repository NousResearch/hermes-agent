// Inline citation markers (`claim.[2]`) resolved against the response's own
// `Sources` section, the shape the bundled grounded-citations skill renders:
//
//   ## Sources
//
//   [1] https://example.com/a — Title A
//   [2] https://example.com/b — Title B
//       > "a verbatim quote the skill checked against the fetched page"
//
// Everything a citation shows comes from that block, so hovering or focusing
// a marker never asks the network for a title or an icon.

/** One `Sources` entry a marker can point at. */
export interface CitationSource {
  /** First quote listed under the entry (`render --style evidence`), if any. */
  excerpt?: string
  host: string
  id: string
  title?: string
  url: string
}

// `## Sources` (ATX, 1-6 hashes) or plain `Sources:`, case-insensitive,
// optionally bolded, colon optional. Mirrors `_SOURCES_HEADER_RE` in the
// skill's scripts/sources.py.
const SOURCES_HEADER_RE = /^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*)?sources:?(?:\*\*)?[ \t]*\r?$/i
// `[3] https://…` (optionally behind a list marker or a `-`/`–`/`:` separator).
const SOURCE_LIST_ENTRY_RE =
  /^[ \t]*(?:[-*+][ \t]+)?\[(\d+(?:\s*,\s*\d+)*)\][ \t]*(?:[-–:][ \t]*)?<?(https?:\/\/[^\s>]+)>?(.*)$/
// A quote line under an entry: `    > "text"` (quotes optional).
const SOURCE_QUOTE_RE = /^[ \t]*>[ \t]*["“]?(.*?)["”]?[ \t]*$/
const FENCE_TOGGLE_RE = /^[ \t]*(?:```|~~~)/
const TITLE_SEPARATOR_RE = /^[ \t]*(?:—|–|-{1,2}|:)[ \t]*/

const MAX_TITLE_CHARS = 160
const MAX_EXCERPT_CHARS = 320

export const CITATION_HREF_PREFIX = '#cite/'

function clip(value: string, max: number): string {
  const trimmed = value.replace(/\s+/g, ' ').trim()

  return trimmed.length > max ? `${trimmed.slice(0, max - 1).trimEnd()}…` : trimmed
}

/** The address a citation may open: http(s) only, never credential-bearing.
 *  `null` keeps the marker as plain text. */
export function safeCitationUrl(raw: string): null | URL {
  try {
    const url = new URL(raw)

    if ((url.protocol !== 'http:' && url.protocol !== 'https:') || url.username || url.password || !url.hostname) {
      return null
    }

    return url
  } catch {
    return null
  }
}

function lastSourcesHeader(lines: string[]): number {
  let inFence = false
  let headerIndex = -1

  for (let index = 0; index < lines.length; index += 1) {
    if (FENCE_TOGGLE_RE.test(lines[index])) {
      inFence = !inFence
    } else if (!inFence && SOURCES_HEADER_RE.test(lines[index])) {
      headerIndex = index
    }
  }

  return headerIndex
}

function sourceFromEntry(id: string, rawUrl: string, rest: string): CitationSource | null {
  const url = safeCitationUrl(rawUrl.replace(/[.,;]+$/, ''))

  if (!url) {
    return null
  }

  const title = clip(rest.replace(TITLE_SEPARATOR_RE, ''), MAX_TITLE_CHARS)

  return { host: url.hostname.replace(/^www\./, ''), id, title: title || undefined, url: url.href }
}

/**
 * Every id the LAST `Sources` section lists (fenced code excluded), mapped to
 * the source it may link to. An id whose entry carries an unsafe address is
 * still listed (its marker stays visible) but maps to `null`, so it never
 * becomes a link.
 */
export function collectCitationSources(text: string): Map<string, CitationSource | null> {
  const sources = new Map<string, CitationSource | null>()
  const lines = text.split('\n')
  const headerIndex = lastSourcesHeader(lines)

  if (headerIndex === -1) {
    return sources
  }

  let inFence = false
  let current: CitationSource[] = []

  for (let index = headerIndex + 1; index < lines.length; index += 1) {
    const line = lines[index]

    if (FENCE_TOGGLE_RE.test(line)) {
      inFence = !inFence
      current = []

      continue
    }

    if (inFence) {
      continue
    }

    const entry = line.match(SOURCE_LIST_ENTRY_RE)

    if (entry) {
      current = []

      for (const rawId of entry[1].split(',')) {
        const id = rawId.trim()
        const source = sourceFromEntry(id, entry[2], entry[3])

        sources.set(id, source)

        if (source) {
          current.push(source)
        }
      }

      continue
    }

    const quote = line.match(SOURCE_QUOTE_RE)

    if (quote && current.length > 0) {
      const excerpt = clip(quote[1], MAX_EXCERPT_CHARS)

      for (const source of current) {
        source.excerpt ??= excerpt || undefined
      }

      continue
    }

    if (line.trim()) {
      current = []
    }
  }

  return sources
}

// encodeURIComponent leaves `!'()*~` alone; `)` would end the Markdown link
// and `~` would be escaped by the lone-tilde pass, so encode them too.
function encodeHrefPart(value: string): string {
  return encodeURIComponent(value).replace(/[!'()*~]/g, ch => `%${ch.charCodeAt(0).toString(16).toUpperCase()}`)
}

/** A hash href carrying the whole source, so the renderer needs no lookup. */
export function citationMarkdownHref(source: CitationSource): string {
  const payload = JSON.stringify({ e: source.excerpt, t: source.title, u: source.url })

  return `${CITATION_HREF_PREFIX}${encodeHrefPart(source.id)}/${encodeHrefPart(payload)}`
}

/** Inverse of `citationMarkdownHref`; re-validates the address. */
export function citationFromMarkdownHref(href?: string): CitationSource | null {
  if (!href?.startsWith(CITATION_HREF_PREFIX)) {
    return null
  }

  const rest = href.slice(CITATION_HREF_PREFIX.length)
  const slash = rest.indexOf('/')

  if (slash <= 0) {
    return null
  }

  try {
    const id = decodeURIComponent(rest.slice(0, slash))
    const payload = JSON.parse(decodeURIComponent(rest.slice(slash + 1))) as { e?: unknown; t?: unknown; u?: unknown }
    const url = typeof payload.u === 'string' ? safeCitationUrl(payload.u) : null

    if (!/^\d+$/.test(id) || !url) {
      return null
    }

    return {
      excerpt: typeof payload.e === 'string' && payload.e ? clip(payload.e, MAX_EXCERPT_CHARS) : undefined,
      host: url.hostname.replace(/^www\./, ''),
      id,
      title: typeof payload.t === 'string' && payload.t ? clip(payload.t, MAX_TITLE_CHARS) : undefined,
      url: url.href
    }
  } catch {
    return null
  }
}

/** Markdown for one validated marker: each listed id with a safe address
 *  becomes its own link, the rest stay as plain `[n]` text. */
export function citationMarkerMarkdown(ids: string[], sources: Map<string, CitationSource | null>): string {
  return ids
    .map(id => {
      const source = sources.get(id)

      return source ? `[\\[${id}\\]](${citationMarkdownHref(source)})` : `[${id}]`
    })
    .join('')
}
