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
// Same fence rule as markdown-preprocess splitFencedCode: a fence opens on its
// own line (after any blockquote / list prefix) and closes only on a line
// holding the same character at least as long, with nothing after it.
const FENCE_OPEN_RE = /^[ \t]*(?:>[ \t]*)*(?:(?:[-+*]|\d+[.)])[ \t]+)?[ \t]*(`{3,}|~{3,})([^\n]*)$/
const FENCE_CLOSE_RE = /^[ \t]*(?:>[ \t]*)*(`{3,}|~{3,})[ \t]*\r?$/
const TITLE_SEPARATOR_RE = /^[ \t]*(?:—|–|-{1,2}|:)[ \t]*/

const MAX_TITLE_CHARS = 160
const MAX_EXCERPT_CHARS = 320

export const CITATION_HREF_PREFIX = '#cite/'

/** An inline citation marker (`fact[2]`, `fact[1, 3]`): it follows a word,
 *  closing punctuation, a percent or an ellipsis, and is not the label of a
 *  Markdown link. Closing emphasis (`**fact**[2]`, `_fact_[2]`) counts too, so
 *  the reply's Markdown and the rendered report (where the `*`/`_` are gone)
 *  read the same markers. The one rule every reader of reply or report prose
 *  uses; inline code never reaches it. */
export const CITATION_MARKER_RE = /(?<=[\p{L}\p{N})\].,!?:;"'”’%…*_])\[(?:\d+(?:\s*,\s*\d+)*)\](?!\()/gu

/** The ids one matched marker names, in order. */
export function citationMarkerIds(marker: string): string[] {
  return marker
    .slice(1, -1)
    .split(',')
    .map(id => id.trim())
}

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

// Four columns of indent after a blank line open an indented code block.
const INDENTED_CODE_RE = /^(?: {4}|\t)/
const LIST_ITEM_RE = /^[ \t]{0,3}(?:[-+*]|\d+[.)])(?:[ \t]|$)/

/** Which lines are code: fenced blocks (fence lines included) and indented
 *  blocks, which run from an indented line after a blank one (or the start)
 *  until the first non-blank line that is not indented. */
export function markdownCodeLines(lines: string[]): boolean[] {
  let fence: null | string = null
  let inIndented = false
  let inList = false
  let previousBlank = true

  return lines.map(line => {
    if (fence) {
      const close = line.match(FENCE_CLOSE_RE)

      if (close && close[1][0] === fence[0] && close[1].length >= fence.length) {
        fence = null
        previousBlank = false
      }

      return true
    }

    const open = line.match(FENCE_OPEN_RE)

    // A backtick run with a backtick in its info string is inline code.
    if (open && !(open[1][0] === '`' && open[2].includes('`'))) {
      fence = open[1]
      inIndented = false

      return true
    }

    const blank = !line.trim()

    if (!blank) {
      const indented = INDENTED_CODE_RE.test(line)

      // Indented lines under a list item continue that item; they are not code.
      inIndented = indented && !inList && (inIndented || previousBlank)

      if (!indented) {
        inList = LIST_ITEM_RE.test(line)
      }
    }

    previousBlank = blank

    return inIndented && !blank
  })
}

function lastSourcesHeader(lines: string[], code: boolean[]): number {
  let headerIndex = -1

  lines.forEach((line, index) => {
    if (!code[index] && SOURCES_HEADER_RE.test(line)) {
      headerIndex = index
    }
  })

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

// Where the Sources prose ends: the next ATX heading (`## Appendix`).
const SECTION_END_RE = /^[ \t]{0,3}#{1,6}(?:[ \t]|$)/

/**
 * Every id the LAST `Sources` header outside code lists, mapped to
 * the source it may link to. Only entries in the Sources prose itself link:
 * an entry under a later heading or inside an indented code block still
 * counts as listed (its marker stays visible as text) but maps to `null`,
 * as does an entry whose address is unsafe.
 */
export function collectCitationSources(text: string): Map<string, CitationSource | null> {
  const sources = new Map<string, CitationSource | null>()
  const lines = text.split('\n')
  const code = markdownCodeLines(lines)
  const headerIndex = lastSourcesHeader(lines, code)

  if (headerIndex === -1) {
    return sources
  }

  let inSection = true
  let current: CitationSource[] = []

  for (let index = headerIndex + 1; index < lines.length; index += 1) {
    const line = lines[index]

    if (code[index]) {
      current = []
    }

    if (!code[index] && SECTION_END_RE.test(line)) {
      inSection = false
    }

    const entry = line.match(SOURCE_LIST_ENTRY_RE)

    if (entry) {
      current = []
      const linkable = inSection && !code[index]

      for (const rawId of entry[1].split(',')) {
        const id = rawId.trim()
        const source = linkable ? sourceFromEntry(id, entry[2], entry[3]) : null

        if (!sources.get(id)) {
          sources.set(id, source)
        }

        if (source) {
          current.push(source)
        }
      }

      continue
    }

    const quote = !code[index] && line.match(SOURCE_QUOTE_RE)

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

/** The hash href of a citation link. It names the id only: the renderer
 *  resolves it against the same reply's own Sources list, so a link the
 *  reply spells out by hand can't smuggle in another address or quote. */
export function citationMarkdownHref(id: string): string {
  return `${CITATION_HREF_PREFIX}${id}`
}

/** The id a citation href names, or `null` when `href` is not one. */
export function citationIdFromMarkdownHref(href?: string): null | string {
  return href?.match(/^#cite\/(\d+)$/)?.[1] ?? null
}

/** Markdown for one validated marker: each listed id with a safe address
 *  becomes its own link, the rest stay as plain `[n]` text. */
export function citationMarkerMarkdown(ids: string[], sources: Map<string, CitationSource | null>): string {
  return ids
    .map(id => {
      const source = sources.get(id)

      return source ? `[\\[${id}\\]](${citationMarkdownHref(id)})` : `[${id}]`
    })
    .join('')
}
