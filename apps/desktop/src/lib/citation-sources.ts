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
const SOURCES_QUICK_RE = /sources/i
// `[3] https://…` (optionally behind a list marker or a `-`/`–`/`:` separator).
const SOURCE_LIST_ENTRY_RE =
  /^[ \t]*(?:[-*+][ \t]+)?\[(\d+(?:\s*,\s*\d+)*)\][ \t]*(?:[-–:][ \t]*)?<?(https?:\/\/[^\s>]+)>?(.*)$/
// A quote line under an entry: `    > "text"` (quotes optional).
const SOURCE_QUOTE_RE = /^[ \t]*>[ \t]*["“]?(.*?)["”]?[ \t]*$/
// Same fence rule as markdown-preprocess splitFencedCode: a fence opens on its
// own line (after any mix of blockquote and list prefixes, `- > ~~~`) and
// closes only on a line holding the same character at least as long, with
// nothing after it.
const FENCE_OPEN_RE = /^[ \t]*(?:(?:>|(?:[-+*]|\d+[.)])(?=[ \t]))[ \t]*)*(`{3,}|~{3,})([^\n]*)$/
const FENCE_CLOSE_RE = /^[ \t]*(?:>[ \t]*)*(`{3,}|~{3,})[ \t]*\r?$/
const TITLE_SEPARATOR_RE = /^[ \t]*(?:—|–|-{1,2}|:)[ \t]*/

const MAX_TITLE_CHARS = 160
const MAX_EXCERPT_CHARS = 320

export const CITATION_HREF_PREFIX = '#cite/'

/** An inline citation marker in RENDERED text (`fact[2]`, `fact[1, 3]`): it
 *  follows a word, closing punctuation, a percent or an ellipsis, and is not
 *  the label of a Markdown link. Rendered emphasis has no `*`/`_` left, so a
 *  literal one (`b*[1]`, `values_[1]`) never qualifies. Markdown source goes
 *  through `replaceProseCitationMarkers`, which reads the same markers. */
export const CITATION_MARKER_RE = /(?<=[\p{L}\p{N})\].,!?:;"'”’%…])\[(?:\d+(?:\s*,\s*\d+)*)\](?!\()/gu

// The source-side twin: a `*`/`_` run may precede the marker, kept only when
// it really closes emphasis (`**fact**[2]`, `_fact_[2]`).
const MARKDOWN_CITATION_MARKER_RE = /(?<=[\p{L}\p{N})\].,!?:;"'”’%…*_])\[(?:\d+(?:\s*,\s*\d+)*)\](?!\()/gu
const WORD_CHAR_RE = /[\p{L}\p{N}]/u

/** True when the `*`/`_` run ending at `end` closes an emphasis opened
 *  earlier on the same line; any other character before a marker passes. */
function closesEmphasis(text: string, end: number): boolean {
  const char = text[end - 1]

  if (char !== '*' && char !== '_') {
    return true
  }

  let start = end - 1

  while (start > 0 && text[start - 1] === char) {
    start -= 1
  }

  const before = text[start - 1]

  // A closer hugs its content: `b *[1]` and `\*[1]` close nothing.
  if (!before || /\s/u.test(before) || before === '\\') {
    return false
  }

  const lineStart = text.lastIndexOf('\n', start - 1) + 1

  for (let index = lineStart; index < start; index += 1) {
    if (text[index] !== char || text[index - 1] === char) {
      continue
    }

    let runEnd = index

    while (runEnd < start && text[runEnd] === char) {
      runEnd += 1
    }

    const prev = text[index - 1]
    const next = text[runEnd]

    // An opener hugs what follows it; `_` never opens inside a word (`snake_case`).
    if (
      runEnd < start &&
      next &&
      !/\s/u.test(next) &&
      prev !== '\\' &&
      (char === '*' || !prev || !WORD_CHAR_RE.test(prev))
    ) {
      return true
    }

    index = runEnd - 1
  }

  return false
}

// A Markdown link label: one level of nested brackets (`[see [docs]]`).
export const LINK_LABEL_BODY = String.raw`(?:[^[\]\\\n]|\\.|\[(?:[^[\]\\\n]|\\.)*\])*`
export const LINK_LABEL = String.raw`\[${LINK_LABEL_BODY}\]`

// Spans an author already wrote as a link, whose bracketed numbers are part of
// the link and never citations: an inline link or image (label and destination,
// even while the destination still streams in), an angle-bracket autolink, a
// reference definition line, and the label of a reference link unless that
// label is itself a marker (`fact[1][2]` stays two citations). A bare http(s)
// URL is shielded too, read as markdown-preprocess RAW_URL_RE reads it: a
// bracketed number inside one is paired, so the autolink keeps it
// (`https://x.test/?q=a[1]`).
const AUTHORED_LINK_RE = new RegExp(
  [
    String.raw`!?${LINK_LABEL}\((?:[^()\n]|\([^()\n]*\))*(?:\)|$)`,
    String.raw`<https?:\/\/[^\s<>]*>`,
    String.raw`^[ \t]{0,3}${LINK_LABEL}:[ \t]*\S*`,
    String.raw`(?!\[\d+(?:\s*,\s*\d+)*\])${LINK_LABEL}(?=\[)`,
    String.raw`https?:\/\/[^\s<>"'\x60*]+`
  ].join('|'),
  'gm'
)

/** True when the character at `index` is backslash-escaped. */
function escapedAt(text: string, index: number): boolean {
  let slashes = 0

  for (let cursor = index - 1; cursor >= 0 && text[cursor] === '\\'; cursor -= 1) {
    slashes += 1
  }

  return slashes % 2 === 1
}

/** Rewrite every citation marker in Markdown prose (inline code, math and
 *  code lines already set aside), the rule the chat reply and the tool
 *  summaries share with the rendered report. Markers inside an authored
 *  link or a bare URL stay as written. A generated link right after a
 *  literal `!` would read as an image (`Wow![\[1\]](…)`), so that `!` is
 *  escaped; a marker that stays text or goes away leaves it alone. */
export function replaceProseCitationMarkers(prose: string, replace: (marker: string) => string): string {
  const shielded = Array.from(prose.matchAll(AUTHORED_LINK_RE), match => [match.index, match.index + match[0].length])
  let out = ''
  let cursor = 0

  for (const match of prose.matchAll(MARKDOWN_CITATION_MARKER_RE)) {
    const offset = match.index

    if (!closesEmphasis(prose, offset) || shielded.some(([start, end]) => offset >= start && offset < end)) {
      continue
    }

    const replacement = replace(match[0])
    const makesLink = replacement.startsWith('[') && replacement.includes('](')
    const bang = makesLink && prose[offset - 1] === '!' && !escapedAt(prose, offset - 1)

    out += bang ? `${prose.slice(cursor, offset - 1)}\\!` : prose.slice(cursor, offset)
    out += replacement
    cursor = offset + match[0].length
  }

  return cursor === 0 ? prose : out + prose.slice(cursor)
}

// Inline content (a code span) never crosses a blank line, a bare `>` line,
// a list item or an ATX heading.
const PARAGRAPH_BREAK_RE = /\n[ \t>]*(?:\n|$|(?:[-*+]|\d{1,9}[.)])[ \t]|#{1,6}(?:[ \t]|$))/

/** `text` split at its inline code spans, odd indexes being the spans: a
 *  backtick run opens one and only a run of the same length closes it
 *  (`` ``a` items[1]`` ``), on the same line or a later one of the same
 *  paragraph. A backslash-escaped backtick is literal, and an unmatched run
 *  is literal prose. */
export function splitInlineCode(text: string): string[] {
  const parts: string[] = []
  const runs = /`+/g
  let last = 0

  for (let open = runs.exec(text); open; open = runs.exec(text)) {
    if (escapedAt(text, open.index)) {
      // `\`` is a literal backtick; the rest of the run may still open a span.
      runs.lastIndex = open.index + 1
      continue
    }

    const closer = new RegExp(`(?<!\`)${open[0]}(?!\`)`, 'g')

    closer.lastIndex = runs.lastIndex
    const close = closer.exec(text)

    if (!close || PARAGRAPH_BREAK_RE.test(text.slice(runs.lastIndex, close.index))) {
      continue
    }

    parts.push(text.slice(last, open.index), text.slice(open.index, closer.lastIndex))
    last = closer.lastIndex
    runs.lastIndex = last
  }

  parts.push(text.slice(last))

  return parts
}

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

// An ATX heading (`## Appendix`), which also ends the Sources prose.
const SECTION_END_RE = /^[ \t]{0,3}#{1,6}(?:[ \t]|$)/

// A blockquote prefix (`> `, nested `> > `) and a list item's marker.
const QUOTE_PREFIX_RE = /^(?: {0,3}>[ ]?)*/
const LIST_MARKER_RE = /^([-+*]|\d{1,9}[.)])([ \t]*)/

/** Width of a line's leading whitespace, tabs to the next multiple of four. */
function indentColumns(text: string): number {
  let width = 0

  for (const char of text) {
    if (char === ' ') {
      width += 1
    } else if (char === '\t') {
      width += 4 - (width % 4)
    } else {
      break
    }
  }

  return width
}

/** The column a list item's content starts at (`- x` → 2, `1.  x` → 4). */
function listContentColumn(indent: number, marker: RegExpMatchArray, rest: string): number {
  const gap = marker[2].length

  return indent + marker[1].length + (gap === 0 || gap > 4 || !rest.trim() ? 1 : gap)
}

function closesFence(line: string, fence: string) {
  const close = line.match(FENCE_CLOSE_RE)?.[1]

  return close && close[0] === fence[0] && close.length >= fence.length
}

function quotedLine(line: string) {
  const quote = line.match(QUOTE_PREFIX_RE)?.[0] ?? ''

  return { body: line.slice(quote.length), depth: (quote.match(/>/g) ?? []).length }
}

/** Where `markdownCodeLines` is in the document: an open fence, an indented
 *  block, the blockquote depth and the content columns of the list items the
 *  current line may sit inside. */
interface CodeLineScan {
  fence: null | string
  fenceStart: number
  inIndented: boolean
  lists: number[]
  previousBlank: boolean
  quoteDepth: number
}

/** A deeper quote opens fresh blocks; a shallower line may be a lazy continuation. */
function enterQuoteDepth(scan: CodeLineScan, depth: number) {
  scan.previousBlank ||= depth > scan.quoteDepth
  scan.quoteDepth = depth
  scan.lists = []
  scan.inIndented = false
}

/** Whether a line indented `indent` columns continues or opens an indented
 *  block. After a blank line, a line short of an item's content column first
 *  leaves that item. */
function indentedCodeLine(scan: CodeLineScan, indent: number): boolean {
  const { lists } = scan

  while (scan.previousBlank && lists.length > 0 && indent < lists[lists.length - 1]) {
    lists.pop()
  }

  if (indent >= (lists.at(-1) ?? 0) + 4 && (scan.inIndented || scan.previousBlank)) {
    scan.inIndented = true
    scan.previousBlank = false

    return true
  }

  return false
}

/** Whether the line opens a fence. A backtick run with a backtick in its info
 *  string is inline code. */
function opensFence(scan: CodeLineScan, line: string, index: number): boolean {
  const open = line.match(FENCE_OPEN_RE)

  if (!open || (open[1][0] === '`' && open[2].includes('`'))) {
    return false
  }

  scan.fence = open[1]
  scan.fenceStart = index

  return true
}

/** Track a list item the line opens; true when the item opens with an
 *  indented block (five or more columns after the marker: `-     items[1]`). */
function listItemOpensCode(scan: CodeLineScan, body: string, indent: number): boolean {
  const rest = body.trimStart()
  const marker = rest.match(LIST_MARKER_RE)

  if (!marker || !(marker[2] || rest.length === marker[0].length)) {
    return false
  }

  while (scan.lists.length > 0 && indent < scan.lists[scan.lists.length - 1]) {
    scan.lists.pop()
  }

  const content = rest.slice(marker[0].length)

  scan.lists.push(listContentColumn(indent, marker, content))

  if (indentColumns(marker[2]) > 4 && content.trim()) {
    scan.inIndented = true

    return true
  }

  return false
}

/** Whether one line is code, advancing the scan past it. */
function scanCodeLine(scan: CodeLineScan, line: string, index: number): boolean {
  if (scan.fence) {
    if (closesFence(line, scan.fence)) {
      scan.fence = null
      scan.previousBlank = false
    }

    return true
  }

  const { body, depth } = quotedLine(line)

  if (depth !== scan.quoteDepth) {
    enterQuoteDepth(scan, depth)
  }

  if (!body.trim()) {
    scan.previousBlank = true

    return false
  }

  const indent = indentColumns(body)

  if (indentedCodeLine(scan, indent)) {
    return true
  }

  scan.inIndented = false
  scan.previousBlank = false

  if (opensFence(scan, line, index)) {
    return true
  }

  // An indented block may follow a heading directly, with no blank line.
  if (SECTION_END_RE.test(body)) {
    scan.previousBlank = true

    return false
  }

  return listItemOpensCode(scan, body, indent)
}

/** Which lines are code: fenced blocks (fence lines included) and indented
 *  blocks. An indented block runs from a line four columns past its container
 *  (the document, a blockquote, or a list item's content) after a blank line,
 *  so `- Example:` + blank + six spaces is code inside the item while four
 *  spaces under it only continue the item. */
export function markdownCodeLines(lines: string[], { openFenceIsCode = true } = {}): boolean[] {
  const scan: CodeLineScan = {
    fence: null,
    fenceStart: -1,
    inIndented: false,
    lists: [],
    previousBlank: true,
    quoteDepth: 0
  }

  const code = lines.map((line, index) => scanCodeLine(scan, line, index))

  // A fence cut off before its closer (a clipped tool snippet) may count as prose.
  if (scan.fence && !openFenceIsCode) {
    code.fill(false, scan.fenceStart)
  }

  return code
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

/**
 * Every id the LAST `Sources` header outside code lists, mapped to
 * the source it may link to. Only entries in the Sources prose itself link:
 * an entry under a later heading or inside an indented code block still
 * counts as listed (its marker stays visible as text) but maps to `null`,
 * as does an entry whose address is unsafe.
 */
export function collectCitationSources(text: string): Map<string, CitationSource | null> {
  const sources = new Map<string, CitationSource | null>()

  // Every header spells `sources`; most replies never do, so skip the line scan.
  if (!SOURCES_QUICK_RE.test(text)) {
    return sources
  }

  const lines = text.split(/\r?\n/)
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
