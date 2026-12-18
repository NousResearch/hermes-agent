/**
 * Select-to-reply quotes.
 *
 * Highlight text in the transcript → "Reply" drops it into the composer as a
 * quote block. A quote lives in the draft as a reference token,
 * `@quote:`<QUOTE_MARK><escaped text>``, so it rides the same hydrate / undo /
 * draft-restore rails as every other chip. Right before a message leaves for
 * the agent the tokens are rewritten to markdown blockquotes (`> text`), which
 * is what the agent reads and what the sent bubble renders as a quote.
 *
 * Two properties matter:
 * - The token only exists if the composer made it. `QUOTE_MARK` is a private-use
 *   character nobody types, so prose, URLs, code samples and other reference
 *   values that merely contain `@quote:` are never rewritten.
 * - The text is carried losslessly (indentation, repeated spaces, blank lines,
 *   backticks, tabs). Only the chip's preview label is flattened.
 */

/** First character inside a quote token's fence: marks it as composer-made. */
export const QUOTE_MARK = '\uE000'

/** What the composer chip shows before cutting the quote off with "…". */
export const QUOTE_LABEL_MAX = 140

/** Hard ceiling on a stored quote — a whole-page selection is still just context. */
export const QUOTE_MAX = 4000

const QUOTE_TOKEN_RE = new RegExp(`@quote:\`${QUOTE_MARK}([^\`\\n]*)\``, 'g')

/** Characters that cannot ride raw inside a one-line, backtick-fenced token value. */
const ESCAPED_RE = new RegExp(`[%\`\\n\\r\\u2028\\u2029${QUOTE_MARK}]`, 'g')
const UNESCAPE_RE = /%(0025|0060|000A|000D|2028|2029|E000)/g

const escapeChar = (ch: string) => `%${ch.charCodeAt(0).toString(16).toUpperCase().padStart(4, '0')}`

/** Cut at `max` code points without leaving half an emoji. */
function clip(value: string, max: number): string {
  const points = Array.from(value)

  return points.length > max ? `${points.slice(0, max - 1).join('').trimEnd()}…` : value
}

/**
 * Selected text → the single-line value a `@quote:` token carries.
 * Lossless apart from line endings (CRLF → LF), the blank lines at the very start and end of the
 * selection, and the {@link QUOTE_MAX} cap.
 */
export function encodeQuote(raw: string): string {
  const text = raw.replace(/\r\n?/g, '\n').replace(/^\n+|\n+$/g, '')

  return text.trim() ? QUOTE_MARK + clip(text, QUOTE_MAX).replace(ESCAPED_RE, escapeChar) : ''
}

/** The quote's original text, or null when the value was not made by {@link encodeQuote}. */
export function decodeQuote(id: string): null | string {
  return id.startsWith(QUOTE_MARK)
    ? id.slice(1).replace(UNESCAPE_RE, (_, hex: string) => String.fromCharCode(parseInt(hex, 16)))
    : null
}

/** The composer chip's visible text: one line, cut off with "…". */
export function quoteLabel(id: string, max = QUOTE_LABEL_MAX): string {
  const flat = (decodeQuote(id) ?? id).replace(/\s+/g, ' ').trim()

  return clip(flat, max)
}

/**
 * Same rule as the backend's `inert_references()` (agent/context_references.py): a quoted `@file:`,
 * `@url:`, `@diff` or plugin `@kind:` is context, not an instruction, so its `@` turns fullwidth
 * and nothing expands server-side. Keep the start pattern in step with `_REFERENCE_START`.
 */
const REFERENCE_START_RE = /(?<![\w/])@(?=(?:diff|staged)(?![\w-])|[A-Za-z][\w-]*:(?=\S|$)|(?:diff|staged)\b)/g

export const inertReferences = (line: string): string => line.replace(REFERENCE_START_RE, '\uff20')

/**
 * Rewrite every composer-made `@quote:` token in a draft to markdown blockquotes.
 *
 * Each quote becomes its own paragraph; whatever the user typed around it stays as paragraphs of
 * its own, so the agent reads "quote → comment → quote → comment" in the order they were written.
 * Text that merely contains `@quote:` is left byte-for-byte alone.
 */
export function expandQuoteRefs(text: string): string {
  if (!text.includes(QUOTE_MARK)) {
    return text
  }

  const blocks: string[] = []
  let cursor = 0

  // Only the separators the composer adds around a chip go: newlines, and one space after it.
  // Indentation the user typed (a code comment, a list) is theirs.
  const pushProse = (chunk: string, first: boolean) => {
    const prose = (first ? chunk : chunk.replace(/^\n* ?/, '')).replace(/[ \t\n]+$/, '').replace(/^\n+/, '')

    if (prose) {
      blocks.push(prose)
    }
  }

  for (const match of text.matchAll(QUOTE_TOKEN_RE)) {
    const start = match.index ?? 0

    pushProse(text.slice(cursor, start), cursor === 0)
    blocks.push(
      (decodeQuote(`${QUOTE_MARK}${match[1]}`) ?? '')
        .split('\n')
        .map(line => `> ${inertReferences(line)}`)
        .join('\n')
    )
    cursor = start + match[0].length
  }

  // The private-use mark alone is not a quote: with no real token the draft goes out byte-for-byte.
  if (!cursor) {
    return text
  }

  pushProse(text.slice(cursor), false)

  return blocks.join('\n\n')
}

export type QuoteBlock = { kind: 'quote'; lines: string[] } | { kind: 'text'; text: string }

/**
 * Split sent text into prose and `> ` quote runs, for the user bubble.
 * Text with no quote lines comes back as a single `text` block, untouched.
 */
export function splitQuoteBlocks(text: string): QuoteBlock[] {
  if (!/(^|\n)> /.test(text)) {
    return [{ kind: 'text', text }]
  }

  const blocks: QuoteBlock[] = []
  let prose: string[] = []
  let quote: string[] = []

  const flushProse = () => {
    if (prose.length) {
      // The blank line that separated prose from a quote is layout, not content.
      const joined = prose.join('\n').replace(/^\n+|\n+$/g, '')

      if (joined) {
        blocks.push({ kind: 'text', text: joined })
      }

      prose = []
    }
  }

  const flushQuote = () => {
    if (quote.length) {
      blocks.push({ kind: 'quote', lines: quote })
      quote = []
    }
  }

  const lines = text.split('\n')

  // A bare ">" is a blank line INSIDE a quote (stores trim the trailing space off "> "). Anywhere
  // else — alone, or between ordinary lines — it is just the character the user typed.
  const blankInsideQuote = (from: number) => {
    let next = from

    while (lines[next] === '>') {
      next += 1
    }

    return lines[next]?.startsWith('> ') ?? false
  }

  lines.forEach((line, index) => {
    if (line.startsWith('> ') || (line === '>' && quote.length > 0 && blankInsideQuote(index))) {
      flushProse()
      quote.push(line.slice(2))
    } else {
      flushQuote()
      prose.push(line)
    }
  })

  flushProse()
  flushQuote()

  return blocks
}
