const EMOJI_RE = /(?:[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}]|[\u{FE0F}\u{200D}]|[\u{E0020}-\u{E007F}])+/gu

const FENCED_CODE_RE = /```[\s\S]*?(?:```|$)/g
const INLINE_CODE_RE = /`([^`]+)`/g
const MARKDOWN_LINK_RE = /\[([^\]]+)\]\(([^)]+)\)/g
const PARAGRAPH_BREAK_RE = /[ \t]*\n{2,}[ \t]*/g
const PUNCTUATED_PARAGRAPH_BREAK_RE = /([.!?])([*_~`>"'’”)}\]]*)[ \t]*\n{2,}[ \t]*/g
const SOFT_BREAK_RE = /[ \t]*\n[ \t]*/g

// A file-link token ("MEDIA:/path/to/report.xlsx") renders as a chip on
// screen; spoken, its hyphenated slug makes voices loop. It is silence, but a
// sentence-final period/comma after it is kept ("see MEDIA:/x.py. Then"). The
// punctuation is split off in code: a lazy tail with a punctuation lookahead
// rescans the run at every step and is quadratic on a long "....." run.
const MEDIA_PATH_RE = /[ \t]*MEDIA:\S(\S*)/g
const TRAILING_SENTENCE_PUNCT = '.,;:!?)]'

function trailingSentencePunct(tail: string): string {
  let end = tail.length

  while (end > 0 && TRAILING_SENTENCE_PUNCT.includes(tail[end - 1])) {
    end -= 1
  }

  return tail.slice(end)
}
const LINE_FINAL_COLON_RE = /:\s*$/gm

const THINKING_PREFIX_RE =
  /^\s*(?:\([^)\n]{1,48}\)\s*)?(?:processing|thinking|reasoning|analyzing|pondering|contemplating|musing|cogitating|ruminating|deliberating|mulling|reflecting|computing|synthesizing|formulating|brainstorming)\.\.\.\s*/i

const URL_RE = /\bhttps?:\/\/\S+/gi

// --- Identifier-dense tokens (#119207) --------------------------------------
// Filenames with extensions, hashes, UUIDs, dense model/version IDs and paths
// are read character-by-character ("peyton-sample-20260922.wav" becomes
// "peyton dash sample dash two zero two six..."), making clean audio sound
// corrupted. They become silence, never a hardcoded English placeholder word
// (#86602: the reply may be in any language). Mirrored token-for-token by
// speech/synthesis/text_normalize.py (`prune_identifier_tokens_for_tts`) — keep both
// in lockstep and extend the shared corpus
// (tests/fixtures/identifier_speech_corpus.json) first.
const FILENAME_EXT_RE =
  /[\w.-]{0,60}\.(?:wav|ogg|mp3|flac|m4a|aac|py|pyc|ts|tsx|js|jsx|mjs|cjs|json|yaml|yml|toml|md|mdx|txt|csv|xlsx|xls|pdf|png|jpg|jpeg|gif|webp|svg|log|sql|sh|bash|zsh|rs|go|java|rb|php|html|css|lock|tar|gz|zip|db|sqlite|sqlite3|onnx|pt|bin|env|ini|conf|cfg|xml)\b/i

const UUID_RE = /[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}/
const HASH_PREFIX_HEX_RE = /\b(?:sha(?:-?256|-?512|-?1|3)?|blake2[ab]?|md5|crc32?)[:\s]+[0-9a-fA-F]{7,64}/gi
const HEX_RUN_RE = /[0-9a-fA-F]{7,64}/
const IDENTIFIER_TOKEN_RE = /[A-Za-z0-9_./~@-]+/g
// ISO-ish dates ("2026-09-28", "2026/06/02") and short numeric dates ("5/12", "05/12/2026").
const DATE_TOKEN_RE = /^(?:\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?|\d{1,2}\/\d{1,2}(?:\/(?:\d{2}|\d{4}))?)$/
const PHONE_TOKEN_RE = /^(?:1[-.])?\d{3}[-.]\d{3}[-.]\d{4}\.?$/
const FILE_EXT_SUFFIX_RE = /\.[A-Za-z0-9]{1,8}$/
// A path's last segment is spoken when it is plain words ("plan", "voice-sidecar");
// anything carrying digits or more than four parts stays silence.
const SPEAKABLE_NAME_RE = /^[A-Za-z]{2,}(?:[-_ ][A-Za-z]+){0,3}$/
// Filesystem roots say nothing about where a file is; a path falls back past them.
const PATH_ROOT_SEGMENTS = new Set(
  'opt var lib usr etc tmp bin sbin srv mnt proc sys dev home root users Users Library'.split(' ')
)

function isWholeFilename(token: string): boolean {
  const match = token.match(FILENAME_EXT_RE)

  return Boolean(match && match.index === 0 && match[0].length === token.length)
}

function isDenseIdentifier(token: string): boolean {
  if (token.includes('@') || DATE_TOKEN_RE.test(token)) {
    return false // email addresses, dates ("2026-09-28", "2026/06/02")
  }

  if (PHONE_TOKEN_RE.test(token)) {
    return false // phone numbers ("941-555-8319", "1-800.555.3135"); the two
    // hyphens ARE the format, not an identifier — TTS backends speak them.
  }

  if (/^(?:~\/|\.\.?\/|\/)/.test(token)) {
    return true // filesystem paths
  }

  if (token.includes('/') && (FILENAME_EXT_RE.test(token) || /\d/.test(token))) {
    return true // paths and dense model IDs ("meta-llama/Llama-3.3-70B-Instruct")
  }

  if (FILENAME_EXT_RE.test(token) || UUID_RE.test(token)) {
    return true
  }

  // Hex-hash runs ("73688014f78", "e3b0c442...") — digit-free runs
  // ("defaced") are legitimate words and stay.
  if (HEX_RUN_RE.test(token) && /\d/.test(token)) {
    return true
  }

  if (!/\d/.test(token)) {
    return false
  }

  const seps = ['_', '.', '/'].filter(char => token.includes(char)).length
  const hyphens = (token.match(/-/g) ?? []).length

  if (seps >= 2 || hyphens >= 2) {
    return true // v2.1.0-beta.3, Llama-3.3-70B, dated filename slugs
  }

  return token.includes('/') || (hyphens >= 1 && seps >= 1)
}

// "~/notes/plan.md" -> "plan"; "/opt/voice-sidecar" -> "voice sidecar"; else null.
// Mirrors `_speakable_path_name` in speech/synthesis/text_normalize.py.
function speakablePathName(token: string): null | string {
  const isPath = /^(?:~\/|\.\.?\/|\/)/.test(token) || (token.includes('/') && FILENAME_EXT_RE.test(token))

  if (!isPath && !isWholeFilename(token)) {
    return null
  }

  const segments = token.replace(/\/+$/, '').split('/')
  let name = (segments.at(-1) ?? '').replace(/^\.+/, '')

  if (isWholeFilename(name)) {
    name = name.replace(FILE_EXT_SUFFIX_RE, '')
  }

  if (SPEAKABLE_NAME_RE.test(name)) {
    return name.replace(/[-_]+/g, ' ')
  }

  // "/opt/build-tools/scripts/x.py" speaks "scripts" instead of leaving "in." hanging.
  // Only real paths walk back; a model ID stays silence.
  if (/^(?:~\/|\.\.?\/|\/)/.test(token)) {
    for (const segment of segments.slice(1, -1).reverse()) {
      if (!PATH_ROOT_SEGMENTS.has(segment) && SPEAKABLE_NAME_RE.test(segment)) {
        return segment.replace(/[-_]+/g, ' ')
      }
    }
  }

  return null
}

function spokenIdentifier(token: string): string {
  // Sentence punctuation glued to a token ("in /opt/x." / "on 5/12.") is not part of it.
  const bare = token.replace(/\.+$/, '')
  const tail = token.slice(bare.length)

  if (!bare || !isDenseIdentifier(bare)) {
    return token
  }

  const name = speakablePathName(bare)

  return name ? `${name}${tail}` : ` ${tail}`
}

function pruneIdentifierTokens(text: string): string {
  return text.replace(HASH_PREFIX_HEX_RE, ' ').replace(IDENTIFIER_TOKEN_RE, spokenIdentifier)
}

const MARKDOWN_TABLE_DELIMITER_CELL_RE = /^:?-{3,}:?$/

interface MarkdownTableRow {
  blockquoteDepth: number
  cells: string[]
}

function isUnescapedPipe(row: string, index: number): boolean {
  let backslashes = 0

  for (let cursor = index - 1; cursor >= 0 && row[cursor] === '\\'; cursor -= 1) {
    backslashes += 1
  }

  return backslashes % 2 === 0
}

function splitMarkdownTableCells(row: string): string[] {
  const cells: string[] = []
  let cellStart = 0

  for (let index = 0; index < row.length; index += 1) {
    if (row[index] === '|' && isUnescapedPipe(row, index)) {
      cells.push(row.slice(cellStart, index).trim())
      cellStart = index + 1
    }
  }

  cells.push(row.slice(cellStart).trim())

  return cells
}

function parseMarkdownTableRow(line: string): MarkdownTableRow | null {
  let row = line
  let blockquoteDepth = 0

  while (true) {
    const indentation = row.match(/^[ \t]*/)?.[0] ?? ''

    if (indentation.includes('\t') || indentation.length > 3) {
      return null
    }

    row = row.slice(indentation.length)

    if (!row.startsWith('>')) {
      break
    }

    blockquoteDepth += 1
    row = row.slice(1)

    if (row.startsWith(' ')) {
      row = row.slice(1)
    }
  }

  row = row.trimEnd()

  const pipeIndexes = [...row.matchAll(/\|/g)].map(match => match.index).filter(index => isUnescapedPipe(row, index))

  if (pipeIndexes.length === 0) {
    return null
  }

  const hasLeadingPipe = pipeIndexes[0] === 0
  const hasTrailingPipe = pipeIndexes.at(-1) === row.length - 1

  if (hasLeadingPipe) {
    row = row.slice(1)
  }

  if (hasTrailingPipe) {
    row = row.slice(0, -1)
  }

  const cells = splitMarkdownTableCells(row)

  if (cells.length < 2 && !(hasLeadingPipe && hasTrailingPipe && cells.length === 1)) {
    return null
  }

  return { blockquoteDepth, cells }
}

// The header row is spoken in place of the table ("Model, Price, Context."):
// the listener learns a table is on screen and what it compares, in the reply's
// own language, without the body data being read cell by cell (#86602). A
// table with an empty header stays silent — there is nothing to announce.
function speakableTableHeader(cells: string[]): string {
  const header = cells
    .map(cell => cell.replace(/\\\|/g, ' ').trim())
    .filter(Boolean)
    .join(', ')

  return header && !/[.!?:]$/.test(header) ? `${header}.` : header
}

function summarizeMarkdownTables(text: string): string {
  const lines = text.replace(/\r\n?/g, '\n').split('\n')
  const tableLines = new Set<number>()
  const headers = new Map<number, string>()

  let index = 1

  while (index < lines.length) {
    const delimiterRow = parseMarkdownTableRow(lines[index])
    const headerRow = parseMarkdownTableRow(lines[index - 1])

    if (
      !delimiterRow ||
      !headerRow ||
      !delimiterRow.cells.every(cell => MARKDOWN_TABLE_DELIMITER_CELL_RE.test(cell)) ||
      headerRow.cells.length !== delimiterRow.cells.length ||
      headerRow.blockquoteDepth !== delimiterRow.blockquoteDepth
    ) {
      index += 1

      continue
    }

    tableLines.add(index - 1)
    tableLines.add(index)
    headers.set(index - 1, speakableTableHeader(headerRow.cells))

    let rowIndex = index + 1

    for (; rowIndex < lines.length; rowIndex += 1) {
      const bodyRow = parseMarkdownTableRow(lines[rowIndex])

      if (!bodyRow || bodyRow.blockquoteDepth !== delimiterRow.blockquoteDepth) {
        break
      }

      tableLines.add(rowIndex)
    }

    index = rowIndex
  }

  return lines
    .flatMap((line, index) => {
      if (!tableLines.has(index)) {
        return [line]
      }

      const header = headers.get(index)

      return header ? [header] : []
    })
    .join('\n')
}

function normalizeLineBreaks(text: string): string {
  return text
    .replace(/\r\n?/g, '\n')
    .replace(/(\p{L})-\n(\p{L})/gu, '$1$2')
    .replace(PUNCTUATED_PARAGRAPH_BREAK_RE, '$1$2 ')
    .replace(PARAGRAPH_BREAK_RE, '. ')
    .replace(SOFT_BREAK_RE, ' ')
}

// ---------------------------------------------------------------------------
// Sentence cutter for the streaming TTS session — mirrors the server-side
// SentenceChunker's contract: emit complete sentences as they form, hold
// the incomplete tail, flush everything on finish.
// ---------------------------------------------------------------------------

const SENTENCE_CUT_RE = /[.!?…。！？]+["'”’)\]]*\s+/g
const MIN_SENTENCE_CHARS = 24

export function cutSentences(
  buffer: string,
  flush: boolean,
  minSentenceChars?: null | number
): { sentences: string[]; rest: string } {
  // tts.streaming.min_len when the backend sends it (a 5–7 char CJK opener is a
  // whole clause); the historical 24 for older backends without the key.
  const minChars = minSentenceChars ?? MIN_SENTENCE_CHARS
  const sentences: string[] = []
  let rest = buffer
  let start = 0

  SENTENCE_CUT_RE.lastIndex = 0

  let match = SENTENCE_CUT_RE.exec(buffer)

  while (match) {
    const end = match.index + match[0].length
    const candidate = buffer.slice(start, end).trim()

    // Too-short fragments ("e.g. ", "1. ") stay buffered so we don't fire a
    // provider call per abbreviation — unless a later boundary extends them.
    if (candidate.length >= minChars) {
      sentences.push(candidate)
      start = end
    }

    match = SENTENCE_CUT_RE.exec(buffer)
  }

  rest = buffer.slice(start)

  if (flush) {
    const tail = rest.trim()

    if (tail) {
      sentences.push(tail)
    }

    rest = ''
  }

  return { sentences, rest }
}

// A clause ends on , ; : or a spaced dash, followed by whitespace ("1,000" and
// "well-known" never cut).
const CLAUSE_CUT_RE = /(?:[,;:，；、]|\s[—–-])\s+/g
const FIRST_CLAUSE_MIN_WORDS = 4
const FIRST_CLAUSE_MIN_CHARS = 20

/**
 * cutSentences, except the reply's FIRST chunk may end at a clause boundary
 * once it holds at least four words and 20 characters: speech starts on
 * "Right now in Lisbon," instead of waiting for the whole first sentence.
 */
export function cutSpeechChunks(
  buffer: string,
  flush: boolean,
  minSentenceChars: null | number | undefined,
  firstChunk: boolean
): { sentences: string[]; rest: string } {
  const cut = cutSentences(buffer, flush, minSentenceChars)

  if (!firstChunk || cut.sentences.length > 0) {
    return cut
  }

  CLAUSE_CUT_RE.lastIndex = 0

  for (let match = CLAUSE_CUT_RE.exec(buffer); match; match = CLAUSE_CUT_RE.exec(buffer)) {
    const end = match.index + match[0].length
    const clause = buffer.slice(0, end).trim()

    if (clause.length >= FIRST_CLAUSE_MIN_CHARS && clause.split(/\s+/).length >= FIRST_CLAUSE_MIN_WORDS) {
      const rest = cutSentences(buffer.slice(end), flush, minSentenceChars)

      return { sentences: [clause, ...rest.sentences], rest: rest.rest }
    }
  }

  return cut
}

/** Incremental wrapper over cutSentences() for the sync (non-streaming
 *  provider) fallback. Deliberately a pure accumulator — like the streaming
 *  session's ingest (voice-playback.ts) — because the reply text it is fed is
 *  already text-parts-only (reasoning lives in separate parts). */
export class IncrementalSpeechSentenceBuffer {
  private buffer = ''

  append(delta: string): string[] {
    const { sentences, rest } = cutSentences(this.buffer + delta, false)
    this.buffer = rest

    return sentences
  }

  flush(): string[] {
    const { sentences } = cutSentences(this.buffer, true)
    this.buffer = ''

    return sentences
  }
}

// The agent loop's own status lines ("Operation interrupted: waiting for model response (3s).")
// land in the reply bubble when a turn is interrupted. They are runtime state, not speech.
const RUNTIME_STATUS_LINE_RE = /^[ \t]*Operation interrupted\b[^\n]*(?:\n|$)/gim

/** The text without the agent runtime's status lines. */
export function stripRuntimeStatusLines(text: string): string {
  return text.replace(RUNTIME_STATUS_LINE_RE, '')
}

// A line that is only `::name{…}` directives (lib/transcript-directives.ts) is a card on screen: silence
// aloud. The first alternative consumes a fenced block whole, so an example inside one is left alone.
// Mirrored by speech/synthesis/text_normalize.py (`_DIRECTIVE_LINE_RE`).
const DIRECTIVE_LINE_RE =
  /(^[ \t]*(`{3,}|~{3,})[\s\S]*?(?:^[ \t]*\2|$(?![\s\S])))|^ {0,3}(?:::[a-z][a-z0-9-]{0,63}\{[^{}]{0,2048}\}[ \t]*)+$/gm

export function sanitizeTextForSpeech(text: string): string {
  // Tables first: their right-align marker is a trailing colon (":-"), and
  // closing colons before the table detector runs would mangle it.
  const withoutTables = summarizeMarkdownTables(
    stripRuntimeStatusLines(String(text)).replace(DIRECTIVE_LINE_RE, '$1')
  )

  // Close line-final colons BEFORE newlines are flattened: "the regex list:"
  // followed by a code block keeps its colon if this runs after the flatten,
  // and the voice hangs on it. Closing early turns it into "the regex list.".
  const pre = withoutTables.replace(LINE_FINAL_COLON_RE, '.')

  // Unspeakable tokens are silence, never a placeholder word: an English
  // "code block omitted" / "link" is wrong for every non-English voice.
  // Identifier-dense tokens (filenames, hashes, model IDs, paths — #119207)
  // run AFTER code fences/inline code/links are consumed so their contents
  // are not double-processed, and AFTER URLs/MEDIA: tokens, which own
  // themselves.
  const withoutIdentifiers = pruneIdentifierTokens(
    normalizeLineBreaks(pre)
      .replace(FENCED_CODE_RE, '')
      .replace(THINKING_PREFIX_RE, ' ')
      .replace(MARKDOWN_LINK_RE, '$1')
      .replace(INLINE_CODE_RE, '$1')
      .replace(URL_RE, '')
      .replace(MEDIA_PATH_RE, (_token: string, tail: string) => trailingSentencePunct(tail))
      .replace(EMOJI_RE, ' ')
  )

  return withoutIdentifiers
    .replace(/^#{1,6}\s+/gm, '')
    .replace(/[*_~>#]/g, '')
    .replace(/^\s*[-+*]\s+/gm, '')
    .replace(/:\s*$/, '.') // colon orphaned when its link/code was stripped
    .replace(/\s+/g, ' ')
    .trim()
}
