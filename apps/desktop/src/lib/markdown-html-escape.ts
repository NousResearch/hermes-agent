// HTML-shaped prose tokens (`<tool_call>`, `<observation>`...) that are NOT
// real inline elements get swallowed by the HTML-aware renderer (parse5 sees
// an unclosed tag and consumes the rest of the message). Match unknown tag-like
// runs and escape them to entities; known safe tags pass through untouched,
// and CommonMark angle-bracket link destinations (`[x](<My Docs/a.md>)` or
// `[ref]: <My Docs/a.md>`) survive so remark-stage link rewriters still see
// them.
const HTML_TAG_RE = /<\/?([A-Za-z][A-Za-z0-9:_-]*)(?=\s|\/?>)[^<>]*>/g

const SAFE_HTML_TAG_NAMES = new Set([
  'a',
  'abbr',
  'b',
  'blockquote',
  'br',
  'cite',
  'code',
  'data',
  'del',
  'details',
  'div',
  'em',
  'figcaption',
  'figure',
  'h1',
  'h2',
  'h3',
  'h4',
  'h5',
  'h6',
  'hr',
  'i',
  'img',
  'ins',
  'kbd',
  'li',
  'mark',
  'ol',
  'p',
  'pre',
  'q',
  'rp',
  'rt',
  'ruby',
  's',
  'samp',
  'small',
  'span',
  'strong',
  'sub',
  'summary',
  'sup',
  'table',
  'tbody',
  'td',
  'tfoot',
  'th',
  'thead',
  'tr',
  'u',
  'ul',
  'var',
  'wbr'
])

// HTML raw-text / RCDATA / template elements swallow all subsequent content
// until a matching closing tag (or EOF) when parsed by rehype-raw. Never exempt
// them from escaping as pseudo-angle-bracket link destinations.
const RAW_TEXT_HTML_TAG_NAMES = new Set([
  'iframe',
  'noembed',
  'noframes',
  'noscript',
  'plaintext',
  'script',
  'style',
  'template',
  'textarea',
  'title',
  'xmp'
])

const URI_AUTOLINK_RE = /<[A-Za-z][A-Za-z0-9+.-]{1,31}:[^\s<>]*>/y

export interface ProseLinkContextState {
  lineHasNonSpace: boolean
  openBracketDepth: number
  prevLineAllowsDefinition: boolean
  prevLineBlockquoteDepth: number
}

interface SegmentLinkCursor {
  cachedLinePrefix: LineContainerPrefix | null
  cachedLineStart: number
  cursor: number
  lineStart: number
  unclosedDoubleQuoteUntil: number
  unclosedSingleQuoteUntil: number
}

interface LineContainerPrefix {
  blockquoteDepth: number
  contentStart: number
  hasListMarker: boolean
  indent: number
}

export function createProseLinkContextState(): ProseLinkContextState {
  return {
    lineHasNonSpace: false,
    openBracketDepth: 0,
    prevLineAllowsDefinition: true,
    prevLineBlockquoteDepth: 0
  }
}

export function isEscapedAt(text: string, index: number): boolean {
  let slashCount = 0

  for (let cursor = index - 1; cursor >= 0 && text[cursor] === '\\'; cursor -= 1) {
    slashCount += 1
  }

  return slashCount % 2 === 1
}

function isHorizontalSpace(ch: string | undefined): boolean {
  return ch === ' ' || ch === '\t'
}

export function skipHorizontalSpaces(line: string, start: number): number {
  let index = start

  while (index < line.length && isHorizontalSpace(line[index])) {
    index += 1
  }

  return index
}

function skipOptionalBlockquotePrefix(source: string, index: number): number {
  let cursor = index

  while (cursor < source.length) {
    let probe = cursor
    let spaces = 0

    while (probe < source.length && spaces < 3 && source[probe] === ' ') {
      probe += 1
      spaces += 1
    }

    if (source[probe] !== '>') {
      break
    }

    probe += 1

    if (isHorizontalSpace(source[probe])) {
      probe += 1
    }

    cursor = probe
  }

  return cursor
}

function skipSingleLineEnding(source: string, index: number): number | null {
  if (source[index] === '\r' && source[index + 1] === '\n') {
    return index + 2
  }

  if (source[index] === '\n' || source[index] === '\r') {
    return index + 1
  }

  return null
}

function isLineEnd(source: string, index: number): boolean {
  return index >= source.length || source[index] === '\n' || source[index] === '\r'
}

function skipLinkWhitespace(source: string, index: number): number {
  const cursor = skipHorizontalSpaces(source, index)
  const afterNewline = skipSingleLineEnding(source, cursor)

  if (afterNewline === null) {
    return cursor
  }

  const nextLine = skipHorizontalSpaces(source, skipOptionalBlockquotePrefix(source, afterNewline))

  return isLineEnd(source, nextLine) ? cursor : nextLine
}

function titleCloseDelimiter(open: string): string | null {
  if (open === '(') {
    return ')'
  }

  return open === '"' || open === "'" ? open : null
}

function isBlockedUnclosedQuote(open: string, start: number, seg: SegmentLinkCursor): boolean {
  if (open === '"') {
    return start < seg.unclosedDoubleQuoteUntil
  }

  return open === "'" && start < seg.unclosedSingleQuoteUntil
}

function recordUnclosedQuote(open: string, limit: number, seg: SegmentLinkCursor): void {
  if (open === '"') {
    seg.unclosedDoubleQuoteUntil = Math.max(seg.unclosedDoubleQuoteUntil, limit)
  } else if (open === "'") {
    seg.unclosedSingleQuoteUntil = Math.max(seg.unclosedSingleQuoteUntil, limit)
  }
}

function skipTitleAt(source: string, start: number, seg: SegmentLinkCursor): number | null {
  const open = source[start]
  const close = titleCloseDelimiter(open)

  if (!close || isBlockedUnclosedQuote(open, start, seg)) {
    return null
  }

  for (let i = start + 1; i < source.length; i += 1) {
    const ch = source[i]

    if (ch === '\n' || ch === '\r') {
      const afterNewline = skipSingleLineEnding(source, i) ?? i + 1
      const nextLine = skipHorizontalSpaces(source, skipOptionalBlockquotePrefix(source, afterNewline))

      if (isLineEnd(source, nextLine)) {
        recordUnclosedQuote(open, nextLine, seg)

        return null
      }

      i = nextLine - 1
      continue
    }

    if (ch === '\\') {
      i += 1
      continue
    }

    // CommonMark §4.7 forbids unescaped '(' inside a parenthesized link title.
    if (open === '(' && ch === '(') {
      return null
    }

    if (ch === close) {
      return i + 1
    }
  }

  recordUnclosedQuote(open, source.length, seg)

  return null
}

function skipHorizontalSpacesBack(source: string, index: number): number {
  let cursor = index

  while (cursor >= 0 && isHorizontalSpace(source[cursor])) {
    cursor -= 1
  }

  return cursor
}

function skipLinkWhitespaceBack(source: string, index: number): number {
  let cursor = skipHorizontalSpacesBack(source, index)
  let lineCheck = cursor

  while (lineCheck >= 0 && (source[lineCheck] === '>' || isHorizontalSpace(source[lineCheck]))) {
    lineCheck -= 1
  }

  if (lineCheck >= 0 && (source[lineCheck] === '\n' || source[lineCheck] === '\r')) {
    if (source[lineCheck] === '\n' && lineCheck > 0 && source[lineCheck - 1] === '\r') {
      lineCheck -= 1
    }

    const prev = skipHorizontalSpacesBack(source, lineCheck - 1)

    if (prev >= 0 && source[prev] !== '\n' && source[prev] !== '\r') {
      cursor = prev
    }
  }

  return cursor
}

function matchListMarkerSuffix(source: string, pos: number, end: number): number | null {
  if (pos >= end) {
    return end
  }

  const ch = source[pos]

  if (isHorizontalSpace(ch)) {
    return Math.min(end, pos + 1)
  }

  return ch === '\n' || ch === '\r' ? pos : null
}

function matchListItemMarker(source: string, pos: number, end: number): number | null {
  const ch = source[pos]

  if (ch === '-' || ch === '+' || ch === '*') {
    return matchListMarkerSuffix(source, pos + 1, end)
  }

  let digits = 0

  while (pos + digits < end && digits < 9 && source[pos + digits] >= '0' && source[pos + digits] <= '9') {
    digits += 1
  }

  if (digits === 0) {
    return null
  }

  const delim = source[pos + digits]

  if (delim !== '.' && delim !== ')') {
    return null
  }

  return matchListMarkerSuffix(source, pos + digits + 1, end)
}

function stripLineContainerPrefix(source: string, lineStart: number, lineEnd: number): LineContainerPrefix {
  let pos = lineStart
  let blockquoteDepth = 0
  let hasListMarker = false

  while (pos < lineEnd) {
    let probe = pos
    let spaces = 0

    while (probe < lineEnd && spaces < 3 && source[probe] === ' ') {
      probe += 1
      spaces += 1
    }

    if (probe < lineEnd && source[probe] === '>') {
      blockquoteDepth += 1
      pos = probe + 1

      if (pos < lineEnd && isHorizontalSpace(source[pos])) {
        pos += 1
      }

      continue
    }

    const afterList = matchListItemMarker(source, probe, lineEnd)

    if (afterList !== null) {
      hasListMarker = true
      pos = afterList
      continue
    }

    break
  }

  let indent = 0

  while (pos < lineEnd && isHorizontalSpace(source[pos])) {
    pos += 1
    indent += 1
  }

  return { blockquoteDepth, contentStart: pos, hasListMarker, indent }
}

function isThematicBreak(source: string, start: number, end: number): boolean {
  const marker = source[start]

  if (marker !== '*' && marker !== '-' && marker !== '_') {
    return false
  }

  let count = 0

  for (let i = start; i < end; i += 1) {
    const ch = source[i]

    if (ch === marker) {
      count += 1
    } else if (!isHorizontalSpace(ch)) {
      return false
    }
  }

  return count >= 3
}

function isAtxHeading(source: string, start: number, end: number): boolean {
  let count = 0

  while (start + count < end && source[start + count] === '#' && count <= 6) {
    count += 1
  }

  if (count === 0 || count > 6) {
    return false
  }

  const next = start + count

  return next >= end || isHorizontalSpace(source[next])
}

function isDefinitionLineStart(source: string, start: number, end: number): boolean {
  if (source[start] !== '[') {
    return false
  }

  for (let i = start + 1; i < end - 1; i += 1) {
    const ch = source[i]

    if (ch === '\\') {
      i += 1
      continue
    }

    if (ch === '[') {
      return false
    }

    if (ch === ']') {
      return i > start + 1 && source[i + 1] === ':'
    }
  }

  return false
}

function classifyLineForNextDefinition(
  source: string,
  lineStart: number,
  lineEnd: number,
  prevLineAllowsDefinition: boolean,
  prevLineBlockquoteDepth: number
): { allowsNextDefinition: boolean; blockquoteDepth: number; resetsBrackets: boolean } {
  let end = lineEnd

  if (end > lineStart && source[end - 1] === '\r') {
    end -= 1
  }

  const { blockquoteDepth, contentStart, hasListMarker, indent } = stripLineContainerPrefix(source, lineStart, end)

  if (contentStart >= end) {
    return { allowsNextDefinition: true, blockquoteDepth, resetsBrackets: true }
  }

  if (indent > 3) {
    return { allowsNextDefinition: false, blockquoteDepth, resetsBrackets: false }
  }

  const headingOrBreak = isAtxHeading(source, contentStart, end) || isThematicBreak(source, contentStart, end)
  const lineCanBeDefinition = prevLineAllowsDefinition || hasListMarker || blockquoteDepth !== prevLineBlockquoteDepth
  const allowsNextDefinition =
    headingOrBreak || (lineCanBeDefinition && isDefinitionLineStart(source, contentStart, end))

  return { allowsNextDefinition, blockquoteDepth, resetsBrackets: headingOrBreak }
}

function finishCursorLine(
  source: string,
  newlineIndex: number,
  state: ProseLinkContextState,
  seg: SegmentLinkCursor
): void {
  if (seg.lineStart >= 0) {
    const info = classifyLineForNextDefinition(
      source,
      seg.lineStart,
      newlineIndex,
      state.prevLineAllowsDefinition,
      state.prevLineBlockquoteDepth
    )

    state.prevLineAllowsDefinition = info.allowsNextDefinition
    state.prevLineBlockquoteDepth = info.blockquoteDepth

    if (info.resetsBrackets) {
      state.openBracketDepth = 0
    }
  } else {
    state.prevLineAllowsDefinition = false
    state.prevLineBlockquoteDepth = 0
  }

  seg.lineStart = newlineIndex + 1
  state.lineHasNonSpace = false
}

function skipOpaqueSpan(source: string, limit: number, state: ProseLinkContextState, seg: SegmentLinkCursor): void {
  while (seg.cursor < limit) {
    const ch = source[seg.cursor]

    if (ch === '\n') {
      finishCursorLine(source, seg.cursor, state, seg)
    } else if (!isHorizontalSpace(ch) && ch !== '\r') {
      state.lineHasNonSpace = true
    }

    seg.cursor += 1
  }
}

function getCachedLinePrefix(source: string, seg: SegmentLinkCursor): LineContainerPrefix {
  if (seg.cachedLineStart !== seg.lineStart || !seg.cachedLinePrefix) {
    seg.cachedLineStart = seg.lineStart
    seg.cachedLinePrefix = stripLineContainerPrefix(source, seg.lineStart, source.length)
  }

  return seg.cachedLinePrefix
}

function resetOpenBracketsAtLineStart(source: string, state: ProseLinkContextState, seg: SegmentLinkCursor): void {
  if (state.openBracketDepth === 0 || seg.lineStart < 0 || seg.cursor !== seg.lineStart) {
    return
  }

  const prefix = getCachedLinePrefix(source, seg)

  if (prefix.hasListMarker || prefix.blockquoteDepth > state.prevLineBlockquoteDepth) {
    state.openBracketDepth = 0

    return
  }

  if (prefix.indent > 3) {
    return
  }

  const first = source[prefix.contentStart]

  if (first !== '#' && first !== '*' && first !== '-' && first !== '_') {
    return
  }

  const newlineIndex = source.indexOf('\n', prefix.contentStart)
  let lineEnd = newlineIndex === -1 ? source.length : newlineIndex

  if (lineEnd > prefix.contentStart && source[lineEnd - 1] === '\r') {
    lineEnd -= 1
  }

  if (isAtxHeading(source, prefix.contentStart, lineEnd) || isThematicBreak(source, prefix.contentStart, lineEnd)) {
    state.openBracketDepth = 0
  }
}

function advanceSegmentCursor(
  source: string,
  limit: number,
  state: ProseLinkContextState,
  seg: SegmentLinkCursor
): void {
  while (seg.cursor < limit) {
    if (seg.cursor === seg.lineStart) {
      resetOpenBracketsAtLineStart(source, state, seg)
    }

    const ch = source[seg.cursor]

    if (ch === '\\') {
      const next = source[seg.cursor + 1]

      if (next !== undefined && next !== '\n' && next !== '\r') {
        state.lineHasNonSpace = true
        seg.cursor += 2
        continue
      }
    }

    if (ch === '<') {
      URI_AUTOLINK_RE.lastIndex = seg.cursor
      const autolink = URI_AUTOLINK_RE.exec(source)

      if (autolink && seg.cursor + autolink[0].length <= limit) {
        state.lineHasNonSpace = true
        seg.cursor += autolink[0].length
        continue
      }
    }

    if (ch === '\n') {
      finishCursorLine(source, seg.cursor, state, seg)
      seg.cursor += 1
      continue
    }

    if (ch === '[') {
      state.openBracketDepth += 1
    } else if (ch === ']' && state.openBracketDepth > 0) {
      state.openBracketDepth -= 1
    }

    if (!isHorizontalSpace(ch) && ch !== '\r') {
      state.lineHasNonSpace = true
    }

    seg.cursor += 1
  }
}

function hasLeadingDefinitionPrefix(
  source: string,
  openBracket: number,
  state: ProseLinkContextState,
  seg: SegmentLinkCursor
): boolean {
  if (seg.lineStart < 0 || openBracket < seg.lineStart) {
    return false
  }

  const { blockquoteDepth, contentStart, hasListMarker, indent } = getCachedLinePrefix(source, seg)

  if (contentStart !== openBracket || indent > 3) {
    return false
  }

  return state.prevLineAllowsDefinition || hasListMarker || blockquoteDepth !== state.prevLineBlockquoteDepth
}

function isLinkDefinitionOpener(
  source: string,
  colonIndex: number,
  state: ProseLinkContextState,
  seg: SegmentLinkCursor
): boolean {
  if (source[colonIndex] !== ':' || source[colonIndex - 1] !== ']' || isEscapedAt(source, colonIndex - 1)) {
    return false
  }

  // Walk back only across valid label characters so repeated `]:<x>` on one
  // line never re-scans earlier spans (strictly O(N) across the document).
  let openBracket = colonIndex - 2

  while (openBracket >= 0) {
    const ch = source[openBracket]

    if (ch === '[' || ch === ']' || ch === '\n') {
      break
    }

    openBracket -= 1
  }

  if (
    openBracket < 0 ||
    source[openBracket] !== '[' ||
    isEscapedAt(source, openBracket) ||
    colonIndex - 1 <= openBracket + 1
  ) {
    return false
  }

  return hasLeadingDefinitionPrefix(source, openBracket, state, seg)
}

function hasValidAngleDestinationTail(source: string, end: number, isInline: boolean, seg: SegmentLinkCursor): boolean {
  const afterIndex = isInline ? skipLinkWhitespace(source, end) : skipHorizontalSpaces(source, end)
  const matchesEnd = (index: number) => (isInline ? source[index] === ')' : isLineEnd(source, index))

  if (matchesEnd(afterIndex)) {
    return true
  }

  if (afterIndex === end) {
    return false
  }

  const afterTitle = skipTitleAt(source, afterIndex, seg)
  const afterTail =
    afterTitle === null
      ? -1
      : isInline
        ? skipLinkWhitespace(source, afterTitle)
        : skipHorizontalSpaces(source, afterTitle)

  return afterTitle !== null && matchesEnd(afterTail)
}

function isAngleBracketLinkDestination(
  source: string,
  start: number,
  end: number,
  state: ProseLinkContextState,
  seg: SegmentLinkCursor
): boolean {
  const beforeIndex = skipLinkWhitespaceBack(source, start - 1)

  if (beforeIndex < 1) {
    return false
  }

  advanceSegmentCursor(source, beforeIndex - 1, state, seg)

  const isInline =
    source[beforeIndex] === '(' &&
    source[beforeIndex - 1] === ']' &&
    !isEscapedAt(source, beforeIndex - 1) &&
    state.openBracketDepth > 0

  if (!isInline && !isLinkDefinitionOpener(source, beforeIndex, state, seg)) {
    return false
  }

  return hasValidAngleDestinationTail(source, end, isInline, seg)
}

export function advanceStateOverSkippedSpan(span: string, state: ProseLinkContextState): void {
  if (!span) {
    return
  }

  if (span.includes('\n')) {
    state.openBracketDepth = 0
    state.prevLineAllowsDefinition = false
    state.prevLineBlockquoteDepth = 0
    state.lineHasNonSpace = !span.endsWith('\n')
  } else {
    state.lineHasNonSpace = true
  }
}

export function escapeUnknownHtmlLikeTags(text: string, state: ProseLinkContextState, advanceToEnd: boolean): string {
  const segmentStartedMidLine = state.lineHasNonSpace
  const seg: SegmentLinkCursor = {
    cachedLinePrefix: null,
    cachedLineStart: -2,
    cursor: 0,
    lineStart: segmentStartedMidLine ? -1 : 0,
    unclosedDoubleQuoteUntil: -1,
    unclosedSingleQuoteUntil: -1
  }
  const result = text.includes('<')
    ? text.replace(HTML_TAG_RE, (tag: string, name: string, offset: number, source: string) => {
        const lowerName = name.toLowerCase()

        if (SAFE_HTML_TAG_NAMES.has(lowerName)) {
          advanceSegmentCursor(source, offset, state, seg)
          skipOpaqueSpan(source, offset + tag.length, state, seg)

          return tag
        }

        if (
          !RAW_TEXT_HTML_TAG_NAMES.has(lowerName) &&
          isAngleBracketLinkDestination(source, offset, offset + tag.length, state, seg)
        ) {
          advanceSegmentCursor(source, offset, state, seg)
          skipOpaqueSpan(source, offset + tag.length, state, seg)

          return tag
        }

        return tag.replace(/</g, '&lt;').replace(/>/g, '&gt;')
      })
    : text

  if (advanceToEnd) {
    advanceSegmentCursor(text, text.length, state, seg)
  }

  return result
}
