/**
 * Rescue CJK `**...**` strong-emphasis spans that CommonMark 0.30 rejects.
 *
 * Under CommonMark's flanking-delimiter rules, `**` immediately preceded by a
 * CJK character and followed by punctuation (`一份**「冲突归零」**的`), or
 * immediately preceded by punctuation and followed by a CJK character
 * (`提升**100%**的效果`), fails the left/right-flanking check and renders as
 * literal asterisks.
 *
 * Instead of injecting `U+200B` zero-width spaces (which pollute clipboard
 * copy-out), this pass rewrites only the non-flanking pairs to
 * `<strong>...</strong>` (whitelisted in `SAFE_HTML_TAG_NAMES` for
 * `rehype-raw`). Pairs that CommonMark already parses natively stay untouched
 * as `**...**`.
 */

const UNICODE_PUNCT_OR_SYMBOL_RE = /[\p{P}\p{S}]/u
const UNICODE_WHITESPACE_RE = /^\s$/u
// East Asian scripts (Han, Hiragana, Katakana, Hangul), CJK/fullwidth
// punctuation, and Unicode curly quotation marks (`‘’“”`).
const CJK_OR_SMART_QUOTE_RE =
  /[\u2018-\u201f\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af\uff00-\uffef]/u
const AUTOLINK_OR_HTML_TAG_AT_RE = /<(?:https?:\/\/[^><\s]+|\/?[A-Za-z][A-Za-z0-9:_-]*(?:\s+[^<>]*?)?\/?)>/y
const FENCE_OPEN_LINE_RE = /^[ \t]*(?:>[ \t]*)*(?:(?:[-+*]|\d+[.)])[ \t]+)?[ \t]*(`{3,}|~{3,})([^\n]*)$/
const FENCE_CLOSE_LINE_RE = /^[ \t]*(?:>[ \t]*)*(`{3,}|~{3,})[ \t]*\r?$/
const DISPLAY_MATH_FENCE_LINE_RE = /^[ \t]*(?:>[ \t]*)*(?:(?:[-+*]|\d+[.)])[ \t]+)?[ \t]*\$\$[ \t]*\r?$/
const GLOB_PREFIX_PUNCT = '([{"\'`'
const GLOB_SUFFIX_PUNCT = ')]}"\'`,.;:!?'

interface DoubleStarClassification {
  cmLeftFlanking: boolean
  cmRightFlanking: boolean
  validCloser: boolean
  validOpener: boolean
}

interface DoubleStarToken {
  cmLeftFlanking: boolean
  index: number
}

interface StrongReplacement {
  index: number
  tag: '<strong>' | '</strong>'
}

function prevCodePointChar(line: string, index: number): string {
  if (index <= 0) {
    return ''
  }

  const low = line.charCodeAt(index - 1)

  if (low >= 0xdc00 && low <= 0xdfff && index >= 2) {
    const high = line.charCodeAt(index - 2)

    if (high >= 0xd800 && high <= 0xdbff) {
      return line.slice(index - 2, index)
    }
  }

  return line[index - 1]
}

function nextCodePointChar(line: string, index: number): string {
  if (index >= line.length) {
    return ''
  }

  const high = line.charCodeAt(index)

  if (high >= 0xd800 && high <= 0xdbff && index + 1 < line.length) {
    const low = line.charCodeAt(index + 1)

    if (low >= 0xdc00 && low <= 0xdfff) {
      return line.slice(index, index + 2)
    }
  }

  return line[index]
}

function isGlobDoubleStar(line: string, index: number, prev: string, next: string, hasOpenToken: boolean): boolean {
  // `src/**/index.ts`: flanked by slashes on both sides.
  if (prev === '/' && next === '/') {
    return true
  }

  // `**/*`, `**/*.ts`: recursive wildcard prefix.
  if (
    next === '/' &&
    line[index + 3] === '*' &&
    (prev === '' || UNICODE_WHITESPACE_RE.test(prev) || GLOB_PREFIX_PUNCT.includes(prev))
  ) {
    return true
  }

  // Trailing `src/**` when no strong span is currently open (so bolded
  // directory paths such as `**src/foo/**` still close cleanly).
  if (
    !hasOpenToken &&
    prev === '/' &&
    (next === '' || UNICODE_WHITESPACE_RE.test(next) || GLOB_SUFFIX_PUNCT.includes(next))
  ) {
    return true
  }

  return false
}

function findClosingBacktickRun(line: string, start: number, ticks: number): number {
  let cursor = start

  while (cursor < line.length) {
    if (line[cursor] !== '`') {
      cursor += 1
      continue
    }

    let run = 1

    while (cursor + run < line.length && line[cursor + run] === '`') {
      run += 1
    }

    if (run === ticks) {
      return cursor + run
    }

    cursor += run
  }

  return -1
}

function findClosingMathOnLine(line: string, start: number): number {
  if (line[start + 1] === '$') {
    for (let cursor = start + 2; cursor + 1 < line.length; cursor += 1) {
      if (line[cursor] === '\\') {
        cursor += 1
        continue
      }

      if (line[cursor] === '$' && line[cursor + 1] === '$') {
        return cursor + 2
      }
    }

    return -1
  }

  for (let cursor = start + 1; cursor < line.length; cursor += 1) {
    if (line[cursor] === '\\') {
      cursor += 1
      continue
    }

    if (line[cursor] === '$' && line[cursor - 1] !== '$' && line[cursor + 1] !== '$' && cursor > start + 1) {
      return cursor + 1
    }
  }

  return -1
}

function buildParenCloseMap(line: string): Map<number, number> {
  const closeMap = new Map<number, number>()
  const stack: number[] = []

  for (let cursor = 0; cursor < line.length; cursor += 1) {
    const ch = line[cursor]

    if (ch === '\\') {
      cursor += 1
      continue
    }

    if (ch === '(') {
      stack.push(cursor)
    } else if (ch === ')' && stack.length > 0) {
      closeMap.set(stack.pop()!, cursor + 1)
    }
  }

  return closeMap
}

function skipProtectedSpan(line: string, index: number, parenCloseMap: Map<number, number> | null): number {
  const ch = line[index]

  if (ch === '\\') {
    return index + 2
  }

  if (ch === '`') {
    let ticks = 1

    while (index + ticks < line.length && line[index + ticks] === '`') {
      ticks += 1
    }

    const closedEnd = findClosingBacktickRun(line, index + ticks, ticks)

    return closedEnd === -1 ? index + ticks : closedEnd
  }

  if (ch === '$') {
    const closedMathEnd = findClosingMathOnLine(line, index)

    return closedMathEnd === -1 ? index + 1 : closedMathEnd
  }

  if (ch === '<') {
    AUTOLINK_OR_HTML_TAG_AT_RE.lastIndex = index
    const tagMatch = AUTOLINK_OR_HTML_TAG_AT_RE.exec(line)

    return tagMatch ? index + tagMatch[0].length : index + 1
  }

  if (ch === ']' && line[index + 1] === '(' && parenCloseMap !== null) {
    const closedDestEnd = parenCloseMap.get(index + 1)

    if (closedDestEnd !== undefined) {
      return closedDestEnd
    }
  }

  return -1
}

function classifyDoubleStar(
  line: string,
  index: number,
  hasOpenToken: boolean
): DoubleStarClassification | null {
  const prev = prevCodePointChar(line, index)
  const next = nextCodePointChar(line, index + 2)

  if (isGlobDoubleStar(line, index, prev, next, hasOpenToken)) {
    return null
  }

  const prevIsSpace = prev === '' || UNICODE_WHITESPACE_RE.test(prev)
  const nextIsSpace = next === '' || UNICODE_WHITESPACE_RE.test(next)
  const prevIsPunct = prev !== '' && UNICODE_PUNCT_OR_SYMBOL_RE.test(prev)
  const nextIsPunct = next !== '' && UNICODE_PUNCT_OR_SYMBOL_RE.test(next)

  const canOpen = !nextIsSpace
  const canClose = !prevIsSpace
  const cmLeftFlanking = canOpen && (!nextIsPunct || prevIsSpace || prevIsPunct)
  const cmRightFlanking = canClose && (!prevIsPunct || nextIsSpace || nextIsPunct)
  const touchesCjkOrQuote = CJK_OR_SMART_QUOTE_RE.test(prev) || CJK_OR_SMART_QUOTE_RE.test(next)

  return {
    cmLeftFlanking,
    cmRightFlanking,
    validCloser: cmRightFlanking || (canClose && !cmRightFlanking && touchesCjkOrQuote),
    validOpener: cmLeftFlanking || (canOpen && !cmLeftFlanking && touchesCjkOrQuote)
  }
}

function applyReplacements(line: string, replacements: StrongReplacement[]): string {
  let out = ''
  let cursor = 0

  for (const { index, tag } of replacements) {
    out += line.slice(cursor, index) + tag
    cursor = index + 2
  }

  return out + line.slice(cursor)
}

function normalizeCjkFlankingStrongInLine(line: string): string {
  if (!line.includes('**') || !CJK_OR_SMART_QUOTE_RE.test(line)) {
    return line
  }

  const parenCloseMap = line.includes('](') ? buildParenCloseMap(line) : null
  const replacements: StrongReplacement[] = []
  let openToken: DoubleStarToken | null = null
  let i = 0

  while (i < line.length) {
    const skipped = skipProtectedSpan(line, i, parenCloseMap)

    if (skipped !== -1) {
      i = skipped
      continue
    }

    const ch = line[i]

    if (ch === '|') {
      openToken = null
      i += 1
      continue
    }

    if (ch !== '*') {
      i += 1
      continue
    }

    let stars = 1

    while (i + stars < line.length && line[i + stars] === '*') {
      stars += 1
    }

    if (stars === 2) {
      const token = classifyDoubleStar(line, i, openToken !== null)

      if (token !== null) {
        if (openToken !== null && token.validCloser && i > openToken.index + 2) {
          if (!openToken.cmLeftFlanking || !token.cmRightFlanking) {
            replacements.push({ index: openToken.index, tag: '<strong>' }, { index: i, tag: '</strong>' })
          }

          openToken = null
        } else if (token.validOpener) {
          openToken = { cmLeftFlanking: token.cmLeftFlanking, index: i }
        }
      }
    }

    i += stars
  }

  return replacements.length === 0 ? line : applyReplacements(line, replacements)
}

/**
 * Rewrite non-flanking CJK `**...**` strong spans to `<strong>...</strong>`
 * while leaving fenced code blocks, inline code, math, HTML tags/autolinks,
 * link destinations, path globs, streaming unclosed openers, and valid
 * CommonMark bold spans completely untouched.
 */
export function normalizeCjkFlankingStrong(text: string): string {
  if (!text.includes('**') || !CJK_OR_SMART_QUOTE_RE.test(text)) {
    return text
  }

  if (!text.includes('\n')) {
    return normalizeCjkFlankingStrongInLine(text)
  }

  const lines = text.split('\n')
  let changed = false
  let activeFence: { char: string; length: number } | null = null
  let inDisplayMath = false

  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index]

    if (activeFence !== null) {
      const close = FENCE_CLOSE_LINE_RE.exec(line)

      if (close && close[1][0] === activeFence.char && close[1].length >= activeFence.length) {
        activeFence = null
      }

      continue
    }

    if (!inDisplayMath) {
      const open = FENCE_OPEN_LINE_RE.exec(line)

      if (open && !(open[1][0] === '`' && open[2].includes('`'))) {
        activeFence = { char: open[1][0], length: open[1].length }
        continue
      }
    }

    if (DISPLAY_MATH_FENCE_LINE_RE.test(line)) {
      inDisplayMath = !inDisplayMath
      continue
    }

    if (inDisplayMath) {
      continue
    }

    const rewritten = normalizeCjkFlankingStrongInLine(line)

    if (rewritten !== line) {
      lines[index] = rewritten
      changed = true
    }
  }

  return changed ? lines.join('\n') : text
}
