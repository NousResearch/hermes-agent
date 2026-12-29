// Prose dollar signs: which `$` opens inline math and which is currency, as
// remark-math will pair them, and the escapes that keep currency literal.
// Split from markdown-preprocess.ts, which applies them to prose segments.

/** An inline code span (global: for `split` / `matchAll`). The dollar escapes
 *  never write inside one. */
export const INLINE_CODE_SPLIT_RE = /(`[^`\n]+`)/g

function isEscapedAt(text: string, index: number): boolean {
  let slashCount = 0

  for (let cursor = index - 1; cursor >= 0 && text[cursor] === '\\'; cursor -= 1) {
    slashCount += 1
  }

  return slashCount % 2 === 1
}

// Inline code renders verbatim, so a `\$` inserted inside a span shows as a
// literal backslash (`$260.02` read `\$260.02`). The dollar escapes still
// read the whole line, because the math parser pairs `$` across code spans,
// but they never write inside one.
function insideInlineCode(text: string): (index: number) => boolean {
  const spans = [...text.matchAll(INLINE_CODE_SPLIT_RE)].map(m => [m.index, m.index + m[0].length] as const)

  return index => spans.some(([start, end]) => index > start && index < end)
}

/**
 * True when the `$` at `index` opens a currency amount rather than math.
 *
 * Two shapes, and the second is why this helper exists. The US shape `$5`
 * hugs its digits, so "followed by a digit" identifies it. Most of the rest
 * of the world writes a currency PREFIX plus a space — `R$ 12.345` (BRL),
 * `US$ 1,200`, `AU$ 40`. Treating only the hugging shape as currency left
 * `R$ 12.345 … R$ 98.765` with two bare dollars on one line, so remark-math
 * (`singleDollarTextMath: true`) paired them and painted the whole sentence
 * between two prices as an equation.
 *
 * The spaced shape additionally requires a letter immediately before the `$`
 * — that prefix is what makes it a currency symbol. A bare `$ 5` keeps its
 * old behavior, so spaced inline math like `$ x^2 $` is untouched.
 */
function isCurrencyOpenerAt(text: string, index: number): boolean {
  if (text[index] !== '$' || isEscapedAt(text, index) || text[index - 1] === '$' || text[index + 1] === '$') {
    return false
  }

  if (/\d/u.test(text[index + 1] || '')) {
    return true
  }

  return /^[ \u00a0]\d/u.test(text.slice(index + 1, index + 3)) && /^[A-Za-z]$/u.test(text[index - 1] || '')
}

function findClosingSingleDollar(text: string, openingIndex: number): number {
  for (let cursor = openingIndex + 1; cursor < text.length && text[cursor] !== '\n'; cursor += 1) {
    if (text[cursor] !== '$' || isEscapedAt(text, cursor)) {
      continue
    }

    // A `$$` run belongs to display math, not to this inline candidate.
    if (text[cursor - 1] === '$' || text[cursor + 1] === '$') {
      continue
    }

    return cursor
  }

  return -1
}

function isLikelyNumericInlineMath(body: string, followingCharacter: string): boolean {
  const value = body.trim()

  if (!/^\d/u.test(value)) {
    return false
  }

  // Currency ranges and prose fragments can sit between two price openers,
  // e.g. `$5-$10` or `$5, then $10`. They are not balanced math spans.
  if (/[+\-*/=<>^_,;:(]$/u.test(value)) {
    return false
  }

  if (/https?:\/\//iu.test(value)) {
    return false
  }

  // A dollar immediately followed by a letter/number is more likely the next
  // opener in prose such as `$5 and $10` or `$5 and $x$`. Preserve it only
  // when the candidate body itself carries an unambiguous math signal.
  if (/^\p{N}/u.test(followingCharacter)) {
    return false
  }

  if (/^[\p{L}\\]/u.test(followingCharacter)) {
    return /\\[A-Za-z]+|[+*/=<>^_{}]/u.test(value)
  }

  return true
}

function opensCompleteInlineMath(text: string, openingIndex: number): boolean {
  const closingIndex = findClosingSingleDollar(text, openingIndex)

  if (closingIndex === -1) {
    return false
  }

  const body = text.slice(openingIndex + 1, closingIndex)

  return /^[\p{L}\p{N}\\{([|+\-=_^]/u.test(body)
}

/**
 * Escape price openers without corrupting balanced numeric inline math.
 *
 * The upstream helper deliberately treats every `$` followed by a digit as
 * currency. That turns `$4\in A$` into `\$4\in A$`; remark-math then pairs
 * the orphan closing dollar with a later formula and renders the intervening
 * prose as math. We retain the price behavior for `$5 and $10` and `$5-$10`,
 * but preserve balanced, same-line numeric math spans.
 */
export function escapeCurrencyDollarsPreservingMath(text: string): string {
  let out = ''
  let copiedThrough = 0

  const inCode = insideInlineCode(text)

  for (let cursor = 0; cursor < text.length; cursor += 1) {
    if (!isCurrencyOpenerAt(text, cursor) || inCode(cursor)) {
      continue
    }

    const closingIndex = findClosingSingleDollar(text, cursor)

    if (
      closingIndex !== -1 &&
      // A second amount on the same line is the NEXT opener, never this
      // span's closer: `R$ 12.345 … R$ 98.765` is two prices, not one
      // equation wrapping the prose between them.
      !isCurrencyOpenerAt(text, closingIndex) &&
      !opensCompleteInlineMath(text, closingIndex) &&
      isLikelyNumericInlineMath(text.slice(cursor + 1, closingIndex), text[closingIndex + 1] || '')
    ) {
      cursor = closingIndex

      continue
    }

    out += `${text.slice(copiedThrough, cursor)}\\$`
    copiedThrough = cursor + 1
  }

  return out + text.slice(copiedThrough)
}

// East Asian script and punctuation ranges: CJK Symbols/Punctuation, Hiragana,
// Katakana, Han (incl. Extension A and compatibility ideographs), Hangul, and
// the fullwidth/halfwidth forms. Fullwidth punctuation (（） ， ：) is
// near-universal in CJK prose and is included so a `$foo（bar）$`-shaped span
// with no Han glyph in its body still classifies as prose.
const CJK_RE = /[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af\uff00-\uffef]/u

/**
 * Escape the opening `$` of any same-line single-dollar span whose body
 * contains East Asian script or punctuation, so remark-math reads it as a
 * literal dollar instead of pairing it with the later `$` and typesetting the
 * intervening prose as one KaTeX inline formula (#103546).
 *
 * A bare `$identifier` in CJK prose (written twice in one sentence) is the
 * classic false positive of `singleDollarTextMath: true`: the whole sentence
 * renders through KaTeX — CJK glyphs in a serif fallback face at 1.21em, and
 * copy-out yields per-character math-italic codepoints, not the source text.
 * CJK prose sets no inter-word spaces and rarely writes `$…$` math around
 * non-Latin text, so a CJK body is prose with near certainty.
 *
 * Escaping only the OPENING `$` is enough: the closing `$` loses its partner
 * and renders literally. Real math is untouched — its body carries no CJK —
 * and `$$` display runs are skipped by the same `$$`-run guard the currency
 * escape uses. A non-CJK span is consumed through its closer: otherwise that
 * closer is scanned as the next opener, and CJK prose between two formulas
 * makes the escape land on the first equation's real closing `$`. The one
 * accepted tradeoff: genuine inline math whose body names a CJK variable
 * (`$x = 变量$`) renders as literal prose. Losing one equation is far cheaper
 * than corrupting a sentence's copy-out.
 */
export function escapeCjkProseDollars(text: string): string {
  let out = ''
  let copiedThrough = 0
  const inCode = insideInlineCode(text)

  for (let cursor = 0; cursor < text.length; cursor += 1) {
    if (text[cursor] !== '$' || text[cursor - 1] === '$' || isEscapedAt(text, cursor) || inCode(cursor)) {
      continue
    }

    const closingIndex = findClosingSingleDollar(text, cursor)

    if (closingIndex === -1) {
      continue
    }

    const body = text.slice(cursor + 1, closingIndex)

    if (!CJK_RE.test(body)) {
      cursor = closingIndex

      continue
    }

    out += `${text.slice(copiedThrough, cursor)}\\$`
    copiedThrough = cursor + 1
  }

  return out + text.slice(copiedThrough)
}
