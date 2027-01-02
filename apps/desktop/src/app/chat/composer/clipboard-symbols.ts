/**
 * Word and web pages copy `10<sup>6</sup>` as plain "106", and a μ set in the Symbol font as
 * plain "m" or a private-use character. Only the clipboard's HTML still says what was on screen.
 */

/** Past this the HTML is not parsed: the paste must land without a visible pause. */
const MAX_HTML_CHARS = 1_000_000

const WORTH_PARSING_RE = /<su[bp]\b|vertical-align\s*:\s*su|symbol|wingdings/i

/** Adobe Symbol encoding from unicode.org's symbol.txt; a space means "no character". */
const SYMBOL_20_7E =
  ' !∀#∃%&∋()∗+,−./0123456789:;<=>?≅ΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟΠΘΡΣΤΥςΩΞΨΖ[∴]⊥_‾αβχδεφγηιϕκλμνοπθρστυϖωξψζ{|}∼'

const SYMBOL_A0_FE =
  '€ϒ′≤⁄∞ƒ♣♦♥♠↔←↑→↓°±″≥×∝∂•÷≠≡≈…⏐⎯↵ℵℑℜ℘⊗⊕∅∩∪⊃⊇⊄⊂⊆∈∉∠∇®©™∏√⋅¬∧∨⇔⇐⇑⇒⇓◊⟨®©™∑⎛⎜⎝⎡⎢⎣⎧⎨⎩⎪ ⟩∫⌠⎮⌡⎞⎟⎠⎤⎥⎦⎫⎬⎭'

/** Only what Word inserts by itself: smileys, arrows, list bullets, boxes and check marks. */
const WINGDINGS: Record<string, string> = {
  J: '☺', K: '😐', L: '☹', o: '☐', q: '❑', v: '❖', '§': '▪', '¨': '☐', Ø: '➢',
  ß: '←', à: '→', á: '↑', â: '↓', è: '➔', û: '✗', ü: '✓', ý: '☒', þ: '☑'
}

const RAISED: Record<string, string> = {
  0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹',
  '+': '⁺', '-': '⁻', '−': '⁻', '–': '⁻', '=': '⁼', '(': '⁽', ')': '⁾', i: 'ⁱ', n: 'ⁿ'
}

const LOWERED = '₀₁₂₃₄₅₆₇₈₉'

interface Shift {
  /** Holds another <sup>/<sub>: 10^(2^3) has no flat form. */
  nested: boolean
  raised: boolean
}

interface Context {
  code: boolean
  font: string
  shift: null | Shift
}

interface ShiftRun {
  indexes: number[]
  nested: boolean
  raised: boolean
  shift: Shift
}

/** Word writes a symbol-font character as its byte or as U+F000 plus that byte. */
const symbolByte = (char: string) => (/[\uF020-\uF0FF]/.test(char) ? String.fromCharCode(char.charCodeAt(0) - 0xf000) : char)

function fontSymbol(font: string, char: string): string | undefined {
  const byte = symbolByte(char)

  // A typed µ or × in a Symbol run is meant as itself, not as the ∝ or ⋅ in its slot.
  if (font === 'symbol' && char !== 'µ' && char !== '×') {
    const code = byte.charCodeAt(0)

    return (code < 0x7f ? SYMBOL_20_7E[code - 0x20] : SYMBOL_A0_FE[code - 0xa0])?.trim() || undefined
  }

  return font === 'wingdings' ? WINGDINGS[byte] : undefined
}

function childContext(element: Element, parent: Context): Context {
  const tag = element.localName
  const style = (element as HTMLElement).style as CSSStyleDeclaration | undefined
  const family = style?.fontFamily || (tag === 'font' && element.getAttribute('face')) || ''
  const raised = tag === 'sup' || style?.verticalAlign === 'super'
  let shift = parent.shift

  if (raised || tag === 'sub' || style?.verticalAlign === 'sub') {
    if (shift) {
      shift.nested = true
    } else {
      shift = { nested: false, raised }
    }
  }

  return {
    code: parent.code || /^(?:pre|code|kbd|samp|tt)$/.test(tag),
    font: family ? family.split(',')[0].replace(/["']/g, '').trim().toLowerCase() : parent.font,
    shift
  }
}

/** Rewrites one run of raised or lowered characters, or leaves it. `[3]` is a citation: kept, and
 *  what stands beside it is judged on its own, so `10<sup>6</sup><sup>[3]</sup>` reads 10⁶[3]. */
function applyShift(out: string[], run: ShiftRun) {
  const text = run.indexes.map(index => out[index]).join('')
  const forms = (char: string) => (run.raised ? RAISED[char] : /\d/.test(char) ? LOWERED[Number(char)] : undefined)

  if (run.nested || run.shift.nested || text.length !== run.indexes.length) {
    return
  }

  for (const part of text.matchAll(/\[[^\]]*\]?|[^[]+/g)) {
    const chars = [...part[0]]

    if (/\d/.test(part[0]) && chars.every(forms)) {
      chars.forEach((char, offset) => (out[run.indexes[part.index + offset]] = forms(char)!))
    }
  }
}

/** Walks the HTML's text beside `out` (the plain text, one unit per slot) and writes the restored
 *  characters into it. False as soon as the two are not the same text. */
function restoreInto(out: string[], body: HTMLElement): boolean {
  const plain = [...out]
  const runs: ShiftRun[] = []
  let run: null | ShiftRun = null
  let at = 0

  const readText = (text: string, { code, font, shift }: Context): boolean => {
    // Four letters in a row are prose in a mislabelled font, not a symbol.
    const symbols = !code && !/[a-z]{4}/i.test(text)

    for (const char of text.replace(/\s+/g, '').split('')) {
      const before = at

      while (at < plain.length && !plain[at].trim()) {
        at += 1
      }

      const was = plain[at]
      const symbol = symbols ? fontSymbol(font, char) : undefined

      if (was === undefined || (symbolByte(was) !== symbolByte(char) && was !== symbol)) {
        return false
      }

      out[at] = symbol ?? was

      if (!shift || code) {
        run = null
      } else {
        // Word splits one exponent over several <sup>, so touching ones are one run.
        if (!run || run.raised !== shift.raised || (run.shift !== shift && before !== at)) {
          run = { indexes: [], nested: false, raised: shift.raised, shift }
          runs.push(run)
        }

        run.nested ||= run.shift.nested
        run.shift = shift
        run.indexes.push(at)
      }

      at += 1
    }

    return true
  }

  const walk = (node: Node, context: Context): boolean => {
    for (const child of node.childNodes) {
      if (child.nodeType === Node.TEXT_NODE) {
        if (!readText(child.nodeValue ?? '', context)) {
          return false
        }
      } else if (
        child instanceof Element &&
        !/^(?:style|script|noscript|template|title)$/.test(child.localName) &&
        !walk(child, childContext(child, context))
      ) {
        return false
      }
    }

    return true
  }

  if (!walk(body, { code: false, font: '', shift: null }) || plain.slice(at).join('').trim()) {
    return false
  }

  runs.forEach(each => applyShift(out, each))

  return true
}

/**
 * `plain` with the symbols and exponents its HTML twin still shows. Returned unchanged unless both
 * hold the same characters in the same order; whitespace and code always stay as they are.
 */
export function restoreClipboardSymbols(plain: string, html: string): string {
  if (!plain.trim() || html.length > MAX_HTML_CHARS || !WORTH_PARSING_RE.test(html)) {
    return plain
  }

  // A parsed document is inert: nothing in it loads or runs.
  const out = plain.split('')

  return restoreInto(out, new DOMParser().parseFromString(html, 'text/html').body) ? out.join('') : plain
}
