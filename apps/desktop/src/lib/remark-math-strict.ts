/**
 * `remark-math` with pandoc's single-dollar inline rule, applied where the
 * parser decides pairing.
 *
 * Stock `remark-math` with `singleDollarTextMath` pairs ANY two `$` on a line,
 * so `$HOME and $PATH`, `$5 per seat, or $ 4 billed yearly` and `5$ and 10$`
 * typeset the prose between them as one equation. The rule pandoc uses for
 * `tex_math_dollars` settles all of them with no knowledge of currencies or
 * shells: a single-dollar span is math only when
 *
 *   - the opening `$` is followed by a non-whitespace character, and
 *   - the closing `$` is preceded by a non-whitespace character and is not
 *     immediately followed by a digit.
 *
 * plus three clauses:
 *
 *   - prefixed currencies (`R$ 12.345`, `US$ 1,200`): a closer written like one,
 *     a letter then `$` then a space and a digit, does not close, so
 *     `R$800 mil, dos quais R$ 9.876` stays text;
 *   - names (`$HOME/bin:$PATH`, `($TSLA) and ($AAPL)`): a `$` with a separator
 *     or an opening mark before it and a name right after it starts that name,
 *     so it does not close (after `-` or `*` only a capitalised name counts:
 *     `$n-$dimensional` is math);
 *   - spaced math (`$ x^2 $`, `$ 3 - 2 $`) stays math when both sides are spaced
 *     and the body holds a math sign or is wordless terms joined by operators,
 *     so `5 $ and 10 $ each` and `5 $ - 10 $` stay text.
 *
 * When the first candidate closer fails, the whole span fails and the opening
 * `$` is literal text; scanning does not try a later closer, so in
 * `$5 and $x$` only `x` is math. `$$…$$` (inline or display) keeps the stock
 * behaviour.
 *
 * Because the rule runs inside micromark's tokenizer, code spans, autolinks,
 * HTML, list items and table cells are already separated by the real parser
 * and the source text is never rewritten.
 *
 * Implementation: run stock `remark-math` (tree building and serialisation
 * unchanged), then swap the `$` text construct it registered for one whose
 * tokenizer is `micromark-extension-math`'s `math-text` (v3) with the rule
 * added. The stock `resolve` and `previous` are reused.
 */

import remarkMath from 'remark-math'
import type { Pluggable } from 'unified'

type Code = number | null
type State = (code: Code) => State | undefined

interface Token {
  type: string
}

interface Effects {
  check(construct: { tokenize: Tokenizer }, ok: State, nok: State): State
  consume(code: Code): void
  enter(type: string): Token
  exit(type: string): Token
}

type Tokenizer = (effects: Effects, ok: State, nok: State) => State

interface Construct {
  [key: string]: unknown
  tokenize: Tokenizer
}

interface MicromarkExtension {
  [key: string]: unknown
  text?: Record<number, Construct>
}

interface ProcessorLike {
  data(): unknown
}

type RemarkMathOptions = Parameters<typeof remarkMath>[0]

const DOLLAR = 36
const SPACE = 32

// micromark reports line endings as -5..-3, tab as -2 and virtual space as -1.
const isLineEnding = (code: Code) => code !== null && code < -2

// Any whitespace counts, not only ASCII: a no-break or thin space beside a `$`
// keeps it literal. End of input counts too (nothing follows the opener).
const isWhitespace = (code: Code) => code === null || code < 0 || /\s/u.test(String.fromCodePoint(code))

const isDigit = (code: Code) => code !== null && code >= 48 && code <= 57

// What can directly follow a `$` that starts a shell variable or a ticker.
const isNameStart = (code: Code) => code !== null && code > 0 && /[A-Za-z_{]/.test(String.fromCodePoint(code))
const isLowerCase = (code: Code) => code !== null && code >= 97 && code <= 122

const codes = (chars: string) => new Set<Code>([...chars].map(char => char.charCodeAt(0)))
const NAME_LEAD_INS = codes('([{/:,;=-*"')
const OPERATOR_LEAD_INS = codes('-*')
const SCRIPT_MARKS = codes('^_\\')
// Body of `$ … $`. An operator that opens it with a space after (`5 $ - 10 $`)
// joins two prices.
const SPACED_MATH_RE =
  /^(?!\s*[-+*/~|−–→≈]\s)(?:.*[\\^_\p{Sm}]|(?!.*\p{L}{2})\s*\S+(?:(?:,|\s+[-*/·])\s+\S+)*\s*$)/su
const APOSTROPHE = 39

/**
 * True when the text just before a `$` leads into a new word: `(`, `/`, `:`,
 * `**`. A superscript or escape (`x^*`, `Cl^-`, `\\{`) is math, and so is an
 * apostrophe that follows a symbol (`f'`).
 */
const leadsIntoName = (code: Code, prior: Code) =>
  code === APOSTROPHE ? isWhitespace(prior) : NAME_LEAD_INS.has(code) && !SCRIPT_MARKS.has(prior)

const isLetter = (code: Code) => code !== null && code > 0 && /\p{L}/u.test(String.fromCodePoint(code))

// Lookahead used only through `effects.check`: one space (any width) and a digit.
const spaceThenDigit: { tokenize: Tokenizer } = {
  tokenize(effects, ok, nok) {
    return function space(code) {
      if (code === null || code < 0 || !isWhitespace(code)) {
        return nok(code)
      }

      effects.enter('mathTextData')
      effects.consume(code)
      effects.exit('mathTextData')

      return (next: Code) => (isDigit(next) ? ok(next) : nok(next))
    }
  }
}

function createTokenizer(single: boolean): Tokenizer {
  return function tokenizeStrictMathText(effects, ok, nok) {
    let sizeOpen = 0
    let size = 0
    let token: Token | undefined
    // Last code consumed inside the span, and its value just before the
    // candidate closing sequence (the "closer preceded by non-space" test).
    let last: Code = null
    let prior: Code = null
    let beforeClose: Code = null
    let nameLeadIn = false
    // `$ x^2 $`: whether the opener was followed by a space, and the body that
    // must read as math then.
    let spaced = false
    let body = ''
    let bodyIsMath = false

    return start

    function consume(code: Code) {
      effects.consume(code)
      prior = last
      last = code
      body += code === null || code < 0 ? ' ' : String.fromCodePoint(code)
    }

    function start(code: Code): State | undefined {
      effects.enter('mathText')
      effects.enter('mathTextSequence')

      return sequenceOpen(code)
    }

    function sequenceOpen(code: Code): State | undefined {
      if (code === DOLLAR) {
        effects.consume(code)
        sizeOpen++

        return sequenceOpen
      }

      if (sizeOpen < 2 && !single) {
        return nok(code)
      }

      if (sizeOpen === 1 && isWhitespace(code)) {
        if (code !== SPACE) {
          return nok(code)
        }

        spaced = true
      }

      effects.exit('mathTextSequence')

      return between(code)
    }

    function between(code: Code): State | undefined {
      if (code === null) {
        return nok(code)
      }

      if (code === DOLLAR) {
        beforeClose = last
        bodyIsMath = spaced && SPACED_MATH_RE.test(body)
        nameLeadIn = leadsIntoName(last, prior)
        token = effects.enter('mathTextSequence')
        size = 0

        return sequenceClose(code)
      }

      if (code === SPACE || isLineEnding(code)) {
        const type = code === SPACE ? 'space' : 'lineEnding'

        effects.enter(type)
        consume(code)
        effects.exit(type)

        return between
      }

      effects.enter('mathTextData')

      return data(code)
    }

    function data(code: Code): State | undefined {
      if (code === null || code === SPACE || code === DOLLAR || isLineEnding(code)) {
        effects.exit('mathTextData')

        return between(code)
      }

      consume(code)

      return data
    }

    function sequenceClose(code: Code): State | undefined {
      if (code === DOLLAR) {
        consume(code)
        size++

        return sequenceClose
      }

      if (size === sizeOpen) {
        if (sizeOpen === 1 && !singleCanClose(code)) {
          return nok(code)
        }

        if (sizeOpen === 1 && (spaced || isLetter(beforeClose))) {
          return effects.check(spaceThenDigit, nok, close)(code)
        }

        return close(code)
      }

      // A run of another length is data, as in the stock construct.
      token!.type = 'mathTextData'

      return data(code)
    }

    function singleCanClose(next: Code): boolean {
      const operatorLeadIn = isLowerCase(next) && OPERATOR_LEAD_INS.has(beforeClose)

      if (isDigit(next) || (nameLeadIn && isNameStart(next) && !operatorLeadIn)) {
        return false
      }

      if (!spaced) {
        return !isWhitespace(beforeClose)
      }

      return beforeClose === SPACE && bodyIsMath
    }

    function close(code: Code): State | undefined {
      effects.exit('mathTextSequence')
      effects.exit('mathText')

      return ok(code)
    }
  }
}

export function remarkMathStrict(this: ProcessorLike, options?: RemarkMathOptions): undefined {
  ;(remarkMath as unknown as (this: ProcessorLike, o?: RemarkMathOptions) => void).call(this, options)

  const extensions = (this.data() as { micromarkExtensions: MicromarkExtension[] }).micromarkExtensions
  const index = extensions.length - 1
  const stock = extensions[index]
  const stockText = stock?.text?.[DOLLAR]

  if (!stockText) {
    return undefined
  }

  extensions[index] = {
    ...stock,
    text: {
      ...stock.text,
      [DOLLAR]: { ...stockText, tokenize: createTokenizer(options?.singleDollarTextMath ?? true) }
    }
  }

  return undefined
}

export const strictMathPluggable = (singleDollarTextMath: boolean): Pluggable => [
  remarkMathStrict,
  { singleDollarTextMath }
]
