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
 * plus one clause for prefixed currencies (`R$ 12.345`, `US$ 1,200`): a closer
 * written like one, an uppercase code letter then `$` then a space and a
 * digit, does not close, so `R$800 mil, dos quais R$ 9.876` stays text. A
 * lowercase variable — `Repeat $x$ 2 times` — still closes, because a math
 * body is not a currency code.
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
    let beforeClose: Code = null

    return start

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
        return nok(code)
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
        token = effects.enter('mathTextSequence')
        size = 0

        return sequenceClose(code)
      }

      if (code === SPACE || isLineEnding(code)) {
        const type = code === SPACE ? 'space' : 'lineEnding'

        effects.enter(type)
        effects.consume(code)
        effects.exit(type)
        last = code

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

      effects.consume(code)
      last = code

      return data
    }

    function sequenceClose(code: Code): State | undefined {
      if (code === DOLLAR) {
        effects.consume(code)
        last = code
        size++

        return sequenceClose
      }

      if (size === sizeOpen) {
        if (sizeOpen === 1 && (isWhitespace(beforeClose) || isDigit(code))) {
          return nok(code)
        }

        // Currency prefixes are uppercase codes (`R$`, `US$`, `AU$`); a
        // lowercase letter is the end of a formula (`$x$ 2 times`).
        if (sizeOpen === 1 && beforeClose !== null && beforeClose >= 65 && beforeClose <= 90) {
          return effects.check(spaceThenDigit, nok, close)(code)
        }

        return close(code)
      }

      // A run of another length is data, as in the stock construct.
      token!.type = 'mathTextData'

      return data(code)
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
