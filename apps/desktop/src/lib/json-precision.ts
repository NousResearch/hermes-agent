/** Tool results keep the numbers the tool wrote. JSON.parse reads every number as a double, so a
 *  64-bit chat id comes back as a different id, 1e-400 as 0 and 1e999 as Infinity. */

type SourceReviver = (key: string, value: unknown, context?: { source?: string }) => unknown

// The only numbers a double can change: 16+ digits, a long exponent, or -0. Reading each number's own
// text needs a slower parse, so other results skip it.
const MAY_CHANGE = /\d[\d.]{15}|[eE][+-]?\d{3}|-0/

/** A number's sign, digits and scale, so 1.0 equals 1 and 1e3 equals 1000. */
function decimal(text: string): string {
  const [, sign, whole, fraction = '', exponent = '0'] = /^(-?)(\d+)(?:\.(\d+))?(?:e([+-]?\d+))?$/i.exec(text) ?? []
  const digits = `${whole}${fraction}`.replace(/^0+/, '')
  const significant = digits.replace(/0+$/, '')
  const scale = significant ? Number(exponent) - fraction.length + digits.length - significant.length : 0

  return `${sign}${significant}e${scale}`
}

/** A number a double cannot hold. It prints and serializes as the tool wrote it, and is never text,
 *  so a long id is not taken for a title or an error message. */
export class ExactNumber {
  readonly #source: string

  constructor(source: string) {
    this.#source = source
  }

  toString(): string {
    return this.#source
  }

  toJSON(): unknown {
    const { rawJSON } = JSON as unknown as { rawJSON?: (source: string) => unknown }

    return rawJSON ? rawJSON(this.#source) : this.#source
  }
}

export const isNumeric = (value: unknown): value is ExactNumber | number =>
  typeof value === 'number' || value instanceof ExactNumber

/** `JSON.parse` that keeps each number it would change as an `ExactNumber`. */
export function parseExactJson(text: string): unknown {
  if (!MAY_CHANGE.test(text)) {
    return JSON.parse(text)
  }

  const reviver: SourceReviver = (_key, value, context) =>
    typeof value === 'number' && context?.source && decimal(context.source) !== decimal(String(value))
      ? new ExactNumber(context.source)
      : value

  return JSON.parse(text, reviver)
}

/** Whether `JSON.parse` would change a number in `text`. */
export const losesNumbers = (text: string): boolean =>
  MAY_CHANGE.test(text) && JSON.stringify(parseExactJson(text)) !== JSON.stringify(JSON.parse(text))
