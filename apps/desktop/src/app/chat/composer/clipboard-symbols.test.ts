// @vitest-environment jsdom
import { describe, expect, it } from 'vitest'

import { restoreClipboardSymbols } from './clipboard-symbols'
import { readClipboardText } from './text-utils'

const MU = '\uF06D'

/** What Word writes for Insert > Symbol, and for a bullet of a list. */
const wordSymbol = (char: string) =>
  `<span style='font-family:Symbol;mso-ascii-font-family:Calibri;mso-char-type:symbol;mso-symbol-font-family:Symbol'><span style='mso-char-type:symbol;mso-symbol-font-family:Symbol'>${char}</span></span>`

const wordBullet =
  `<p class=MsoListParagraph style='mso-list:l0 level1 lfo1'><![if !supportLists]><span style='font-family:Symbol;mso-fareast-font-family:Symbol'><span style='mso-list:Ignore'>·<span style='font:7.0pt "Times New Roman"'>&nbsp;&nbsp; </span></span></span><![endif]>Take daily<o:p></o:p></p>`

describe('restoreClipboardSymbols', () => {
  it.each([
    ['exponent', '6.022×1023 per mol', '6.022×10<sup>23</sup> per mol', '6.022×10²³ per mol'],
    ['exponent split over runs, minus in Symbol', '10-6 m', `10<sup>${wordSymbol('-')}</sup><sup>6</sup> m`, '10⁻⁶ m'],
    ['inline style', 'x2', 'x<span style="font-size:0.6em;vertical-align:super">2</span>', 'x²'],
    ['subscript and charge', 'SO42- and H2O', 'SO<sub>4</sub><sup>2-</sup> and H<sub>2</sub>O', 'SO₄²⁻ and H₂O'],
    ['citation beside an exponent', '106[3] cells[12]', '10<sup>6</sup><sup><a>[3]</a></sup> cells<sup>[12]</sup>', '10⁶[3] cells[12]'],
    ['Word letter', '25 mg', `<style>p{}</style><!--[if gte mso 9]><xml>x</xml><![endif]--><p>25 ${wordSymbol('m')}g</p>`, '25 μg'],
    ['Word private use', `25 ${MU}g`, `<p>25 ${wordSymbol('m')}g</p>`, '25 μg'],
    ['symbol already right in the plain text', 'μ 102', `${wordSymbol('m')} 10<sup>2</sup>`, 'μ 10²'],
    ['>= as a Latin-1 byte', '³ 18 years', `${wordSymbol('³')} 18 years`, '≥ 18 years'],
    ['Word list bullet', '·\tTake daily\r\n', wordBullet, '•\tTake daily\r\n'],
    ['Wingdings', 'à done ü', `<font face="Wingdings">à</font> done <span style="font-family:Wingdings">ü</span>`, '→ done ✓']
  ])('restores: %s', (_name, plain, html, expected) => {
    expect(restoreClipboardSymbols(plain, html)).toBe(expected)
  })

  it.each([
    ['ordinal, TM and letters', '1st Acme TM 2nd xa', '1<sup>st</sup> Acme <sup>TM</sup> 2<sup>n</sup><sup>d</sup> x<sub>a</sub>'],
    ['a half-convertible split run', '101.5', '10<sup>1</sup><sup>.5</sup>'],
    ['tower of powers', '1023', '10<sup>2<sup>3</sup></sup>'],
    ['code', 'x2 = m', `<pre><code>x<sup>2</sup> = ${wordSymbol('m')}</code></pre>`],
    ['prose in a mislabelled font', 'Take 2 tablets', '<p style="font-family:Symbol">Take 2 tablets</p>'],
    ['micro sign typed in a Symbol run', '25 µg', '25 <span style="font-family:Symbol">µ</span>g'],
    ['another first font', '5 mg', '5 <span style="font-family:Calibri, Symbol">m</span>g'],
    ['html with more text', '106', '10<sup>6</sup> cells'],
    ['html with less text', '106 cells', '10<sup>6</sup>'],
    ['html with other text', '107', '10<sup>6</sup>'],
    ['html with another order', '610', '10<sup>6</sup>']
  ])('leaves the paste exactly as it was: %s', (_name, plain, html) => {
    expect(restoreClipboardSymbols(plain, html)).toBe(plain)
  })
})

it('a composer paste reads the HTML beside the text, and only when there is some', () => {
  const data: Record<string, string> = { text: '106', 'text/html': '10<sup>6</sup>' }

  const clipboard = (types: string[]) =>
    ({ getData: (type: string) => data[type] ?? '', types }) as unknown as DataTransfer

  expect(readClipboardText(clipboard(['text/plain', 'text/html']))).toBe('10⁶')
  expect(readClipboardText(clipboard(['text/plain']))).toBe('106')
})
