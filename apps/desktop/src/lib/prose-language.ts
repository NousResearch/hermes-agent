import type { ReactNode } from 'react'

import { visitProse } from './bidi'

const KANA_RE = /[\u3041-\u3096\u30A1-\u30FA\uFF66-\uFF9D]/gu
const HAN_RE = /\p{Script=Han}/gu
const HANGUL_RE = /\p{Script=Hangul}/u
const URL_RE = /https?:\/\/\S+/g

const count = (text: string, re: RegExp): number => text.match(re)?.length ?? 0

/**
 * `'ja'` for a block of Japanese prose, else undefined (inherit), for the `lang` attribute: shared
 * Han characters (直, 骨) are drawn in the shapes of the element's language.
 *
 * Only the block's own prose votes, never its neighbours, code, addresses or reference chips. Kana
 * is the evidence: at least one per three Han characters, on every line that has Han, so a Chinese
 * line beside a Japanese one is left alone. Han without kana can be either language, and Korean may
 * quote both, so those stay with the app's language and the system.
 */
export function proseLanguage(node: ReactNode): 'ja' | undefined {
  let prose = ''

  visitProse(node, text => {
    prose += text.replace(URL_RE, ' ')

    return undefined
  })

  if (HANGUL_RE.test(prose) || !count(prose, KANA_RE)) {
    return undefined
  }

  return prose.split('\n').every(line => count(line, KANA_RE) * 3 >= count(line, HAN_RE)) ? 'ja' : undefined
}
