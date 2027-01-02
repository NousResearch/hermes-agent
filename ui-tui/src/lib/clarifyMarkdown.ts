import { colorize } from '@hermes/ink'

import { FENCE_CLOSE_RE, FENCE_RE } from '../components/markdown.js'

const INDENTED_CODE_RE = /^(?: {4}| {0,3}\t)/
// eslint-disable-next-line no-control-regex -- the model's own escape codes must not style the prompt
const CONTROLS_RE = /[\u0000-\u0008\u000b-\u001f\u007f-\u009f]/g

// The user picks an answer from this text, so only marks that cannot be anything else are formatted.
// `**` must hug a phrase that stands on its own: not a glob (`**/*.log`, `src/**`), a power (`a**2`)
// or keyword arguments (`**kwargs`). A bare URL is matched so that nothing inside it is.
const MARK_RE = new RegExp(
  [
    '(?<!`)`(?!\\s*`)([^`]+)`(?!`)', // 1    code
    '(?<!!)\\[(?!\\s*\\])([^\\[\\]]+)\\]\\(((?:https?:\\/\\/|mailto:)(?:[^\\s()]|\\([^\\s()]*\\))+)\\)', // 2,3  link
    '(?<![\\w*/\\\\.$-])\\*\\*(?![\\s*/.,;:!?)\\]}])((?:`[^`]*`|(?!\\*\\*)[^`])+)(?<![\\s*/(\\[{])\\*\\*(?![\\w*/]|\\.\\w)', // 4    bold
    'https?:\\/\\/[^\\s<`]+'
  ].join('|'),
  'g'
)

const formatLine = (line: string, accent: string): string =>
  line.replace(MARK_RE, (mark: string, code?: string, label?: string, url?: string, bold?: string) => {
    if (code) {
      // Word by word: a wrapped row does not carry a color over from the row above.
      return code.replace(/\S+/g, word => colorize(word, accent, 'foreground'))
    }

    if (label) {
      return label === url ? label : `${formatLine(label, accent)} (${url})`
    }

    return bold ? `\u001b[1m${formatLine(bold, accent)}\u001b[22m` : mark
  })

/** A clarify question or choice with its bold, inline code and links as ANSI text. A link shows its address.
 *  Everything else, code blocks included, stays as the model wrote it. */
export function clarifyMarkdown(source: string, accent: string): string {
  let fence = ''

  return source
    .replace(CONTROLS_RE, '')
    .split('\n')
    .map(line => {
      const indented = !fence && INDENTED_CODE_RE.test(line)
      const mark = indented ? undefined : (fence ? FENCE_CLOSE_RE : FENCE_RE).exec(line)?.[1]
      const code = indented || fence || mark

      if (mark?.startsWith(fence)) {
        fence = fence ? '' : mark
      }

      return code ? line : formatLine(line, accent)
    })
    .join('\n')
}
