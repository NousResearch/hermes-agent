const ESC = '\x1b'
const BOLD = [`${ESC}[1m`, `${ESC}[22m`] as const
const ITALIC = [`${ESC}[3m`, `${ESC}[23m`] as const

const FENCE_LINE_RE = /^\s*```/

// A code span first: its text is verbatim. `_` marks emphasis only at a word's edge, so `snake_case_names` survive.
const MARK_RE = /`([^`]+)`|\*\*(?=\S)(.+?)(?<=\S)\*\*|(?<![\w`])_(?=[^\s_])(.+?)(?<=[^\s_])_(?![\w`])/g

const wrap = ([on, off]: readonly [string, string], text: string) => on + text + off

const renderMarks = (line: string): string =>
  line.replace(MARK_RE, (_mark, code?: string, bold?: string, italic?: string) =>
    code !== undefined
      ? code
      : bold !== undefined
        ? wrap(BOLD, renderMarks(bold))
        : wrap(ITALIC, renderMarks(italic ?? ''))
  )

/** A messaging handler's reply (`/insights`, `/whoami`, …) as terminal text: the marks chat apps draw become ANSI
 * bold and italic, and a fenced block keeps its lines exactly. */
export const chatMarkupToAnsi = (text: string): string => {
  let fenced = false

  return text
    .split('\n')
    .flatMap(line => {
      if (FENCE_LINE_RE.test(line)) {
        fenced = !fenced

        return []
      }

      return [fenced ? line : renderMarks(line)]
    })
    .join('\n')
}

/** What a slash command printed, ready for the transcript or the pager; undefined when it printed nothing. */
export const slashReplyText = (reply?: { markdown?: boolean; output?: string } | null): string | undefined =>
  reply?.markdown && reply.output ? chatMarkupToAnsi(reply.output) : reply?.output
