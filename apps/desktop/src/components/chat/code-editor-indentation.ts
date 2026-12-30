import { indentUnit } from '@codemirror/language'
import { EditorSelection, EditorState, type Extension } from '@codemirror/state'
import { type Command, keymap } from '@codemirror/view'

// Enough to see a file's habit; a huge or minified file must not slow Edit down.
const SAMPLE_CHARS = 200_000
const SAMPLE_LINES = 2_000
const UNITS = ['  ', '   ', '    ', '        ', '\t']

const MAKEFILE_RE = /(?:^(?:gnu|bsd)?makefile(?:\.(?:am|in|inc|common|local))?|\.mk|\.mak)$/i
const YAML_RE = /\.ya?ml$/i
const PYTHON_RE = /\.py[iw]?$/i
// Indentation there is layout, not nesting.
const PROSE_RE = /\.(?:mdx?|markdown|rst|txt)$/i

const DEFAULT_UNITS: readonly (readonly [RegExp, string])[] = [
  [/\.go$|^go\.(?:mod|work)$/i, '\t'],
  [PYTHON_RE, '    ']
]

const baseName = (filePath: string) => filePath.split(/[\\/]/).pop() ?? ''

const COLON_OPENS_RE = /:$/
const OPENS_RE = /[{[(>:]$|\b(?:begin|do|else|then)$/
const TRAILING_COMMENT_RE = /\s+(?:#|\/\/).*$/

/** Example code in docstrings and YAML text blocks has its own indentation. */
function withoutQuotedText(name: string, text: string): string {
  if (PYTHON_RE.test(name)) {
    return text.replace(/("""|''')[^]*?\1/g, '')
  }

  // `key: |` or `- >-`, with every following line that is blank or deeper than the key.
  return YAML_RE.test(name) ? text.replace(/^( *)(.*[|>][-+\d]*)[ \t]*\n(?:(?:\1 +.*|[ \t]*)(?:\n|$))+/gm, '$1$2\n') : text
}

/** The unit most blocks of `text` are indented by, or null when it has none. Only the first line inside a
 *  block tells: wrapped arguments, aligned values and comments are indented by whatever looked right. */
function unitFromText(name: string, text: string): null | string {
  const votes = new Map(UNITS.map(unit => [unit, 0]))
  const opens = PYTHON_RE.test(name) || YAML_RE.test(name) ? COLON_OPENS_RE : OPENS_RE
  const sample = text.slice(0, SAMPLE_CHARS).replace(/\r\n?/g, '\n')
  let block: null | string = null

  for (const line of withoutQuotedText(name, sample).split('\n', SAMPLE_LINES)) {
    const code = line.trimEnd()

    if (!code) {
      continue
    }

    const indent = /^[ \t]*/.exec(code)![0]

    if (block !== null && indent.startsWith(block)) {
      const unit = indent.slice(block.length)
      votes.set(unit, (votes.get(unit) ?? 0) + 1)
    }

    // In `- key:` the key itself is what its block is indented from.
    const from = YAML_RE.test(name) ? /^[ \t]*(?:- +)*/.exec(code)![0].replace(/-/g, ' ') : indent
    block = opens.test(code) || opens.test(code.replace(TRAILING_COMMENT_RE, '')) ? from : null
  }

  const best = UNITS.reduce((a, b) => (votes.get(b)! > votes.get(a)! ? b : a))

  return votes.get(best) ? best : null
}

/** One level of indentation for this file: what its own blocks use, else what its kind of file uses. */
export function indentUnitFor(filePath: string, text: string): string {
  const name = baseName(filePath)

  // make accepts nothing but a tab before a recipe, however many other lines are aligned with spaces.
  if (MAKEFILE_RE.test(name)) {
    return '\t'
  }

  const found = PROSE_RE.test(name) ? null : unitFromText(name, text)

  // YAML forbids tabs, so a stray one there is a mistake, not a habit.
  if (found && !(found === '\t' && YAML_RE.test(name))) {
    return found
  }

  return DEFAULT_UNITS.find(([pattern]) => pattern.test(name))?.[1] ?? '  '
}

/** Enter that repeats the indentation above character for character. Spaces and a tab mean different things
 *  to make, and CodeMirror's own Enter would rebuild an `ifeq` body's two spaces as a tab. */
const newlineKeepingIndent: Command = ({ dispatch, state }) => {
  if (state.readOnly) {
    return false
  }

  const changes = state.changeByRange(({ from, to }) => {
    const line = state.doc.lineAt(from)
    const before = line.text.slice(0, from - line.from)
    const indent = /^[ \t]*/.exec(before)![0]
    const blank = indent === before
    const after = state.doc.lineAt(to)
    const gap = blank ? 0 : /^[ \t]*/.exec(after.text.slice(to - after.from))![0].length

    return {
      changes: { from: blank ? line.from : from, insert: state.lineBreak + indent, to: to + gap },
      range: EditorSelection.cursor((blank ? line.from : from) + 1 + indent.length)
    }
  })

  dispatch(state.update(changes, { scrollIntoView: true, userEvent: 'input' }))

  return true
}

/** Tab, Shift+Tab, Mod-] and Enter all indent by the file's own unit. */
export function fileIndentation(filePath: string, text: string): Extension {
  return [
    indentUnit.of(indentUnitFor(filePath, text)),
    // The read view draws tabs 2 wide (styles.css, `pre`), so Edit does not shift the text.
    EditorState.tabSize.of(2),
    MAKEFILE_RE.test(baseName(filePath))
      ? keymap.of([{ key: 'Enter', run: newlineKeepingIndent, shift: newlineKeepingIndent }])
      : []
  ]
}