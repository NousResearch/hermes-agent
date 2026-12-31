import { indentUnit } from '@codemirror/language'
import { EditorSelection, EditorState, type Extension, type Line } from '@codemirror/state'
import { type Command, type KeyBinding, keymap } from '@codemirror/view'

// Enough to see a file's habit; a huge or minified file must not slow Edit down.
const SAMPLE_CHARS = 200_000
const SAMPLE_LINES = 2_000
const SPACES = '  '
const UNITS = [SPACES, '   ', '    ', '        ', '\t']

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
const OPENS_RE = /[{[>:]$|\b(?:begin|do|else|then)$/
const COMMENT_RE = /^\s*(?:#|\/\/|\/\*|\*)/
const TRAILING_COMMENT_RE = /\s+(?:#|\/\/).*$/
const YAML_KEY_RE = /^[ \t]*(?:- +)*/
const YAML_TEXT_BLOCK_RE = /(?:^|\s)[|>][-+\d]*$/

// Comments and one-line strings are matched too, so a quote inside one never starts a docstring.
const PYTHON_TEXT_RE = /#.*|("""|''')(?:\\[^]|[^\\])*?\1|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'/g

/** A docstring's own first line still shows how deep its block is; the example text inside does not count. */
const withoutDocstrings = (text: string) =>
  text.replace(PYTHON_TEXT_RE, (match, triple?: string) => (triple ? '""' : match))

/** The unit most blocks of `text` are indented by, or null when it has none. Only the first line inside a
 *  block tells: wrapped arguments, aligned values and comments are indented by whatever looked right. */
function unitFromText(name: string, text: string): null | string {
  const votes = new Map(UNITS.map(unit => [unit, 0]))
  const python = PYTHON_RE.test(name)
  const yaml = YAML_RE.test(name)
  const opens = python || yaml ? COLON_OPENS_RE : OPENS_RE
  const sample = text.slice(0, SAMPLE_CHARS).replace(/\r\n?/g, '\n')
  let block: null | string = null
  // The key whose `|` or `>` text we are inside, by its indentation: deeper lines are that text.
  let textOf: null | number = null

  for (const line of (python ? withoutDocstrings(sample) : sample).split('\n', SAMPLE_LINES)) {
    const code = COMMENT_RE.test(line) ? '' : line.replace(TRAILING_COMMENT_RE, '').trimEnd()
    const indent = /^[ \t]*/.exec(line)![0]

    if (!code || (textOf !== null && indent.length > textOf)) {
      continue
    }

    if (block !== null && indent.startsWith(block)) {
      const unit = indent.slice(block.length)
      votes.set(unit, (votes.get(unit) ?? 0) + 1)
    }

    // In `- key:` the key itself is what its block is indented from.
    const from = yaml ? YAML_KEY_RE.exec(code)![0].replace(/-/g, ' ') : indent
    const bare = /^[ \t]*(?:- +)+[|>]/.test(code)
    textOf = yaml && YAML_TEXT_BLOCK_RE.test(code) ? (bare ? code.lastIndexOf('- ') : from.length) : null
    block = opens.test(code) ? from : null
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

const leadOf = (text: string) => /^[ \t]*/.exec(text)![0]

/** In a tab-indented file a line that starts with spaces means it: to make it is not a recipe, and Python
 *  refuses a block that mixes the two. A line without indentation goes by its neighbours. */
function meansSpaces(state: EditorState, line: Line): boolean {
  if (line.text.startsWith(' ')) {
    return true
  }

  if (line.text.startsWith('\t')) {
    return false
  }

  for (const step of [-1, 1]) {
    for (let at = line.number + step; at >= 1 && at <= state.doc.lines; at += step) {
      const { text } = state.doc.line(at)

      if (text.trim()) {
        if (leadOf(text)) {
          return text.startsWith(' ')
        }

        break
      }
    }
  }

  return false
}

/** Indent or outdent lines that mean spaces in spaces. The package's commands would rewrite them with a tab. */
const shiftSpaces =
  (more: boolean): Command =>
  view => {
    const { state } = view

    if (state.readOnly) {
      return false
    }

    const lines = new Map<number, Line>()

    for (const { empty, from, to } of state.selection.ranges) {
      for (let at = from; at <= to;) {
        const line = state.doc.lineAt(at)

        // A selection that ends at a line's start does not include that line.
        if (empty || to > line.from) {
          lines.set(line.from, line)
        }

        at = line.to + 1
      }
    }

    const all = [...lines.values()]

    if (!all.some(line => meansSpaces(state, line))) {
      return false
    }

    const changes = all.map(line => {
      const unit = meansSpaces(state, line) ? SPACES : '\t'

      if (more) {
        return { from: line.from, insert: unit }
      }

      const lead = leadOf(line.text)

      return { from: line.from, to: line.from + (lead.startsWith(unit) ? unit.length : lead.startsWith(' ') ? 1 : 0) }
    })

    const set = state.changes(changes)

    const selection = EditorSelection.create(
      state.selection.ranges.map(({ anchor, head }) =>
        EditorSelection.range(set.mapPos(anchor, 1), set.mapPos(head, 1))
      ),
      state.selection.mainIndex
    )

    view.dispatch(state.update({ changes: set, selection, userEvent: more ? 'input.indent' : 'delete.dedent' }))

    return true
  }

/** Enter on a line that means spaces repeats them; elsewhere the language decides. */
const newlineAfterSpaces: Command = view => {
  const { state } = view

  return state.doc.lineAt(state.selection.main.from).text.startsWith(' ') && newlineKeepingIndent(view)
}

const indentKeys = (name: string): KeyBinding[] => {
  const enter = MAKEFILE_RE.test(name) ? newlineKeepingIndent : newlineAfterSpaces

  return [
    { key: 'Enter', run: enter, shift: enter },
    { key: 'Tab', run: shiftSpaces(true), shift: shiftSpaces(false) },
    { key: 'Mod-]', run: shiftSpaces(true) },
    { key: 'Mod-[', run: shiftSpaces(false) }
  ]
}

/** Tab, Shift+Tab, Mod-] and Enter all indent by the file's own unit. */
export function fileIndentation(filePath: string, text: string): Extension {
  const unit = indentUnitFor(filePath, text)

  return [
    indentUnit.of(unit),
    // The read view draws tabs 2 wide (styles.css, `pre`), so Edit does not shift the text.
    EditorState.tabSize.of(2),
    unit === '\t' ? keymap.of(indentKeys(baseName(filePath))) : []
  ]
}
