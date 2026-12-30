import { indentUnit } from '@codemirror/language'
import { EditorSelection, EditorState, type Extension } from '@codemirror/state'
import { type Command, keymap } from '@codemirror/view'

// Enough to see a file's habit; a huge or minified file must not slow Edit down.
const SAMPLE_CHARS = 200_000
const SAMPLE_LINES = 2_000
const SPACE_UNITS = [2, 3, 4, 8]

const MAKEFILE_RE = /(?:^(?:gnu|bsd)?makefile(?:\.(?:am|in|inc|common|local))?|\.mk|\.mak)$/i
const YAML_RE = /\.ya?ml$/i

const DEFAULT_UNITS: readonly (readonly [RegExp, string])[] = [
  [/\.go$|^go\.(?:mod|work)$/i, '\t'],
  [/\.py[iw]?$/i, '    ']
]

const baseName = (filePath: string) => filePath.split(/[\\/]/).pop() ?? ''

/** The body of a block comment (` * text`) sits one space past the code, so its width says nothing. */
const isCommentContinuation = (indent: string, line: string) => indent.length % 2 === 1 && line[indent.length] === '*'

/** The unit most indented lines of `text` step by, or null when none of them tell. */
function unitFromText(text: string): null | string {
  const steps = new Map(SPACE_UNITS.map(unit => [unit, 0]))
  let previous = 0
  let spaced = 0
  let tabbed = 0

  for (const line of text.slice(0, SAMPLE_CHARS).split(/\r\n?|\n/, SAMPLE_LINES)) {
    const indent = /^[ \t]*/.exec(line)![0]

    if (indent.length === line.length || isCommentContinuation(indent, line)) {
      continue
    }

    if (indent.startsWith('\t')) {
      tabbed += 1

      continue
    }

    spaced += indent.length > 1 ? 1 : 0

    // Only steps inwards: one step back out can close several levels at once.
    const step = indent.length - previous

    if (steps.has(step)) {
      steps.set(step, steps.get(step)! + 1)
    }

    previous = indent.length
  }

  if (tabbed > spaced) {
    return '\t'
  }

  const best = SPACE_UNITS.reduce((a, b) => (steps.get(b)! > steps.get(a)! ? b : a))

  return spaced > tabbed && steps.get(best) ? ' '.repeat(best) : null
}

/** One level of indentation for this file: what its own lines use, else what its kind of file uses. */
export function indentUnitFor(filePath: string, text: string): string {
  const name = baseName(filePath)

  // make accepts nothing but a tab before a recipe, however many other lines are aligned with spaces.
  if (MAKEFILE_RE.test(name)) {
    return '\t'
  }

  const found = unitFromText(text)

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