import { historyField } from '@codemirror/commands'
import type { EditorSelection, Extension } from '@codemirror/state'
import type { EditorView } from '@codemirror/view'

import type { keepLineEndings } from './code-editor-line-endings'

type LineEndings = ReturnType<typeof keepLineEndings>

/** What an unmounted editor needs to carry on where it was. */
export interface ParkedEditor {
  /** Undo history and line endings, as extensions that start the next editor on them. */
  fields: Extension
  /** The undo steps refer to this very object, so the next editor has to use it too. */
  lineEndings: LineEndings
  scroll: ReturnType<EditorView['scrollSnapshot']>
  selection: EditorSelection
  /** The text all of this belongs to. */
  text: string
}

// A parked editor keeps undo steps and a copy of the text in memory for as long as the draft lives.
// Past this many characters only the draft's text is kept.
const MAX_PARKED_CHARS = 2_000_000

/** The live history value, not its JSON: JSON drops the line endings that undo has to bring back. */
export function parkEditor(view: EditorView, lineEndings: LineEndings): null | ParkedEditor {
  const { state } = view

  if (state.doc.length > MAX_PARKED_CHARS) {
    return null
  }

  const undoSteps = state.field(historyField)

  return {
    fields: [historyField.init(() => undoSteps), lineEndings.resume(state)],
    lineEndings,
    scroll: view.scrollSnapshot(),
    selection: state.selection,
    text: lineEndings.read(state)
  }
}
