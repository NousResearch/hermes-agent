import { invertedEffects } from '@codemirror/commands'
import { type EditorState, type Extension, StateEffect, StateField } from '@codemirror/state'

// CodeMirror drops which line break ended each line and joins the text with "\n". For a file that has
// CRs, keep every line's own break beside the document, so an edit never rewrites lines it did not touch.
export function keepLineEndings(text: string): {
  extension: Extension
  read: (state: EditorState) => string
  /** Added after `extension`: a new editor starts on the breaks `state` has now, not on the file's first ones. */
  resume: (state: EditorState) => Extension
} {
  if (!text.includes('\r')) {
    return { extension: [], read: state => state.doc.toString(), resume: () => [] }
  }

  // Same split as CodeMirror's own, so entry N is the break after line N + 1.
  const original = text.match(/\r\n?|\n/g) ?? []
  const count = (ending: string) => original.filter(value => value === ending).length
  const usual = ['\r\n', '\n', '\r'].reduce((best, ending) => (count(ending) > count(best) ? ending : best))
  const restore = StateEffect.define<readonly string[]>()

  const endings = StateField.define<readonly string[]>({
    create: () => original,
    update(value, tr) {
      if (!tr.docChanged) {
        return value
      }

      // Undo/redo. History lists a group's effects newest first: the last one is the state it returns to.
      const restored = tr.effects.findLast(effect => effect.is(restore))

      if (restored) {
        return restored.value
      }

      const before = tr.startState.doc
      const parts: (readonly string[])[] = []
      let kept = 0

      tr.changes.iterChanges((from, to, _fromB, _toB, inserted) => {
        const first = before.lineAt(from).number - 1
        const last = before.lineAt(to).number - 1

        parts.push(
          value.slice(kept, first),
          Array.from({ length: inserted.lines - 1 }, (_, i) => (first + i < last ? value[first + i] : usual))
        )
        kept = last
      })

      return [...parts, value.slice(kept)].flat()
    }
  })

  return {
    extension: [endings, invertedEffects.of(tr => (tr.docChanged ? [restore.of(tr.startState.field(endings))] : []))],
    read: state => {
      const breaks = state.field(endings)
      let out = ''
      let line = 0

      for (const content of state.doc.iterLines()) {
        out += content + (breaks[line++] ?? '')
      }

      return out
    },
    resume: state => {
      const breaks = state.field(endings)

      return endings.init(() => breaks)
    }
  }
}
