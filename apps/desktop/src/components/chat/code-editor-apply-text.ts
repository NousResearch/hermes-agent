import { isolateHistory } from '@codemirror/commands'
import { EditorSelection, type StateEffect } from '@codemirror/state'
import type { EditorView } from '@codemirror/view'

import { lineChanges } from '@/lib/merge-text'

/** Turn the document from `current` into `next` as one undoable edit of only the lines that differ, so the
 *  caret and the scroll position stay on the text they were on. */
export function applyText(view: EditorView, current: string, next: string, effects: StateEffect<unknown>[]): void {
  const { doc, selection } = view.state
  const lineStart = (index: number) => (index < doc.lines ? doc.line(index + 1).from : doc.length)

  const changes = view.state.changes(
    (lineChanges(current, next) ?? [{ from: 0, lines: [next], to: doc.lines }]).map(({ from, lines, to }) => ({
      from: lineStart(from),
      insert: view.state.toText(lines.join('')),
      to: lineStart(to)
    }))
  )

  // Lines added right above the caret's line push it down; text added after the caret does not.
  const moved = (pos: number) => changes.mapPos(pos, doc.lineAt(pos).from === pos ? 1 : -1)
  const scroll = view.scrollSnapshot().map(changes)

  view.dispatch({
    annotations: isolateHistory.of('full'),
    changes,
    effects: scroll ? [...effects, scroll] : effects,
    selection: EditorSelection.create(
      selection.ranges.map(range => EditorSelection.range(moved(range.anchor), moved(range.head))),
      selection.mainIndex
    )
  })
}
