import { EditorSelection } from '@codemirror/state'
import { EditorView } from '@codemirror/view'

/** A line, and how far its top edge sits below the top edge of the view (negative: partly scrolled out). */
export interface LinePlace {
  line: number
  top: number
}

/** Opens a fresh editor with `line` at the height it had in the read view and the caret on the first row shown whole. */
export function openEditorAt(view: EditorView, { line, top }: LinePlace): void {
  const { doc } = view.state
  const pos = doc.line(Math.min(line, doc.lines)).from

  view.dispatch({ effects: EditorView.scrollIntoView(pos, { y: 'start' }) })

  // Asking for coordinates lays the editor out now. Before that, line heights are guesses, and those of a
  // paragraph taller than the pane settle only once the part being read is on screen.
  for (let pass = 0; pass < 2; pass++) {
    view.coordsAtPos(pos)
    view.scrollDOM.scrollTop = view.lineBlockAt(pos).top - top
    view.requestMeasure()
  }

  view.dispatch({ selection: EditorSelection.cursor(firstWholeRow(view), 1) })
}

/** Start of the first row on screen that is not cut off. A wrapped line has many rows, so this goes by coordinates. */
function firstWholeRow(view: EditorView): number {
  const { top } = view.scrollDOM.getBoundingClientRect()
  const { left } = view.contentDOM.getBoundingClientRect()
  const rowAt = (y: number) => view.posAtCoords({ x: left, y }, false)
  const first = rowAt(top + 1)
  const box = view.coordsAtPos(first, 1)

  return box && box.top < top ? rowAt(box.bottom + view.defaultLineHeight / 2) : first
}

/** The first visible line of the editor inside `host`, and whether `line` is on screen in it. */
export function editorPlaceIn(host: HTMLElement): null | (LinePlace & { shows: (line: number) => boolean }) {
  const view = EditorView.findFromDOM(host)

  if (!view) {
    return null
  }

  const { doc } = view.state
  const { height, top: paneTop } = view.scrollDOM.getBoundingClientRect()
  const edge = paneTop - view.documentTop
  // A pixel further in: a line that ends right at the edge is not on screen.
  const first = view.lineBlockAtHeight(edge + 1)

  return {
    line: doc.lineAt(first.from).number,
    shows: line => {
      const block = view.lineBlockAt(doc.line(Math.min(line, doc.lines)).from)

      return block.bottom > edge && block.top < edge + height
    },
    top: first.top - edge
  }
}
