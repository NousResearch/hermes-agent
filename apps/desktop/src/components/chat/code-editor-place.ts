import { EditorView } from '@codemirror/view'

/** A line, and how far its top edge sits below the top edge of the view (negative: partly scrolled out). */
export interface LinePlace {
  line: number
  top: number
}

/** Opens a fresh editor with `line` at the height it had in the read view and the caret on the first line shown whole. */
export function openEditorAt(view: EditorView, { line, top }: LinePlace): void {
  const { doc } = view.state
  const clamped = (n: number) => doc.line(Math.min(n, doc.lines)).from
  const pos = clamped(line)

  view.dispatch({
    effects: EditorView.scrollIntoView(pos, { y: 'start' }),
    selection: { anchor: clamped(top < -1 ? line + 1 : line) }
  })
  // Asking for coordinates lays the editor out now. Before that, line heights are guesses.
  view.coordsAtPos(pos)
  view.scrollDOM.scrollTop = view.lineBlockAt(pos).top - top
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
