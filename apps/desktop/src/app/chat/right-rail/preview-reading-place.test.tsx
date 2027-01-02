import { EditorView } from '@codemirror/view'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { LocalFilePreview, MarkdownPreview } from './preview-file'

vi.mock('@/components/chat/shiki-highlighter', () => ({
  exceedsHighlightBudget: () => true,
  LazyShiki: ({ code }: { code: string }) => <pre>{code}</pre>,
  ViewportShiki: ({ code }: { code: string }) => <span>{code}</span>
}))

const target = {
  kind: 'file' as const,
  label: 'long.py',
  path: '/workspace/long.py',
  previewKind: 'text' as const,
  source: '/workspace/long.py',
  url: 'file:///workspace/long.py'
}

const ROW_PX = 20
// What CodeMirror assumes where it cannot measure.
const EDITOR_ROW_PX = 14
// Characters on one row, where long lines wrap.
const COLUMNS = 50

/** jsdom has no layout: rows sit 20px apart and the editor's content moves with its scroller. */
function rect(this: HTMLElement): DOMRect {
  if (this.dataset.sourceLine) {
    const scroller = this.closest('[data-find-virtual]')!
    const row = Number(this.dataset.findRow ?? Number(this.dataset.sourceLine) - 1)

    return new DOMRect(0, row * ROW_PX - scroller.scrollTop, 100, ROW_PX)
  }

  if (this.matches('.cm-line')) {
    return new DOMRect(0, 0, 100, EDITOR_ROW_PX * Math.max(1, Math.ceil(this.textContent.length / COLUMNS)))
  }

  return new DOMRect(0, this.matches('.cm-content') ? -this.closest('.cm-scroller')!.scrollTop : 0, 100, 0)
}

const rowsOf = (text: string) => Array.from({ length: 1200 }, (_, i) => `${text}_${i + 1} = ${i + 1}`)
let file = ''

beforeEach(() => {
  file = rowsOf('value').join('\n')

  vi.stubGlobal('hermesDesktop', {
    readFileText: async () => ({ binary: false, path: target.path, text: file, truncated: false })
  })
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(rect)
  vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockImplementation(function (this: HTMLElement) {
    return this.dataset.sourceLine ? ROW_PX * Math.ceil((this.textContent.length || 1) / COLUMNS) : ROW_PX
  })
  // The editor's rows, on top of the line heights it estimates by itself.
  vi.spyOn(EditorView.prototype, 'posAtCoords').mockImplementation(function (this: EditorView, { y }: { y: number }) {
    const block = this.lineBlockAtHeight(y - this.documentTop)

    return Math.min(
      block.to,
      block.from + Math.floor((y - this.documentTop - block.top) / this.defaultLineHeight) * COLUMNS
    )
  })
  vi.spyOn(EditorView.prototype, 'coordsAtPos').mockImplementation(function (this: EditorView, pos) {
    const block = this.lineBlockAt(pos)
    const top = this.documentTop + block.top + Math.floor((pos - block.from) / COLUMNS) * this.defaultLineHeight

    return { bottom: top + this.defaultLineHeight, left: 0, right: 0, top }
  })
  Object.assign(Range.prototype, { getBoundingClientRect: () => new DOMRect(), getClientRects: () => [] })
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  Reflect.deleteProperty(Range.prototype, 'getBoundingClientRect')
  Reflect.deleteProperty(Range.prototype, 'getClientRects')
})

it('opens the editor on the line being read, and closes it on the line left in the editor', async () => {
  const { container } = render(<LocalFilePreview reloadKey={0} tabId="tab" target={target} />)
  const edit = await screen.findByRole('button', { name: 'Edit' })
  const readView = () => container.querySelector<HTMLElement>('[data-preview-body]')!

  // Line 401 is half scrolled out.
  readView().scrollTop = 400 * ROW_PX + 10
  fireEvent.scroll(readView())
  await waitFor(() => expect(readView().textContent).toContain('value_401 '))
  fireEvent.click(edit)

  const editor = EditorView.findFromDOM(container.querySelector('.cm-content')!)!
  const lineTop = (line: number) => editor.lineBlockAt(editor.state.doc.line(line).from).top
  expect(editor.scrollDOM.scrollTop).toBe(lineTop(401) + 10)
  // Typing starts on the first line shown whole.
  expect(editor.state.doc.lineAt(editor.state.selection.main.head).number).toBe(402)

  editor.scrollDOM.scrollTop = lineTop(900)
  await act(async () => void fireEvent.click(screen.getByRole('button', { name: /Cancel/ })))
  expect(readView().scrollTop).toBe(899 * ROW_PX)
})

it('keeps the place inside a paragraph taller than the pane, with the caret on its first visible row', async () => {
  file = 'word '.repeat(2000)
  const note = { ...target, label: 'note.txt', path: '/workspace/note.txt', url: 'file:///workspace/note.txt' }
  const { container } = render(<LocalFilePreview reloadKey={0} tabId="tab" target={note} />)
  const edit = await screen.findByRole('button', { name: 'Edit' })
  const readView = () => container.querySelector<HTMLElement>('[data-preview-body]')!

  readView().scrollTop = 610
  fireEvent.click(edit)

  const editor = EditorView.findFromDOM(container.querySelector('.cm-content')!)!
  expect(editor.scrollDOM.scrollTop).toBe(610)
  expect(editor.state.selection.main.head).toBe(Math.ceil(610 / editor.defaultLineHeight) * COLUMNS)

  await act(async () => void fireEvent.click(screen.getByRole('button', { name: /Cancel/ })))
  expect(readView().scrollTop).toBe(610)
})

it('returns to the line in a diff whose removed rows fill more than the mounted window', async () => {
  const removed = rowsOf('gone')
  const kept = file.split('\n')
  Object.assign(window.hermesDesktop!, {
    git: {
      fileDiff: async () =>
        [
          `@@ -100,${removed.length + 2} +100,2 @@`,
          ` ${kept[99]}`,
          ...removed.map(row => `-${row}`),
          ` ${kept[100]}`
        ].join('\n')
    },
    gitRoot: async () => '/workspace'
  })
  const { container } = render(<LocalFilePreview reloadKey={0} tabId="tab" target={target} />)
  const diff = () => container.querySelector<HTMLElement>('[data-find-virtual]')!
  await screen.findByRole('button', { name: /^diff$/i })

  // Line 701, below the 1,200 removed rows.
  const place = (700 + removed.length) * ROW_PX
  diff().scrollTop = place
  fireEvent.scroll(diff())
  await waitFor(() => expect(diff().textContent).toContain('value_701 '))
  fireEvent.click(screen.getByRole('button', { name: 'Edit' }))
  await act(async () => void fireEvent.click(screen.getByRole('button', { name: /Cancel/ })))

  expect(diff().scrollTop).toBe(place)
})

it('marks rendered blocks with their line in the file, unless the math rewrite moved lines', () => {
  const note = ['# Setup', '', 'Intro', 'goes on', '', '```sh', '# Setup', '```', '', '# Setup', '', '- a', '- b'].join(
    '\n'
  )
  const lines = (text: string) => {
    const { container, unmount } = render(<MarkdownPreview text={text} />)
    const marked = [...container.querySelectorAll<HTMLElement>('[data-source-line]')].map(el =>
      Number(el.dataset.sourceLine)
    )
    unmount()

    return marked
  }

  expect(lines(note)).toEqual([1, 3, 6, 10, 12, 13])
  expect(lines(`Sum \\[a\nb\\] here\n\n${note}`)).toEqual([])
})
