import { EditorView } from '@codemirror/view'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { LocalFilePreview, MarkdownPreview } from './preview-file'

vi.mock('@/components/chat/shiki-highlighter', () => ({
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

/** jsdom has no layout: rows sit 20px apart and the editor's content moves with its scroller. */
function rect(this: HTMLElement): DOMRect {
  if (this.dataset.sourceLine) {
    const scroller = this.closest('[data-preview-body]')!

    return new DOMRect(0, (Number(this.dataset.sourceLine) - 1) * ROW_PX - scroller.scrollTop, 100, ROW_PX)
  }

  return new DOMRect(0, this.matches('.cm-content') ? -this.closest('.cm-scroller')!.scrollTop : 0, 100, 0)
}

beforeEach(() => {
  const text = Array.from({ length: 1200 }, (_, i) => `value_${i + 1} = ${i + 1}`).join('\n')

  vi.stubGlobal('hermesDesktop', {
    readFileText: async () => ({ binary: false, path: target.path, text, truncated: false })
  })
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(rect)
  vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockReturnValue(ROW_PX)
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

it('marks rendered blocks with their line in the file, unless the math rewrite moved lines', () => {
  const note = ['# Setup', '', 'Intro', 'goes on', '', '```sh', '# Setup', '```', '', '# Setup', '', '- a', '- b'].join('\n')
  const lines = (text: string) => {
    const { container, unmount } = render(<MarkdownPreview text={text} />)
    const marked = [...container.querySelectorAll<HTMLElement>('[data-source-line]')].map(el => Number(el.dataset.sourceLine))
    unmount()

    return marked
  }

  expect(lines(note)).toEqual([1, 3, 6, 10, 12, 13])
  expect(lines(`Sum \\[a\nb\\] here\n\n${note}`)).toEqual([])
})
