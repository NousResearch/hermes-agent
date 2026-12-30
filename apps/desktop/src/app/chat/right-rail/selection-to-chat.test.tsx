// @vitest-environment jsdom
/** ⌘/Ctrl+L on a file: the newest selection is what the chat gets, from the read view and the editor. */
import { EditorView } from '@codemirror/view'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { onComposerInsertRefsRequest, onComposerInsertRequest } from '@/app/chat/composer/focus'
import { handleComposerFocusChord } from '@/app/chat/composer/focus-chord'
import { prunePreviewDrafts } from '@/store/preview-edit'
import { $connection } from '@/store/session'

import { LocalFilePreview, SourceView } from './preview-file'

vi.mock('@/components/chat/shiki-highlighter', () => ({
  LazyShiki: ({ code }: { code: string }) => <pre>{code}</pre>
}))

const CODE = 'one\ntwo\nthree\nfour\nfive\nsix\nseven\neight\nnine\n'

let refs: unknown[] = []
let inserts: string[] = []
let stops: Array<() => void> = []

beforeEach(() => {
  refs = []
  inserts = []
  stops = [
    onComposerInsertRefsRequest(detail => void refs.push(...detail.refs)),
    onComposerInsertRequest(detail => void inserts.push(detail.text))
  ]
  // jsdom ranges have no layout; the editor asks for it on focus.
  Object.defineProperties(Range.prototype, {
    getBoundingClientRect: { configurable: true, value: () => new DOMRect() },
    getClientRects: { configurable: true, value: () => [] }
  })
})

afterEach(() => {
  stops.forEach(stop => stop())
  window.getSelection()?.removeAllRanges()
  cleanup()
  prunePreviewDrafts(new Set())
  $connection.set(null)
  vi.unstubAllGlobals()
})

async function pressComposerChord() {
  fireEvent.keyDown(window.document.activeElement ?? window.document.body, { code: 'KeyL', ctrlKey: true, key: 'l' })
  // The composer bus delivers on the next task.
  await act(async () => new Promise(done => setTimeout(done, 0)))
}

/** Select from (line, column) to (line, column), 1-based lines, in the read view's one code block. */
function selectText(from: [number, number], to: [number, number]) {
  const node = window.document.querySelector('[data-find-row-start] pre')!.firstChild!
  const lines = node.textContent!.split('\n')
  const at = ([line, column]: [number, number]) => lines.slice(0, line - 1).join('\n').length + (line > 1 ? 1 : 0) + column
  act(() => {
    window.getSelection()!.setBaseAndExtent(node, at(from), node, at(to))
    window.document.dispatchEvent(new Event('selectionchange'))
  })
}

it('sends the newer of the clicked line numbers and the selected text', async () => {
  render(<SourceView filePath="/w/ref.py" language="python" text={CODE} />)
  const number = (line: number) => screen.getByText(String(line))
  const highlighted = () => window.document.querySelectorAll('[class*="bg-amber"]').length

  fireEvent.click(number(5))
  fireEvent.click(number(8), { shiftKey: true })
  expect(highlighted()).toBe(4)

  selectText([2, 1], [5, 2])
  expect(highlighted()).toBe(0)
  await pressComposerChord()
  expect(refs.splice(0)).toEqual(['@line:/w/ref.py:2-5'])

  // Ending at column 0 of a line leaves that line out.
  selectText([2, 0], [4, 0])
  await pressComposerChord()
  expect(refs.splice(0)).toEqual(['@line:/w/ref.py:2-3'])

  fireEvent.click(number(7))
  await pressComposerChord()
  expect(refs).toEqual(['@line:/w/ref.py:7'])
})

it('sends a reference to saved editor text and the text itself while it is unsaved', async () => {
  vi.stubGlobal('hermesDesktop', {
    readFileText: async () => ({ binary: false, path: '/w/ref.py', text: CODE, truncated: false })
  })
  window.addEventListener('keydown', handleComposerFocusChord)
  stops.push(() => window.removeEventListener('keydown', handleComposerFocusChord))

  const { container } = render(
    <LocalFilePreview
      reloadKey={0}
      tabId="file:ref"
      target={{ kind: 'file', label: 'ref.py', path: '/w/ref.py', previewKind: 'text', source: '/w/ref.py', url: 'file:///w/ref.py' }}
    />
  )

  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
  const view = EditorView.findFromDOM(container.querySelector('.cm-content')!)!
  const line = (n: number) => view.state.doc.line(n)
  await waitFor(() => expect(view.hasFocus).toBe(true))

  await pressComposerChord()
  expect([refs, inserts]).toEqual([[], []])

  act(() => view.dispatch({ selection: { anchor: line(2).from, head: line(4).from } }))
  await pressComposerChord()
  expect(refs.splice(0)).toEqual(['@line:/w/ref.py:2-3'])

  act(() => view.dispatch({ changes: { from: line(2).from, insert: '```js\n\tx\n' } }))
  act(() => view.dispatch({ selection: { anchor: line(2).from, head: line(4).to } }))
  await pressComposerChord()
  expect(refs).toEqual([])
  expect(inserts).toEqual(['`/w/ref.py:2-4`\n````\n```js\n\tx\ntwo\n````'])
})
