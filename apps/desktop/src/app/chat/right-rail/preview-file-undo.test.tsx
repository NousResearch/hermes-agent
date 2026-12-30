import { isolateHistory, redo, undo } from '@codemirror/commands'
import { EditorView } from '@codemirror/view'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { previewDraft, prunePreviewDrafts, setPreviewDraft } from '@/store/preview-edit'

import { LocalFilePreview } from './preview-file'

vi.mock('@/components/chat/shiki-highlighter', () => ({
  LazyShiki: ({ code }: { code: string }) => <pre>{code}</pre>
}))

const TAB = 'file:file:///workspace/note.txt'

const target = {
  kind: 'file' as const,
  label: 'note.txt',
  path: '/workspace/note.txt',
  previewKind: 'text' as const,
  source: '/workspace/note.txt',
  url: 'file:///workspace/note.txt'
}

let disk = ''
const rangeDescriptors = Object.getOwnPropertyDescriptors(Range.prototype)

beforeEach(() => {
  vi.stubGlobal('hermesDesktop', {
    readFileText: async () => ({ binary: false, path: target.path, text: disk, truncated: false }),
    writeTextFile: async (_file: string, content: string) => {
      disk = content

      return { path: target.path }
    }
  })
  Object.defineProperties(Range.prototype, {
    getClientRects: { configurable: true, value: () => [] },
    getBoundingClientRect: { configurable: true, value: () => new DOMRect() }
  })
})

afterEach(() => {
  cleanup()
  prunePreviewDrafts(new Set())
  vi.unstubAllGlobals()

  for (const key of ['getClientRects', 'getBoundingClientRect']) {
    if (rangeDescriptors[key]) {
      Object.defineProperty(Range.prototype, key, rangeDescriptors[key])
    } else {
      Reflect.deleteProperty(Range.prototype, key)
    }
  }
})

const show = () => render(<LocalFilePreview reloadKey={0} tabId={TAB} target={target} />)

const editorIn = (container: HTMLElement) => EditorView.findFromDOM(container.querySelector('.cm-content')!)!

/** One undo step, with the caret left after the inserted text. */
function type(editor: EditorView, from: number, insert: string) {
  act(() =>
    editor.dispatch({
      annotations: isolateHistory.of('full'),
      changes: { from, insert },
      selection: { anchor: from + insert.length },
      userEvent: 'input.type'
    })
  )
}

it('undoes edits made before a chat switch, and saves every line ending as it was', async () => {
  // Mixed on purpose: a restored editor that guessed one line ending would rewrite the others.
  const original = 'one\r\ntwo\nthree\r\nfour'
  disk = original
  const first = show()
  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
  type(editorIn(first.container), 0, 'A')
  type(editorIn(first.container), 5, 'x\ny')
  const draft = previewDraft(TAB)!.draft

  // The chat leaves the screen and comes back.
  first.unmount()
  const second = show()
  const editor = editorIn(second.container)
  expect(previewDraft(TAB)!.draft).toBe(draft)
  expect(editor.state.selection.main.head).toBe(8)

  act(() => void undo(editor))
  expect(previewDraft(TAB)!.draft).toBe('Aone\r\ntwo\nthree\r\nfour')
  act(() => void undo(editor))
  // Back at the file's own text: nothing is left to keep.
  expect(previewDraft(TAB)).toBeUndefined()

  act(() => void redo(editor))
  fireEvent.click(screen.getByRole('button', { name: /Save/ }))
  await waitFor(() => expect(disk).toBe(`A${original}`))
})

it('drops the kept editor with its draft, and when the draft is no longer its text', async () => {
  disk = 'on disk'
  const first = show()
  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
  type(editorIn(first.container), 0, 'my ')
  first.unmount()
  expect(previewDraft(TAB)!.editor).toBeTruthy()

  setPreviewDraft(TAB, { ...previewDraft(TAB)!, draft: 'another text' })
  const second = show()
  const editor = editorIn(second.container)
  expect(editor.state.doc.toString()).toBe('another text')
  act(() => void undo(editor))
  expect(editor.state.doc.toString()).toBe('another text')

  fireEvent.click(screen.getByRole('button', { name: /Cancel/ }))
  fireEvent.click(await screen.findByRole('button', { name: en.previewDraft.discardConfirm }))
  await waitFor(() => expect(previewDraft(TAB)).toBeUndefined())
})
