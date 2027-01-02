import { redo, undo } from '@codemirror/commands'
import { EditorView } from '@codemirror/view'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { LocalFilePreview } from './preview-file'

vi.mock('@/components/chat/shiki-highlighter', () => ({
  LazyShiki: ({ code }: { code: string }) => <pre>{code}</pre>
}))

const path = '/workspace/app.py'
const target = {
  kind: 'file' as const,
  label: 'app.py',
  path,
  previewKind: 'text' as const,
  source: path,
  url: `file://${path}`
}
let disk: null | string = ''

// jsdom has no text layout, and CodeMirror measures on the first frame it gets.
beforeEach(() => {
  Object.defineProperty(Range.prototype, 'getClientRects', { configurable: true, value: () => [] })
  vi.stubGlobal('hermesDesktop', {
    gitRoot: async () => null,
    readFileText: async () =>
      disk === null
        ? { error: 'not-found', message: 'File not found', ok: false }
        : {
            binary: disk.includes('\0'),
            byteSize: new TextEncoder().encode(disk).length,
            path,
            text: disk,
            truncated: false
          },
    writeTextFile: async (_path: string, content: string) => {
      disk = content

      return { path }
    }
  })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  Reflect.deleteProperty(Range.prototype, 'getClientRects')
})

/** Open the file, type at its end, then let another program write `after` to it. */
async function editWhileDiskChanges(before: string, after: null | string) {
  disk = before
  const view = render(<LocalFilePreview reloadKey={0} target={target} />)
  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
  const editor = EditorView.findFromDOM(view.container.querySelector('.cm-content')!)!
  const end = editor.state.doc.length
  act(() => editor.dispatch({ changes: { from: end, insert: 'mine' }, selection: { anchor: end + 2 } }))
  disk = after
  await act(async () => view.rerender(<LocalFilePreview autoReloadKey={1} reloadKey={0} target={target} />))

  return editor
}

const button = (name: RegExp) => screen.findByRole('button', { name })

it.each([
  ['LF', '\n'],
  ['CRLF', '\r\n']
])('puts the agent’s change into the open edit, undoable, and saves both (%s)', async (_name, br) => {
  const before = ['a', 'b', 'c', ''].join(br)
  // The agent's own line ends in a bare \n: the merge keeps the bytes it wrote.
  const editor = await editWhileDiskChanges(before, `import os\n${before}`)

  fireEvent.click(await button(/Keep both/))
  await waitFor(() => expect(editor.state.doc.toString()).toBe('import os\na\nb\nc\nmine'))
  expect(screen.queryByRole('alert')).toBeNull()
  expect(disk).toBe(`import os\n${before}`)
  expect(editor.state.sliceDoc(editor.state.selection.main.head)).toBe('ne')

  act(() => void undo(editor))
  expect(editor.state.doc.toString()).toBe('a\nb\nc\nmine')

  // Saving now would drop the agent's change, so it asks again.
  fireEvent.click(await button(/Save/))
  await button(/Keep both/)
  expect(disk).toBe(`import os\n${before}`)
  act(() => void redo(editor))

  fireEvent.click(await button(/Save/))
  await waitFor(() => expect(disk).toBe(`import os\n${before}mine`))
})

it('offers only the two old choices once the changes touch, also when that happens after the notice', async () => {
  const editor = await editWhileDiskChanges('a\nb\nc\n', 'T\nb\nc\n')
  const keep = await button(/Keep both/)
  disk = 'a\nb\nc\ntheirs'
  fireEvent.click(keep)

  await waitFor(() => expect(screen.queryByRole('button', { name: /Keep both/ })).toBeNull())
  expect(await button(/Overwrite/)).toBeTruthy()
  expect(editor.state.doc.toString()).toBe('a\nb\nc\nmine')
})

it('settles the question when the other program wrote exactly the same text', async () => {
  const editor = await editWhileDiskChanges('a\nb\n', 'a\nb\nmine')
  fireEvent.click(await button(/Keep both/))
  await waitFor(() => expect(screen.queryByRole('alert')).toBeNull())

  act(() => editor.dispatch({ changes: { from: 0, insert: 'more ' } }))
  fireEvent.click(await button(/Save/))
  await waitFor(() => expect(disk).toBe('more a\nb\nmine'))
})

it.each([
  ['deleted', null],
  ['binary', 'T\0\nb\nc\n'],
  ['not UTF-8', 'T\uFFFD\nb\nc\n'],
  ['given its first CRLF', 'T\r\nb\nc\n']
])('never offers to keep both for a file that is now %s', async (_name, after) => {
  await editWhileDiskChanges('a\nb\nc\n', after)

  if (after?.includes('\uFFFD')) {
    // One replaced byte: the size on disk is not the size of the text.
    vi.stubGlobal('hermesDesktop', { readFileText: async () => ({ byteSize: 7, path, text: after }) })
  }

  fireEvent.click(await button(/Save/))
  expect(await button(/Overwrite/)).toBeTruthy()
  await waitFor(() => expect(screen.queryByRole('button', { name: /Keep both/ })).toBeNull())
})
