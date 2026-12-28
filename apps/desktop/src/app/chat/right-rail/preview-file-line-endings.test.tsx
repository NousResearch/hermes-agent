import { undo } from '@codemirror/commands'
import { EditorView } from '@codemirror/view'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { HermesApiRequest, HermesConnection } from '@/global'
import { $connection } from '@/store/session'

import { LocalFilePreview } from './preview-file'

vi.mock('@/components/chat/shiki-highlighter', () => ({
  LazyShiki: ({ code }: { code: string }) => <pre>{code}</pre>
}))

// jsdom has no text layout, and CodeMirror measures on the first frame it gets.
beforeEach(() => {
  Object.defineProperty(Range.prototype, 'getClientRects', { configurable: true, value: () => [] })
})

afterEach(() => {
  cleanup()
  $connection.set(null)
  vi.unstubAllGlobals()
  Reflect.deleteProperty(Range.prototype, 'getClientRects')
})

const at = (view: EditorView, text: string) => view.state.doc.toString().indexOf(text)

const type = (view: EditorView, from: number, insert: string, to = from) =>
  view.dispatch({ changes: { from, insert, to } })

it.each<[string, string, (view: EditorView) => void, string]>([
  ['CRLF, one character', 'a\r\nb\r\nc\r\n', view => type(view, 1, 'X'), 'aX\r\nb\r\nc\r\n'],
  ['CRLF, a new line', 'a\r\nb\r\n', view => type(view, 1, '\nnew'), 'a\r\nnew\r\nb\r\n'],
  ['LF', 'a\nb\n', view => type(view, 1, 'X\nY'), 'aX\nY\nb\n'],
  [
    'mixed, edits around untouched lines and an undone delete',
    'a\r\nb\nc\r\nd\re\r\nf',
    view => {
      type(view, at(view, 'a'), '', at(view, 'd'))
      undo(view)
      type(view, at(view, 'e'), 'new\n')
      type(view, at(view, 'b'), '', at(view, 'c'))
    },
    'a\r\nc\r\nd\rnew\r\ne\r\nf'
  ]
])('saves only the edit and keeps every other line ending: %s', async (_name, before, edit, after) => {
  const path = '/workspace/notes.txt'
  let disk = before

  vi.stubGlobal('hermesDesktop', {
    gitRoot: async () => null,
    readFileText: async () => ({ binary: false, byteSize: disk.length, path, text: disk, truncated: false }),
    writeTextFile: async (_path: string, content: string) => {
      disk = content

      return { path }
    }
  })

  const { container } = render(
    <LocalFilePreview
      reloadKey={0}
      target={{ kind: 'file', label: 'notes.txt', path, previewKind: 'text', source: path, url: `file://${path}` }}
    />
  )

  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
  const view = EditorView.findFromDOM(container.querySelector<HTMLElement>('.cm-content')!)!
  act(() => edit(view))
  fireEvent.click(screen.getByRole('button', { name: /Save/ }))

  await waitFor(() => expect(disk).not.toBe(before))
  expect(disk).toBe(after)
})

// Desktop and gateway update separately. Windows text mode writes every "\n" as "\r\n".
it.each(['old', 'new'])('keeps CRLF over two saves and an overwrite through the %s Windows gateway', async gateway => {
  const path = 'C:\\work\\notes.txt'
  const textMode = (content: string) => content.replace(/\n/g, '\r\n')
  let disk = 'a\r\nb\r\n'

  $connection.set({ connectionId: 'windows-box', mode: 'remote', profile: 'default' } as HermesConnection)
  vi.stubGlobal('hermesDesktop', {
    api: async (request: HermesApiRequest) => {
      if (request.path.startsWith('/api/fs/read-text?')) {
        return { binary: false, path, text: disk, truncated: false, ...(gateway === 'new' && { exactWrites: true }) }
      }

      if (request.path === '/api/fs/write-text') {
        const { content, exact } = request.body as { content: string; exact?: boolean }
        disk = gateway === 'new' && exact ? content : textMode(content)

        return { ok: true, path }
      }

      return { root: null }
    }
  })

  const { container } = render(
    <LocalFilePreview
      reloadKey={0}
      target={{
        kind: 'file',
        label: 'notes.txt',
        path,
        previewKind: 'text',
        source: path,
        url: 'file:///C:/work/notes.txt'
      }}
    />
  )

  const typeX = async () => {
    fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
    const view = EditorView.findFromDOM(container.querySelector<HTMLElement>('.cm-content')!)!
    act(() => type(view, 1, 'X'))
  }

  for (const after of ['aX\r\nb\r\n', 'aXX\r\nb\r\n']) {
    await typeX()
    fireEvent.click(screen.getByRole('button', { name: /Save/ }))
    await waitFor(() => expect(disk).toBe(after))
  }

  await typeX()
  disk = 'changed elsewhere\r\n'
  fireEvent.click(screen.getByRole('button', { name: /Save/ }))
  fireEvent.click(await screen.findByRole('button', { name: /Overwrite/i }))
  await waitFor(() => expect(disk).toBe('aXXX\r\nb\r\n'))
})
