import { undo } from '@codemirror/commands'
import { EditorView } from '@codemirror/view'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { CodeEditor } from '@/components/chat/code-editor'
import { en } from '@/i18n/en'

import { LocalFilePreview } from './preview-file'

vi.mock('@/components/chat/shiki-highlighter', () => ({
  LazyShiki: ({ code }: { code: string }) => <pre>{code}</pre>
}))

const path = '/workspace/note.txt'
const target = {
  kind: 'file' as const,
  label: 'note.txt',
  path,
  previewKind: 'text' as const,
  source: path,
  url: `file://${path}`
}
let disk = ''
let afterRead: () => Promise<void> = async () => undefined
let beforeWrite: () => Promise<void> = async () => undefined

beforeEach(() => {
  // jsdom has no text layout, and CodeMirror measures on the first frame it gets.
  Object.defineProperty(Range.prototype, 'getClientRects', { configurable: true, value: () => [] })
  disk = 'on disk'
  afterRead = async () => undefined
  beforeWrite = async () => undefined
  vi.stubGlobal('hermesDesktop', {
    readFileText: async () => {
      const text = disk
      await afterRead()

      return { binary: false, path, text, truncated: false }
    },
    writeTextFile: async (_file: string, content: string) => {
      await beforeWrite()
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

async function openEditor() {
  const shown = render(<LocalFilePreview reloadKey={0} target={target} />)
  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
  const view = EditorView.findFromDOM(shown.container.querySelector<HTMLElement>('.cm-content')!)!

  return {
    chord: (key: string) => fireEvent.keyDown(view.contentDOM, { ctrlKey: true, key }),
    // The pane bumps this when its file watcher fires.
    fileChanged: (count: number) =>
      shown.rerender(<LocalFilePreview autoReloadKey={count} reloadKey={0} target={target} />),
    type: (insert: string) => {
      const at = view.state.selection.main.head
      act(() =>
        view.dispatch({ changes: { from: at, insert }, selection: { anchor: at + insert.length }, userEvent: 'input' })
      )
    },
    view
  }
}

const saveButton = () => screen.getByRole<HTMLButtonElement>('button', { name: en.common.save })
const saved = (text: string) => waitFor(() => expect([disk, saveButton().disabled]).toEqual([text, true]))

it('saves on Ctrl+S without leaving the editor, and Ctrl+Enter saves and leaves', async () => {
  const { chord, type, view } = await openEditor()
  type('A')
  chord('s')
  await saved('Aon disk')
  expect(view.dom.isConnected).toBe(true)
  expect(view.state.selection.main.head).toBe(1)
  expect(screen.getByRole('button', { name: en.common.done })).toBeTruthy()

  // Undo reaches back past the save, and that text can be saved again.
  act(() => void undo(view))
  expect(view.state.doc.toString()).toBe('on disk')
  expect(screen.getByRole('button', { name: en.common.cancel })).toBeTruthy()
  chord('s')
  await saved('on disk')

  // Overwrite finishes the save the notice stopped, so it stays as well.
  type('B')
  disk = 'agent wrote'
  chord('s')
  fireEvent.click(await screen.findByRole('button', { name: en.preview.overwrite }))
  await saved('Bon disk')
  expect(view.dom.isConnected).toBe(true)

  type('C')
  chord('Enter')
  await screen.findByRole('button', { name: 'Edit' })
  expect(disk).toBe('BCon disk')
})

it('saves on Ctrl+Enter in a framed editor instead of inserting a blank line', () => {
  const onSave = vi.fn()
  const { container } = render(
    <CodeEditor filePath="SOUL.md" framed initialValue="text" onChange={vi.fn()} onSave={onSave} />
  )
  const view = EditorView.findFromDOM(container.querySelector<HTMLElement>('.cm-content')!)!
  fireEvent.keyDown(view.contentDOM, { ctrlKey: true, key: 'Enter' })
  expect(onSave).toHaveBeenCalledOnce()
  expect(view.state.doc.toString()).toBe('text')
})

it('does not take its own save for a change by someone else', async () => {
  const { chord, fileChanged, type } = await openEditor()
  type('A')
  chord('s')
  await saved('Aon disk')

  // The watcher answers the first save with the text of that save, after a second one has landed.
  let answer = () => undefined as void
  afterRead = () => new Promise(resolve => (answer = resolve))
  fileChanged(1)
  afterRead = async () => undefined
  type('B')
  chord('s')
  await saved('ABon disk')
  await act(async () => answer())
  expect(screen.queryByRole('alert')).toBeNull()

  disk = 'agent wrote'
  fileChanged(2)
  expect(await screen.findByRole('alert')).toBeTruthy()
})

it('runs a save asked for while another is still writing', async () => {
  const { chord, type } = await openEditor()
  let land: (() => void) | null = null
  beforeWrite = () => new Promise(resolve => (land = resolve))

  const writing = () => waitFor(() => expect(land).not.toBeNull())

  const finish = () => {
    const done = land!
    land = null
    done()
  }

  type('A')
  chord('s')
  await writing()
  type('B')
  chord('s')
  finish()
  await writing()
  finish()
  await saved('ABon disk')

  type('C')
  chord('s')
  await writing()
  chord('Enter')
  finish()
  await writing()
  finish()
  await screen.findByRole('button', { name: 'Edit' })
  expect(disk).toBe('ABCon disk')
})

it('keeps a save pressed just as a queued one starts from taking our own text for a change', async () => {
  const { chord, type, view } = await openEditor()
  let land = () => undefined as void
  beforeWrite = () => new Promise(resolve => (land = resolve))
  type('A')
  chord('s')
  await waitFor(() => expect(disk).toBe('on disk'))
  await act(async () => undefined)
  type('B')
  chord('s')

  // The queued save has started, and nothing has rendered since.
  let reads = 0
  afterRead = async () => {
    if (++reads === 1) {
      view.contentDOM.dispatchEvent(
        new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ctrlKey: true, key: 's' })
      )
    }
  }
  beforeWrite = async () => undefined
  land()

  await waitFor(() => expect(reads).toBeGreaterThan(1))
  await saved('ABon disk')
  expect(screen.queryByRole('alert')).toBeNull()
})
