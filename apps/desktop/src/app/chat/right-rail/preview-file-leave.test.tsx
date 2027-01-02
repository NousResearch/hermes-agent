import { EditorView } from '@codemirror/view'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { previewDraft, prunePreviewDrafts } from '@/store/preview-edit'
import { $shellChoice } from '@/store/shell-variant'

import { LocalFilePreview } from './preview-file'

vi.mock('@/components/chat/shiki-highlighter', () => ({
  LazyShiki: ({ code }: { code: string }) => <pre>{code}</pre>
}))

const path = '/workspace/note.txt'
const url = `file://${path}`
const TAB = `file:${url}`
const target = { kind: 'file' as const, label: 'note.txt', path, previewKind: 'text' as const, source: path, url }
let fileChanged = () => undefined as void
let disk = ''
let write: () => Promise<void> = async () => undefined

beforeEach(() => {
  // jsdom has no text layout, and CodeMirror measures on the first frame it gets.
  Object.defineProperty(Range.prototype, 'getClientRects', { configurable: true, value: () => [] })
  disk = 'on disk'
  write = async () => undefined
  vi.stubGlobal('hermesDesktop', {
    readFileText: async () => ({ binary: false, path, text: disk, truncated: false }),
    writeTextFile: async (_file: string, content: string) => {
      await write()
      disk = content

      return { path }
    }
  })
})

afterEach(() => {
  cleanup()
  prunePreviewDrafts(new Set())
  $shellChoice.set(null)
  vi.unstubAllGlobals()
  Reflect.deleteProperty(Range.prototype, 'getClientRects')
})

async function editing(text: string) {
  const { container, rerender } = render(<LocalFilePreview reloadKey={0} tabId={TAB} target={target} />)
  // The pane bumps this when its file watcher fires.
  fileChanged = () => rerender(<LocalFilePreview autoReloadKey={1} reloadKey={0} tabId={TAB} target={target} />)

  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
  const view = EditorView.findFromDOM(container.querySelector<HTMLElement>('.cm-content')!)!
  act(() => view.dispatch({ changes: { from: 0, insert: text }, selection: { anchor: text.length } }))

  return view
}

const escape = (element: Element) => fireEvent.keyDown(element, { key: 'Escape' })
const question = () => screen.findByRole('dialog', { name: en.previewDraft.discardTitle })
const noQuestion = () => waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())

it('asks before Escape or Cancel drops typed text, and keeps the editor unless Discard is chosen', async () => {
  const view = await editing('typed ')

  // A second Escape answers the question with "keep editing", never with "discard".
  escape(view.contentDOM)
  escape(await question())
  await noQuestion()
  expect(view.dom.isConnected).toBe(true)
  expect(view.state.doc.toString()).toBe('typed on disk')
  expect(view.hasFocus).toBe(true)
  expect(view.state.selection.main.head).toBe('typed '.length)

  fireEvent.click(screen.getByRole('button', { name: en.common.cancel }))
  fireEvent.click(within(await question()).getByRole('button', { name: en.previewDraft.discardConfirm }))
  await screen.findByRole('button', { name: 'Edit' })
  expect(disk).toBe('on disk')
  expect(previewDraft(TAB)).toBeUndefined()

  // Nothing typed, nothing to ask.
  cleanup()
  escape((await editing('')).contentDOM)
  expect(screen.queryByRole('dialog')).toBeNull()
})

it.each([true, false])('opens the question on Cancel, where Enter never discards (redesign %s)', async redesign => {
  act(() => $shellChoice.set(redesign))
  const view = await editing('typed ')
  escape(view.contentDOM)
  const cancel = within(await question()).getByRole('button', { name: en.common.cancel })
  await waitFor(() => expect(cancel.matches(':focus')).toBe(true))

  // The dialog's own key handler must leave Enter to the focused button.
  expect(fireEvent.keyDown(cancel, { key: 'Enter' })).toBe(true)
  expect(view.dom.isConnected).toBe(true)
  expect(view.state.doc.toString()).toBe('typed on disk')
})

it('shows the new text after Discard when the file changed behind the question', async () => {
  const view = await editing('typed ')
  escape(view.contentDOM)
  const discard = within(await question()).getByRole('button', { name: en.previewDraft.discardConfirm })
  disk = 'agent wrote'
  await act(async () => fileChanged())
  fireEvent.click(discard)
  expect(await screen.findByText('agent wrote')).toBeTruthy()
})

it.each(['saved', 'failed'])('waits for a running save before Escape leaves (write %s)', async result => {
  let answer = () => undefined as void
  write = () =>
    new Promise((resolve, reject) => (answer = () => (result === 'saved' ? resolve() : reject(new Error('disk full')))))

  const view = await editing('typed ')
  fireEvent.click(screen.getByRole('button', { name: /Save/ }))
  await act(async () => undefined)
  escape(view.contentDOM)
  await act(async () => answer())

  if (result === 'saved') {
    await screen.findByRole('button', { name: 'Edit' })
    expect(disk).toBe('typed on disk')
  } else {
    await screen.findByText(/disk full/)
    expect(view.dom.isConnected).toBe(true)
    expect(view.state.doc.toString()).toBe('typed on disk')
  }

  expect(screen.queryByRole('dialog')).toBeNull()
})
