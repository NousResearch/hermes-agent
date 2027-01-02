import { EditorView } from '@codemirror/view'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { HermesApiRequest, HermesConnection } from '@/global'
import { $connection } from '@/store/session'

import { LocalFilePreview } from './preview-file'

vi.mock('@/components/chat/shiki-highlighter', () => ({
  LazyShiki: ({ code }: { code: string }) => <pre>{code}</pre>
}))

const path = 'C:\\work\\notes.txt'
let disk = ''
let gateway = 'new'
let answerWrite: (() => void) | null = null
let holdWrites = false

beforeEach(() => {
  // jsdom has no text layout, and CodeMirror measures on the first frame it gets.
  Object.defineProperty(Range.prototype, 'getClientRects', { configurable: true, value: () => [] })
  disk = 'a\r\nb\r\n'
  gateway = 'new'
  answerWrite = null
  holdWrites = false
  $connection.set({ connectionId: 'windows-box', mode: 'remote', profile: 'default' } as HermesConnection)
  vi.stubGlobal('hermesDesktop', {
    api: async (request: HermesApiRequest) => {
      if (request.path.startsWith('/api/fs/read-text?')) {
        return { binary: false, path, text: disk, truncated: false, ...(gateway === 'new' && { exactWrites: true }) }
      }

      if (request.path === '/api/fs/write-text') {
        const { content, exact } = request.body as { content: string; exact?: boolean }
        disk = gateway === 'new' && exact ? content : content.replace(/\n/g, '\r\n')

        if (holdWrites) {
          await new Promise<void>(resolve => (answerWrite = resolve))
        }

        return { ok: true, path }
      }

      return { root: null }
    }
  })
})

afterEach(() => {
  cleanup()
  $connection.set(null)
  vi.unstubAllGlobals()
  Reflect.deleteProperty(Range.prototype, 'getClientRects')
})

const show = () =>
  render(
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
  ).container

const openEditor = (container: HTMLElement) =>
  EditorView.findFromDOM(container.querySelector<HTMLElement>('.cm-content')!)!

const typeX = (view: EditorView) => view.dispatch({ changes: { from: 1, insert: 'X' } })
const save = () => void fireEvent.click(screen.getByRole('button', { name: /Save/ }))

const ways: [string, (view: EditorView) => Promise<void> | void][] = [
  ['the button', save],
  ['Ctrl+Enter', view => void fireEvent.keyDown(view.contentDOM, { ctrlKey: true, key: 'Enter' })],
  [
    'Overwrite',
    async () => {
      disk = 'changed elsewhere\r\n'
      save()
      fireEvent.click(await screen.findByRole('button', { name: /Overwrite/i }))
    }
  ]
]

it.each(ways.flatMap(([name, how]) => ['old', 'new'].map(age => [name, age, how] as const)))(
  'opens Edit on the saved text however soon it is pressed after %s (%s gateway)',
  async (_name, age, how) => {
    gateway = age
    const container = show()
    fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
    const view = openEditor(container)
    act(() => typeX(view))

    // Presses Edit in the very step that puts it on screen, before anything else can run.
    const pressed = new Promise<void>(resolve => {
      const observer = new MutationObserver(() => {
        const edit = [...container.querySelectorAll('button')].find(button => button.textContent === 'Edit')

        if (edit) {
          observer.disconnect()
          edit.click()
          resolve()
        }
      })

      observer.observe(container, { childList: true, subtree: true })
    })

    await how(view)
    await pressed
    await waitFor(() => expect(container.querySelector('.cm-content')).not.toBeNull())
    act(() => typeX(openEditor(container)))
    save()
    await waitFor(() => expect(disk).toBe('aXX\r\nb\r\n'))
  }
)

it('never closes over a letter the editor still accepted', async () => {
  holdWrites = true
  const container = show()
  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
  const view = openEditor(container)
  act(() => typeX(view))
  save()
  await waitFor(() => expect(answerWrite).not.toBeNull())
  answerWrite!()

  // Runs the rest of the save, but no scheduled render: a key press can come in right here.
  for (let step = 0; step < 100; step++) {
    await Promise.resolve()
  }

  const accepted = view.dom.isConnected

  if (accepted) {
    typeX(view)
  }

  await screen.findByRole('button', { name: accepted ? /Save/ : 'Edit' })
  expect(container.querySelector('.cm-content') !== null).toBe(accepted)
})

it('shows the saved text after Cancel drops what was typed during the save', async () => {
  holdWrites = true
  const container = show()
  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
  const view = openEditor(container)
  act(() => typeX(view))
  save()
  await waitFor(() => expect(answerWrite).not.toBeNull())
  act(() => typeX(view))
  answerWrite!()
  await waitFor(() => expect(screen.getByRole<HTMLButtonElement>('button', { name: /Save/ }).disabled).toBe(false))
  fireEvent.click(screen.getByRole('button', { name: /Cancel/ }))
  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
  expect(openEditor(container).state.doc.line(1).text).toBe('aX')
})

it('offers no Edit after Cancel until the running save has answered, then opens the saved text', async () => {
  holdWrites = true
  const container = show()
  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
  act(() => typeX(openEditor(container)))
  save()
  await waitFor(() => expect(answerWrite).not.toBeNull())
  fireEvent.click(screen.getByRole('button', { name: /Cancel/ }))
  expect(screen.queryByRole('button', { name: 'Edit' })).toBeNull()
  answerWrite!()
  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
  expect(openEditor(container).state.doc.line(1).text).toBe('aX')

  holdWrites = false
  act(() => typeX(openEditor(container)))
  save()
  await waitFor(() => expect(disk).toBe('aXX\r\nb\r\n'))
})

it('writes what was typed when the pane reloads while the save still checks the file', async () => {
  let answerCheck: (() => void) | null = null
  const { api } = window.hermesDesktop!
  const target = {
    kind: 'file' as const,
    label: 'notes.txt',
    path,
    previewKind: 'text' as const,
    source: path,
    url: 'file:///C:/work/notes.txt'
  }
  const { container, rerender } = render(<LocalFilePreview reloadKey={0} target={target} />)
  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
  act(() => typeX(openEditor(container)))
  window.hermesDesktop!.api = (async (request: HermesApiRequest) => {
    if (request.path.startsWith('/api/fs/read-text?') && !answerCheck) {
      await new Promise<void>(resolve => (answerCheck = resolve))
    }

    return api(request)
  }) as typeof api
  save()
  await waitFor(() => expect(answerCheck).not.toBeNull())
  rerender(<LocalFilePreview reloadKey={1} target={target} />)
  answerCheck!()
  await waitFor(() => expect(disk).toBe('aX\r\nb\r\n'))
  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
  expect(openEditor(container).state.doc.line(1).text).toBe('aX')
})
