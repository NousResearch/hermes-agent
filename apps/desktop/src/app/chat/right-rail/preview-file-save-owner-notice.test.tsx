import { EditorView } from '@codemirror/view'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { HermesApiRequest, HermesConnection } from '@/global'
import { en } from '@/i18n/en'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $connection } from '@/store/session'

import { LocalFilePreview } from './preview-file'

vi.mock('@/components/chat/shiki-highlighter', () => ({
  LazyShiki: ({ code }: { code: string }) => <pre>{code}</pre>
}))

const path = '/srv/app/service.conf'
let disk = ''
let notKept: string[] | undefined
let answerWrite: (() => void) | null = null
let holdWrites = false

beforeEach(() => {
  // jsdom has no text layout, and CodeMirror measures on the first frame it gets.
  Object.defineProperty(Range.prototype, 'getClientRects', { configurable: true, value: () => [] })
  disk = 'a\nb\n'
  notKept = undefined
  answerWrite = null
  holdWrites = false
  $connection.set({ connectionId: 'box', mode: 'remote', profile: 'default' } as HermesConnection)
  vi.stubGlobal('hermesDesktop', {
    api: async (request: HermesApiRequest) => {
      if (request.path.startsWith('/api/fs/read-text?')) {
        return { binary: false, exactWrites: true, path, text: disk, truncated: false }
      }

      if (request.path === '/api/fs/write-text') {
        disk = (request.body as { content: string }).content

        if (holdWrites) {
          await new Promise<void>(resolve => (answerWrite = resolve))
        }

        return { ok: true, path, ...(notKept && { notKept }) }
      }

      return { root: null }
    }
  })
})

afterEach(() => {
  cleanup()
  clearNotifications()
  $connection.set(null)
  vi.unstubAllGlobals()
  Reflect.deleteProperty(Range.prototype, 'getClientRects')
})

const pressSave = () => void fireEvent.click(screen.getByRole('button', { name: /Save/ }))
const saveAndStay = (view: EditorView) => void fireEvent.keyDown(view.contentDOM, { ctrlKey: true, key: 's' })

const edit = async (save: (view: EditorView) => void = pressSave) => {
  const { container } = render(
    <LocalFilePreview
      reloadKey={0}
      target={{ kind: 'file', label: 'service.conf', path, previewKind: 'text', source: path, url: `file://${path}` }}
    />
  )

  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
  const view = EditorView.findFromDOM(container.querySelector<HTMLElement>('.cm-content')!)!
  act(() => view.dispatch({ changes: { from: 1, insert: 'X' } }))
  save(view)

  return view
}

const notices = () => $notifications.get().map(({ kind, message }) => ({ kind, message }))

it.each([
  [['owner'], en.preview.savedOwnerNotKept(path)],
  [['group'], en.preview.savedGroupNotKept(path)],
  [['owner', 'group'], en.preview.savedOwnerGroupNotKept(path)]
])('says that a save landed without the old %s, and names the file', async (lost, message) => {
  notKept = lost
  await edit()
  await screen.findByRole('button', { name: 'Edit' })
  expect(disk).toBe('aX\nb\n')
  expect(message).toContain(path)
  expect(notices()).toEqual([{ kind: 'warning', message }])
})

it('says nothing about a save that kept owner and group', async () => {
  await edit()
  await screen.findByRole('button', { name: 'Edit' })
  expect(disk).toBe('aX\nb\n')
  expect(notices()).toEqual([])
})

it('still says it when the editor was closed while the save ran', async () => {
  notKept = ['owner']
  holdWrites = true
  await edit()
  await waitFor(() => expect(answerWrite).not.toBeNull())
  cleanup()
  answerWrite!()
  await waitFor(() => expect(notices()).toEqual([{ kind: 'warning', message: en.preview.savedOwnerNotKept(path) }]))
})

it('says it once for saves that keep the editor open', async () => {
  notKept = ['owner']
  const view = await edit(saveAndStay)
  const said = [{ kind: 'warning', message: en.preview.savedOwnerNotKept(path) }]
  await waitFor(() => expect(notices()).toEqual(said))
  await screen.findByRole('button', { name: en.common.done })
  expect(view.dom.isConnected).toBe(true)

  // The file now belongs to the saving account, so the next save keeps its owner.
  notKept = undefined
  act(() => view.dispatch({ changes: { from: 1, insert: 'Y' } }))
  saveAndStay(view)
  await waitFor(() => expect(disk).toBe('aYX\nb\n'))
  await screen.findByRole('button', { name: en.common.done })
  expect(notices()).toEqual(said)
})
