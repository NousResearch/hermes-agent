import { EditorView } from '@codemirror/view'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { HermesApiRequest, HermesConnection } from '@/global'
import { $previewTabs, closeRightRail, closeRightRailTab, discardDraftAndCloseTab, openPreview } from '@/store/preview'
import {
  $dirtyPreviewUrls,
  $pendingPreviewDiscards,
  previewDraft,
  prunePreviewDrafts,
  setPreviewDraft
} from '@/store/preview-edit'
import { $connection } from '@/store/session'

import { LocalFilePreview } from './preview-file'

vi.mock('@/components/chat/shiki-highlighter', () => ({
  LazyShiki: ({ code }: { code: string }) => <pre>{code}</pre>
}))

const target = {
  kind: 'file' as const,
  label: 'note.txt',
  path: '/workspace/note.txt',
  previewKind: 'text' as const,
  source: '/workspace/note.txt',
  url: 'file:///workspace/note.txt'
}

// The id openPreview gives this file's tab.
const TAB = `file:${target.url}`

let disk: null | string = 'on disk'
const rangeDescriptors = Object.getOwnPropertyDescriptors(Range.prototype)

beforeEach(() => {
  disk = 'on disk'
  vi.stubGlobal('hermesDesktop', {
    readFileText: async () =>
      disk === null
        ? { error: 'not-found', message: 'File not found', ok: false }
        : { binary: false, path: target.path, text: disk, truncated: false },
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
  closeRightRail()
  $pendingPreviewDiscards.set([])
  prunePreviewDrafts(new Set())
  $connection.set(null)
  vi.unstubAllGlobals()

  for (const key of ['getClientRects', 'getBoundingClientRect']) {
    if (rangeDescriptors[key]) {
      Object.defineProperty(Range.prototype, key, rangeDescriptors[key])
    } else {
      Reflect.deleteProperty(Range.prototype, key)
    }
  }
})

async function typeDraft(container: HTMLElement, text: string) {
  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
  const editor = EditorView.findFromDOM(container.querySelector('.cm-content')!)!
  act(() => editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: text } }))
}

const editorText = (container: HTMLElement) =>
  EditorView.findFromDOM(container.querySelector('.cm-content')!)!.state.doc.toString()

it('keeps an unsaved draft across a disk-change reload and an unmount of the preview body', async () => {
  const first = render(<LocalFilePreview reloadKey={0} tabId={TAB} target={target} />)
  await typeDraft(first.container, 'my unsaved edit')

  // The file watcher fires (an agent wrote the file): the pane bumps its reload keys.
  disk = 'agent rewrote it'
  await act(async () =>
    first.rerender(<LocalFilePreview autoReloadKey={1} reloadKey={1} tabId={TAB} target={target} />)
  )
  expect(editorText(first.container)).toBe('my unsaved edit')

  // Its session leaves the screen (or the zone evicts the tab): body unmounts.
  first.unmount()
  const second = render(<LocalFilePreview reloadKey={1} tabId={TAB} target={target} />)
  expect(editorText(second.container)).toBe('my unsaved edit')

  // The restored draft still knows its baseline: saving over the agent's
  // write raises the conflict instead of clobbering it.
  fireEvent.click(screen.getByRole('button', { name: /Save/ }))
  await screen.findByRole('button', { name: /Overwrite/ })
  expect(disk).toBe('agent rewrote it')
})

it('holds a tab with an unsaved draft open until the discard is confirmed', async () => {
  openPreview(target)
  const tabId = $previewTabs.get()[0].id
  const view = render(<LocalFilePreview reloadKey={0} tabId={TAB} target={target} />)
  await typeDraft(view.container, 'my unsaved edit')
  view.unmount()

  closeRightRailTab(tabId)
  expect($previewTabs.get().map(tab => tab.id)).toEqual([tabId])
  expect($pendingPreviewDiscards.get()).toEqual([tabId])

  discardDraftAndCloseTab(tabId)
  expect($previewTabs.get()).toEqual([])
  expect($dirtyPreviewUrls.get()).toEqual({})
})

it('keeps the draft on its tab when the file is reopened under another url spelling, and per chat', async () => {
  const file = { ...target, path: '/workspace/a+b.txt', source: '/workspace/a+b.txt', url: 'file:///workspace/a+b.txt' }
  openPreview(file, null)
  openPreview({ ...file, url: 'file:///workspace/a%2Bb.txt' }, 'other-chat')
  const [mine, other] = $previewTabs.get().map(tab => tab.id)
  const draft = (text: string) => ({ baseline: 'on disk', draft: text, scope: '' })
  setPreviewDraft(mine, draft('mine'))
  setPreviewDraft(other, draft('theirs'))

  openPreview({ ...file, url: 'file:///workspace/a%2Bb.txt' }, null)
  expect($previewTabs.get().find(tab => tab.id === mine)?.target.url).toBe('file:///workspace/a%2Bb.txt')

  closeRightRailTab(mine)
  expect($pendingPreviewDiscards.get()).toEqual([mine])
  expect(previewDraft(mine)?.draft).toBe('mine')

  // Discard throws away this tab's text for good, and only this tab's.
  discardDraftAndCloseTab(mine)
  expect(previewDraft(mine)).toBeUndefined()
  expect(previewDraft(other)?.draft).toBe('theirs')
})

it('asks before saving a restored draft over a file that is gone', async () => {
  const first = render(<LocalFilePreview reloadKey={0} tabId={TAB} target={target} />)
  await typeDraft(first.container, 'my unsaved edit')
  first.unmount()
  disk = null

  render(<LocalFilePreview reloadKey={0} tabId={TAB} target={target} />)
  fireEvent.click(screen.getByRole('button', { name: /Save/ }))
  const overwrite = await screen.findByRole('button', { name: /Overwrite/ })
  expect(disk).toBeNull()
  expect(previewDraft(TAB)?.draft).toBe('my unsaved edit')

  fireEvent.click(overwrite)
  await waitFor(() => expect(disk).toBe('my unsaved edit'))
})

it('checks a remote file before saving a draft restored while it was unreadable', async () => {
  const path = 'C:\\work\\note.txt'
  const remote = { ...target, path, source: path, url: 'file:///C:/work/note.txt' }
  const onDisk = () => ({ binary: false, exactWrites: true, path, text: 'a\r\n', truncated: false })
  let answer: () => unknown = onDisk
  const writes: unknown[] = []

  $connection.set({ connectionId: 'windows-box', mode: 'remote', profile: 'default' } as HermesConnection)
  vi.stubGlobal('hermesDesktop', {
    api: async (request: HermesApiRequest) => {
      if (request.path.startsWith('/api/fs/read-text?')) {
        return answer()
      }

      if (request.path === '/api/fs/write-text') {
        writes.push(request.body)

        return { ok: true, path }
      }

      return { root: null }
    }
  })
  const first = render(<LocalFilePreview reloadKey={0} tabId={TAB} target={remote} />)
  await typeDraft(first.container, 'b\n')
  first.unmount()
  answer = () => Promise.reject(new Error('503: unavailable'))

  render(<LocalFilePreview reloadKey={0} tabId={TAB} target={remote} />)
  fireEvent.click(screen.getByRole('button', { name: /Save/ }))
  await screen.findByText(/503: unavailable/)

  answer = () => Promise.reject(new Error('404: {"detail":"File not found"}'))
  fireEvent.click(screen.getByRole('button', { name: /Save/ }))
  await screen.findByRole('button', { name: /Overwrite/ })
  expect(writes).toEqual([])
  expect(previewDraft(TAB)?.draft).toBe('b\r\n')

  // The save's own read says how this gateway must be written to.
  answer = onDisk
  fireEvent.click(screen.getByRole('button', { name: /Save/ }))
  await waitFor(() => expect(writes).toEqual([expect.objectContaining({ content: 'b\r\n', exact: true })]))
})

it.each(['saved', 'failed'])('keeps text undone to the original while a save is running (write %s)', async result => {
  let finish = () => undefined as void
  const write = new Promise<void>((resolve, reject) => {
    finish = () => (result === 'saved' ? resolve() : reject(new Error('disk full')))
  })
  Object.assign(window.hermesDesktop, { writeTextFile: () => write.then(() => ({ path: target.path })) })
  openPreview(target)
  const view = render(<LocalFilePreview reloadKey={0} tabId={TAB} target={target} />)
  await typeDraft(view.container, 'new text')
  fireEvent.click(screen.getByRole('button', { name: /Save/ }))
  await act(async () => undefined)

  const editor = EditorView.findFromDOM(view.container.querySelector('.cm-content')!)!
  act(() => editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: 'on disk' } }))

  // Closing the tab mid-save asks; a chat switch mid-save keeps the text.
  closeRightRailTab(TAB)
  expect($pendingPreviewDiscards.get()).toEqual([TAB])
  view.unmount()
  await act(async () => finish())

  // Saved: the disk holds 'new text', so the undone text is an unsaved edit.
  // Failed: the disk still holds that text, so nothing is left to save.
  expect(previewDraft(TAB)).toEqual(
    result === 'saved' ? expect.objectContaining({ baseline: 'new text', draft: 'on disk' }) : undefined
  )
})
