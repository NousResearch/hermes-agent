import { EditorView } from '@codemirror/view'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { getMemoryDocument, saveMemoryDocument, setApiRequestConnection, setApiRequestProfile } from '@/hermes'
import { BrowserApiError } from '@/lib/browser-transport'
import { confirm } from '@/store/confirm'

import { MemoryDocumentEditor } from './memory-document-editor'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getMemoryDocument: vi.fn(),
  saveMemoryDocument: vi.fn()
}))

vi.mock('@/store/confirm', () => ({ confirm: vi.fn() }))

function replaceText(field: HTMLElement, value: string) {
  const view = EditorView.findFromDOM(field)!
  act(() => view.dispatch({ changes: { from: 0, insert: value, to: view.state.doc.length } }))
}

const rangeKeys = ['getClientRects', 'getBoundingClientRect'] as const
const rangeDescriptors = Object.getOwnPropertyDescriptors(Range.prototype)

beforeEach(() => {
  // jsdom provides no geometry. Keep the real CodeMirror model and keymap.
  Object.defineProperties(Range.prototype, {
    getClientRects: { configurable: true, value: () => [] },
    getBoundingClientRect: { configurable: true, value: () => new DOMRect() }
  })
})

afterEach(() => {
  cleanup()
  for (const key of rangeKeys) {
    if (rangeDescriptors[key]) {
      Object.defineProperty(Range.prototype, key, rangeDescriptors[key])
    } else {
      Reflect.deleteProperty(Range.prototype, key)
    }
  }
  setApiRequestConnection(null)
  setApiRequestProfile(null)
  vi.clearAllMocks()
})

it('pins the machine and profile, preserves a stale draft, and requires review before retrying', async () => {
  setApiRequestConnection('office')
  setApiRequestProfile('beta')
  const doc = { content: 'before', enabled: true, limit: 15, revision: 'old' }
  vi.mocked(getMemoryDocument)
    .mockResolvedValueOnce(doc)
    .mockResolvedValueOnce({
      ...doc,
      content: 'agent entry',
      revision: 'new'
    })
  vi.mocked(saveMemoryDocument)
    .mockRejectedValueOnce(new BrowserApiError(409, 'stale', 'Conflict'))
    .mockResolvedValueOnce({ ok: true })
  const onClose = vi.fn()
  render(
    <MemoryDocumentEditor onClose={onClose} ownerScope={{ connectionId: 'office', profile: 'beta' }} target="user" />
  )
  const area = await screen.findByRole('textbox', { name: 'USER.md' })
  const owner = { connectionId: 'office', profile: 'beta' }
  expect(getMemoryDocument).toHaveBeenCalledWith(owner, 'user')
  expect(screen.getByRole('dialog', { name: 'USER.md · beta' })).toBeTruthy()
  replaceText(area, '中文🧭')
  expect(screen.getByText(/3 \/ 15/)).toBeTruthy()
  act(() => setApiRequestProfile('gamma'))
  expect(screen.getByRole('textbox', { name: 'USER.md' })).toBe(area)
  expect(area.textContent).toBe('中文🧭')
  fireEvent.keyDown(area, { key: 's', ctrlKey: true })
  expect(saveMemoryDocument).not.toHaveBeenCalled()
  act(() => setApiRequestProfile('beta'))
  const save = screen.getByRole('button', { name: 'Save' }) as HTMLButtonElement
  fireEvent.keyDown(area, { key: 'Enter', ctrlKey: true })
  await screen.findByText('agent entry')
  expect(area.textContent).toBe('中文🧭')
  expect(save.disabled).toBe(true)
  fireEvent.keyDown(area, { key: 's', ctrlKey: true })
  expect(saveMemoryDocument).toHaveBeenCalledTimes(1)
  expect(saveMemoryDocument).toHaveBeenCalledWith(owner, 'user', 'old', '中文🧭')
  replaceText(area, 'agent entry+me')
  fireEvent.click(screen.getByRole('button', { name: 'Reviewed latest version' }))
  act(() => {
    fireEvent.keyDown(area, { key: 's', ctrlKey: true })
    fireEvent.keyDown(area, { key: 'Enter', ctrlKey: true })
  })
  await waitFor(() => expect(onClose).toHaveBeenCalledTimes(1))
  expect(saveMemoryDocument).toHaveBeenCalledTimes(2)
  expect(saveMemoryDocument).toHaveBeenLastCalledWith(owner, 'user', 'new', 'agent entry+me')
})

it('routes Escape and the close button through a single discard guard', async () => {
  vi.mocked(getMemoryDocument).mockResolvedValue({ content: 'before', enabled: true, limit: 15, revision: 'old' })
  vi.mocked(confirm).mockResolvedValue(false)
  const onClose = vi.fn()
  render(
    <MemoryDocumentEditor onClose={onClose} ownerScope={{ connectionId: null, profile: 'default' }} target="memory" />
  )
  const area = await screen.findByRole('textbox', { name: 'MEMORY.md' })
  replaceText(area, 'unsaved')
  fireEvent.keyDown(area, { key: 'Escape' })
  await waitFor(() => expect(confirm).toHaveBeenCalledTimes(1))
  expect(onClose).not.toHaveBeenCalled()
  expect(area.textContent).toBe('unsaved')
  vi.mocked(confirm).mockResolvedValueOnce(true)
  fireEvent.click(screen.getByRole('button', { name: 'Close' }))
  await waitFor(() => expect(onClose).toHaveBeenCalledTimes(1))
  expect(confirm).toHaveBeenCalledTimes(2)
})
