// @vitest-environment jsdom
import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $composerAttachments, mainComposerScope } from '@/store/composer'
import { $connection } from '@/store/session'

import { useComposerActions } from '../hooks/use-composer-actions'

import { composerPlainText, RICH_INPUT_SLOT } from './rich-editor'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

const PASTE_PATH = '/home/me/.hermes/composer-pastes/pasted_content_2026-12-27_01-02-03-004_abc123.txt'
const DRAFT = 'Compare OLDTEXT with the spec'

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

afterEach(() => {
  cleanup()
  mainComposerScope.clear()
  $connection.set(null)
  Reflect.deleteProperty(window, 'hermesDesktop')
})

function Harness() {
  const { attachPastedText } = useComposerActions({ activeSessionId: null, currentCwd: '/work', requestGateway: vi.fn() })

  const runtime = useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: false,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <ChatBar
            busy={false}
            disabled={false}
            gateway={null}
            onAttachPastedText={attachPastedText}
            onCancel={vi.fn()}
            onSubmit={vi.fn(async () => true)}
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

/** Types DRAFT, selects OLDTEXT and pastes 4,000 characters over it. */
async function pasteOverOldText(savePastedText: () => Promise<string>) {
  const save = vi.fn(savePastedText)
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { savePastedText: save } })

  const { container } = render(<Harness />)
  const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
  const text = editor.ownerDocument.createTextNode(DRAFT)
  Object.defineProperty(editor, 'isContentEditable', { configurable: true, value: true })
  editor.replaceChildren(text)
  fireEvent.input(editor)
  editor.focus()
  window.getSelection()!.setBaseAndExtent(text, 8, text, 15)

  const paste = new Event('paste', { bubbles: true, cancelable: true })
  const pasted = 'P'.repeat(4_000)
  Object.defineProperty(paste, 'clipboardData', {
    value: { files: { length: 0, item: () => null }, items: [], getData: () => pasted }
  })
  await act(async () => {
    fireEvent(editor, paste)
  })
  await waitFor(() => expect(save).toHaveBeenCalledWith(pasted), { timeout: 2_000 })

  return editor
}

it('puts the paste chip where the selected text was, and undo brings the text back', async () => {
  const editor = await pasteOverOldText(async () => PASTE_PATH)

  await waitFor(() => expect(composerPlainText(editor)).toBe(`Compare @file:\`${PASTE_PATH}\` with the spec`), {
    timeout: 2_000
  })
  expect(editor.textContent).toBe('Compare Pasted content with the spec')
  expect($composerAttachments.get()).toEqual([])

  fireEvent.keyDown(editor, { ctrlKey: true, key: 'z' })
  expect(composerPlainText(editor)).toBe(DRAFT)
  expect($composerAttachments.get()).toEqual([])
})

it('removes the selected text and uploads the paste as a card when the backend is remote', async () => {
  $connection.set({ mode: 'remote' } as never)
  const editor = await pasteOverOldText(async () => PASTE_PATH)

  await waitFor(() => expect(composerPlainText(editor)).toBe('Compare  with the spec'), { timeout: 2_000 })
  expect($composerAttachments.get()).toEqual([expect.objectContaining({ kind: 'file', path: PASTE_PATH })])

  fireEvent.keyDown(editor, { ctrlKey: true, key: 'z' })
  expect(composerPlainText(editor)).toBe(DRAFT)
})

it('leaves the draft alone when the paste is refused for its size', async () => {
  const editor = await pasteOverOldText(async () => {
    throw new Error('savePastedText: text is too large')
  })

  expect(composerPlainText(editor)).toBe(DRAFT)
})
