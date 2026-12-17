import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { HermesGateway } from '@/hermes'
import type { ChatMessage } from '@/lib/chat-messages'
import {
  $composerHistorySuggestions,
  COMPOSER_HISTORY_SUGGESTIONS_KEY,
  setComposerHistorySuggestions
} from '@/store/composer-history-suggestions'
import { $messages } from '@/store/session'

import { HistoryGhost, useHistorySuggestion } from './history-ghost'
import { resetPromptHistoryCache } from './prompt-history'
import { RICH_INPUT_SLOT } from './rich-editor'

// The composer suggests from every chat's prompts (the profile's shared prompt history), so an
// earlier prompt can show beside the caret in any chat. Settings can turn that off; off means
// nothing is painted or taken, the shared history is not read, and sent prompts are not added to it.

let remember: (text: string) => void = () => undefined

function Composer({ gateway }: { gateway: HermesGateway }) {
  const editorRef = useRef<HTMLDivElement>(null)
  const suggestion = useHistorySuggestion({ gateway, profile: 'default', sessionId: null })

  remember = suggestion.remember

  return (
    <>
      <div contentEditable data-slot={RICH_INPUT_SLOT} ref={editorRef} role="textbox" tabIndex={0} />
      <HistoryGhost
        candidates={suggestion.candidates}
        disabled={false}
        editorRef={editorRef}
        onBeforeAccept={vi.fn()}
        trigger={null}
      />
    </>
  )
}

/** A backend whose shared history holds `entries`; `calls(method)` counts what Desktop asked it. */
function backend(entries: string[]) {
  const request = vi.fn<(method: string, params?: unknown) => Promise<unknown>>(async method =>
    method === 'prompt.history.list' ? { entries } : { ok: true }
  )

  return {
    calls: (method: string) => request.mock.calls.filter(([called]) => called === method),
    // The history cache is keyed by the gateway's socket, so a fake without an identity reads nothing.
    gateway: { request, socketIdentity: {} } as unknown as HermesGateway
  }
}

const nextFrame = () =>
  act(async () => {
    await new Promise(resolve => window.requestAnimationFrame(resolve))
  })

/** Mount the composer, let the history read land, then type `draft` with the caret at its end. */
async function typeInComposer(gateway: HermesGateway, draft: string) {
  render(<Composer gateway={gateway} />)
  await act(async () => {})

  const editor = screen.getByRole('textbox')

  editor.focus()
  editor.textContent = draft
  window.getSelection()!.collapse(editor.firstChild, draft.length)
  await nextFrame()
  await nextFrame()

  return editor
}

const ghost = () => window.document.querySelector('[data-slot="composer-history-ghost"]')

beforeEach(() => {
  // jsdom lays nothing out: without a rect the ghost counts as off the caret's line and is never taken.
  vi.spyOn(Element.prototype, 'getClientRects').mockReturnValue([new DOMRect()] as unknown as DOMRectList)
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  resetPromptHistoryCache()
  $messages.set([])
  act(() => setComposerHistorySuggestions(true))
})

it('is on by default: an earlier prompt completes the draft and Right arrow takes it', async () => {
  const shared = backend(['private note from another chat'])

  expect($composerHistorySuggestions.get()).toBe(true)

  const editor = await typeInComposer(shared.gateway, 'priv')

  expect(shared.calls('prompt.history.list').length).toBeGreaterThan(0)
  expect(ghost()?.textContent).toBe('private note from another chat')

  fireEvent.keyDown(editor, { key: 'ArrowRight' })

  expect(editor.textContent).toBe('private note from another chat')
})

it('off: paints nothing, takes nothing and never reads the shared history', async () => {
  const shared = backend(['private note from another chat'])

  act(() => setComposerHistorySuggestions(false))

  const editor = await typeInComposer(shared.gateway, 'priv')

  expect(ghost()).toBeNull()
  // Not taken, and the key is left to the editor (the caret keeps its own Right arrow).
  expect(fireEvent.keyDown(editor, { key: 'ArrowRight' })).toBe(true)
  expect(fireEvent.keyDown(editor, { key: 'End' })).toBe(true)
  expect(editor.textContent).toBe('priv')
  expect(shared.calls('prompt.history.list')).toEqual([])
})

it('turning it off takes a painted suggestion off the screen without touching the draft', async () => {
  const shared = backend(['private note from another chat'])
  const editor = await typeInComposer(shared.gateway, 'priv')

  expect(ghost()).not.toBeNull()

  act(() => setComposerHistorySuggestions(false))
  await nextFrame()

  expect(ghost()).toBeNull()
  expect(fireEvent.keyDown(editor, { key: 'ArrowRight' })).toBe(true)
  expect(editor.textContent).toBe('priv')
  expect(editor.ownerDocument.activeElement).toBe(editor)
})

it('off: a sent prompt is not added to the shared history, nor kept for later', async () => {
  const shared = backend([])

  act(() => setComposerHistorySuggestions(false))
  render(<Composer gateway={shared.gateway} />)
  await act(async () => {})

  act(() => remember('salary review for the team'))

  expect(shared.calls('prompt.history.add')).toEqual([])

  // Back on: what was sent while it was off is not suggested from a local copy either.
  cleanup()
  act(() => setComposerHistorySuggestions(true))
  await typeInComposer(shared.gateway, 'sal')

  expect(ghost()).toBeNull()
})

it('on: a sent prompt is added to the shared history', async () => {
  const shared = backend([])

  render(<Composer gateway={shared.gateway} />)
  await act(async () => {})

  act(() => remember('deploy staging'))

  expect(shared.calls('prompt.history.add').map(([, params]) => params)).toEqual([
    { profile: 'default', text: 'deploy staging' }
  ])
})

it('turning it back on reads the shared history again', async () => {
  const shared = backend(['private note from another chat'])

  act(() => setComposerHistorySuggestions(false))
  render(<Composer gateway={shared.gateway} />)
  await act(async () => {})

  expect(shared.calls('prompt.history.list')).toEqual([])

  await act(async () => setComposerHistorySuggestions(true))

  expect(shared.calls('prompt.history.list').length).toBe(1)
})

it("this chat's own earlier prompt completes while it is on, and stops completing once it is off", async () => {
  // The transcript is a second source of suggestions, next to the shared file. The shared history is empty here,
  // so the ghost can only come from this chat.
  $messages.set([
    { id: 'u1', parts: [{ text: 'use the staging box', type: 'text' }], role: 'user' }
  ] as unknown as ChatMessage[])

  const shared = backend([])
  const editor = await typeInComposer(shared.gateway, 'use ')

  expect(ghost()?.textContent).toBe('use the staging box')

  act(() => setComposerHistorySuggestions(false))
  await nextFrame()

  expect(ghost()).toBeNull()
  expect(fireEvent.keyDown(editor, { key: 'ArrowRight' })).toBe(true)
  expect(editor.textContent).toBe('use ')
})

it('turning it off after the composer is mounted stops the write too', async () => {
  const shared = backend([])

  render(<Composer gateway={shared.gateway} />)
  await act(async () => {})

  // The usual order: a chat is open, the user turns the setting off in Settings, then sends.
  act(() => setComposerHistorySuggestions(false))
  act(() => remember('salary review for the team'))

  expect(shared.calls('prompt.history.add')).toEqual([])
})

it('a change made in another window takes a painted suggestion off the screen too', async () => {
  const shared = backend(['private note from another chat'])
  const editor = await typeInComposer(shared.gateway, 'priv')

  expect(ghost()).not.toBeNull()

  // Another window stores the choice and the browser tells this one; nothing is clicked here.
  window.localStorage.setItem(COMPOSER_HISTORY_SUGGESTIONS_KEY, 'false')
  window.dispatchEvent(new StorageEvent('storage', { key: COMPOSER_HISTORY_SUGGESTIONS_KEY, newValue: 'false' }))
  await act(async () => {})
  await nextFrame()

  expect(ghost()).toBeNull()
  expect(fireEvent.keyDown(editor, { key: 'ArrowRight' })).toBe(true)
  expect(editor.textContent).toBe('priv')
})
