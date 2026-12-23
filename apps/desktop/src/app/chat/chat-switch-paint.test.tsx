import { useAuiState } from '@assistant-ui/react'
import { act, cleanup, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { flushSync } from 'react-dom'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import type { ChatMessage } from '@/lib/chat-messages'

import { PRIMARY_SESSION_VIEW, SessionViewProvider } from './session-view'

import { ChatRuntimeBoundary } from '.'

const prompt = (id: string): ChatMessage[] => [{ id, parts: [{ text: id, type: 'text' }], role: 'user' }]

const $messages = atom<ChatMessage[]>([])
const $runtimeId = atom<null | string>(null)
const view = { ...PRIMARY_SESSION_VIEW, $messages, $runtimeId, $storedId: atom<null | string>(null) }

function Row() {
  return <p data-testid="row">{useAuiState(s => s.thread.messages[0]?.id)}</p>
}

const chat = (visible: boolean) => (
  <PaneVisibleContext.Provider value={visible}>
    <SessionViewProvider value={view}>
      <ChatRuntimeBoundary
        busy={false}
        onCancel={vi.fn()}
        onEdit={vi.fn()}
        onReload={vi.fn()}
        onThreadMessagesChange={vi.fn()}
        suppressMessages={false}
      >
        <Row />
      </ChatRuntimeBoundary>
    </SessionViewProvider>
  </PaneVisibleContext.Provider>
)

/** What the browser paints: this commit, before any later task. act() would run that task too. */
function painted(update: () => void) {
  flushSync(update)

  return screen.getByTestId('row').textContent
}

function openChat(id: null | string) {
  $runtimeId.set(id)
  $messages.set(id ? prompt(id) : [])
}

beforeEach(() => openChat('old'))
afterEach(cleanup)

it("never paints the previous chat's messages in New chat or the next chat", async () => {
  render(chat(true))
  await act(async () => {})
  expect(screen.getByTestId('row').textContent).toBe('old')

  expect(painted(() => openChat(null))).toBe('')
  expect(painted(() => $messages.set(prompt('first')))).toBe('first')
  // The first send binds a runtime under rows already on screen: they stay.
  expect(painted(() => $runtimeId.set('created'))).toBe('first')
  expect(painted(() => openChat('other'))).toBe('other')
})

it('paints the current chat when a pane that was hidden during the switch is revealed', async () => {
  const { rerender } = render(chat(false))
  await act(async () => openChat('new'))

  expect(painted(() => rerender(chat(true)))).toBe('new')
})
