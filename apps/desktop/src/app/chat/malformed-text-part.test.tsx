import { cleanup, render, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { Component, type ReactNode } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { stubThreadEnvironment, stubThreadViewportSize } from '@/components/assistant-ui/test-utils'
import { Thread } from '@/components/assistant-ui/thread'
import type { ChatMessage } from '@/lib/chat-messages'

import { PRIMARY_SESSION_VIEW, SessionViewProvider } from './session-view'

import { ChatRuntimeBoundary } from '.'

stubThreadEnvironment()
stubThreadViewportSize()
afterEach(cleanup)

/** Stands in for the workspace pane's boundary: the one that replaces the whole
 *  chat (transcript and composer) with "workspace failed to render". */
class PaneBoundary extends Component<{ children: ReactNode; onCatch: (error: Error) => void }, { failed: boolean }> {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  componentDidCatch(error: Error) {
    this.props.onCatch(error)
  }

  render() {
    return this.state.failed ? <div data-testid="pane-fallback" /> : this.props.children
  }
}

// `text` is typed string, but a stale or corrupt payload can carry anything.
const part = (type: 'reasoning' | 'text', text: unknown) => ({ type, text }) as ChatMessage['parts'][number]

const row = (id: string, role: ChatMessage['role'], ...parts: ChatMessage['parts']): ChatMessage => ({
  id,
  parts,
  role,
  timestamp: 1
})

const MALFORMED: ChatMessage[] = [
  row('number', 'assistant', part('text', 42)),
  row('object', 'assistant', part('text', { rigBroken: true })),
  row('array', 'assistant', part('text', ['first', 'second'])),
  row('null', 'assistant', part('text', null), part('text', 'kept beside the null part')),
  row('reasoning', 'assistant', part('reasoning', { thought: 1 }), part('text', 'kept beside the reasoning')),
  row('user-object', 'user', part('text', { typed: 'by the user' }))
]

function mountChat(messages: ChatMessage[]) {
  const paneErrors: Error[] = []
  const errorLog = vi.spyOn(console, 'error').mockImplementation(() => {})

  const view = render(
    <PaneBoundary onCatch={error => paneErrors.push(error)}>
      <SessionViewProvider
        value={{
          ...PRIMARY_SESSION_VIEW,
          $messages: atom(messages),
          $runtimeId: atom<string | null>('runtime'),
          $storedId: atom<string | null>('stored')
        }}
      >
        <ChatRuntimeBoundary
          busy={false}
          onCancel={() => {}}
          onEdit={async () => {}}
          onReload={async () => {}}
          onThreadMessagesChange={() => {}}
          suppressMessages={false}
        >
          <Thread />
          <div data-testid="composer" />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    </PaneBoundary>
  )

  return { ...view, paneErrors, restore: () => errorLog.mockRestore() }
}

it('renders a transcript whose text parts are not strings, with its neighbours and the composer', async () => {
  const { container, paneErrors, queryByTestId, restore } = mountChat([
    row('before', 'user', part('text', 'healthy prompt before')),
    ...MALFORMED,
    row('after', 'assistant', part('text', 'healthy reply after'))
  ])

  // The pane-level fallback never fires: zero catches for six malformed rows.
  expect(paneErrors.map(error => error.message)).toEqual([])
  await waitFor(() => expect(container.textContent).toContain('healthy reply after'))
  restore()

  expect(queryByTestId('pane-fallback')).toBeNull()
  expect(queryByTestId('composer')).not.toBeNull()

  const shown = container.textContent ?? ''

  // Neighbours of the malformed rows are on screen...
  expect(shown).toContain('healthy prompt before')
  expect(shown).toContain('kept beside the null part')
  expect(shown).toContain('kept beside the reasoning')
  // ...and each malformed part shows what arrived, not a blank.
  expect(shown).toContain('42')
  expect(shown).toContain('{"rigBroken":true}')
  expect(shown).toContain('firstsecond')
  expect(shown).toContain('{"typed":"by the user"}')
})
