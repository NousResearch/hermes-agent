import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n/context'
import { en } from '@/i18n/en'
import {
  $freshDraftKey,
  announceGoneSessionDraft,
  clearSessionDraft,
  mainComposerScope,
  rotateFreshDraftKey,
  stashSessionDraft,
  takeSessionDraft
} from '@/store/composer'

import { composerPlainText, RICH_INPUT_SLOT } from './rich-editor'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

afterEach(() => {
  cleanup()
  clearSessionDraft('session-gone')
  clearSessionDraft(null)
  mainComposerScope.clear()
})

const chatBarState: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

function Harness({ storedSessionId }: { storedSessionId: null | string }) {
  const freshDraftKey = useStore($freshDraftKey)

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
            freshDraftKey={freshDraftKey}
            gateway={null}
            onCancel={vi.fn()}
            onSubmit={async () => true}
            queueSessionKey={storedSessionId}
            sessionId={null}
            state={chatBarState}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

/** Unsent text in a chat that turns out to be gone, then the new chat the app opens instead. */
function openGoneChat() {
  stashSessionDraft('session-gone', 'my unsent words', [])
  const view = render(<Harness storedSessionId="session-gone" />)
  expect(screen.queryByText(en.composer.restoredDraftNotice)).toBeNull()

  announceGoneSessionDraft('session-gone')
  view.rerender(<Harness storedSessionId={null} />)

  const typed = () => composerPlainText(view.container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!)
  expect(typed()).toBe('my unsent words')
  expect(screen.getByText(en.composer.restoredDraftNotice)).toBeTruthy()

  return typed
}

it('a new chat shows the unsent text of a gone chat, says so and can undo it (#179235)', () => {
  const typed = openGoneChat()

  fireEvent.click(screen.getByRole('button', { name: en.composer.restoredDraftUndo }))
  expect(typed()).toBe('')
  expect(screen.queryByText(en.composer.restoredDraftNotice)).toBeNull()
  expect(takeSessionDraft('session-gone').text).toBe('my unsent words')
})

it('the next new chat starts empty and without the notice (#179235)', () => {
  const typed = openGoneChat()

  act(() => void rotateFreshDraftKey())
  expect(typed()).toBe('')
  expect(screen.queryByText(en.composer.restoredDraftNotice)).toBeNull()
})
