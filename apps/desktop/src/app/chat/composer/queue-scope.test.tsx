import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import { I18nProvider } from '@/i18n/context'
import { en } from '@/i18n/en'
import { mainComposerScope } from '@/store/composer'
import { $queuedPromptsBySession, enqueueQueuedPrompt } from '@/store/composer-queue'
import { $collapsedStatusDrawers, setStatusDrawerCollapsed, statusDrawerKey } from '@/store/composer-status-drawer'
import { $sessionStates } from '@/store/session-states'

import type { ChatBarState } from './types'

import { ChatBar } from './index'

afterEach(() => {
  cleanup()
  $queuedPromptsBySession.set({})
  $collapsedStatusDrawers.set([])
  $sessionStates.set({})
  mainComposerScope.clear()
  localStorage.clear()
})

const chatBarState: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

function Harness({ queueSessionKey }: { queueSessionKey: null | string }) {
  const runtime = useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: true,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <ChatBar
            busy
            disabled={false}
            freshDraftKey="__new__:fresh"
            gateway={null}
            onCancel={vi.fn()}
            onSubmit={vi.fn(async () => true)}
            queueSessionKey={queueSessionKey}
            // The runtime of the chat just left is still active for a frame after the switch.
            sessionId="session-a"
            state={chatBarState}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

it('a new chat does not show the queue of the session just left (#139190)', async () => {
  $sessionStates.set({ 'session-a': { storedSessionId: 'session-a' } as ClientSessionState })
  enqueueQueuedPrompt('session-a', { attachments: [], text: 'for A' })

  const view = render(<Harness queueSessionKey="session-a" />)
  expect(await screen.findByText(en.composer.queued(1))).toBeTruthy()

  view.rerender(<Harness queueSessionKey={null} />)
  expect(screen.queryByText(en.composer.queued(1))).toBeNull()
})

it('ArrowUp in an empty composer opens a collapsed status drawer so the inline queue editor can focus', async () => {
  $sessionStates.set({ 'session-a': { storedSessionId: 'session-a' } as ClientSessionState })
  enqueueQueuedPrompt('session-a', { attachments: [], text: 'for A' })
  setStatusDrawerCollapsed(
    statusDrawerKey({ connectionId: null, profile: 'default', sessionId: 'session-a', targetProfile: 'default' }),
    true
  )

  const view = render(<Harness queueSessionKey="session-a" />)
  await screen.findByText(en.composer.queued(1))
  const drawer = view.container.querySelector<HTMLElement>('.status-drawer')!
  expect(drawer.hasAttribute('data-collapsed')).toBe(true)

  const composer = view.container.querySelector<HTMLElement>('[contenteditable="true"]')!
  composer.focus()
  fireEvent.keyDown(composer, { key: 'ArrowUp' })

  const input = await screen.findByRole('textbox', { name: en.composer.queueEdit })
  expect(drawer.hasAttribute('data-collapsed')).toBe(false)
  expect(drawer.getAttribute('aria-hidden')).toBeNull()
  expect(drawer.hasAttribute('inert')).toBe(false)
  expect(input.ownerDocument.activeElement).toBe(input)
})
