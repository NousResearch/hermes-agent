import { AssistantRuntimeProvider, ExportedMessageRepository, type ThreadMessage } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { useComposerDraft } from '@/app/chat/composer/hooks/use-composer-draft'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '@/app/chat/composer/scope'
import {
  assistantMessage,
  stubThreadEnvironment,
  stubThreadViewportSize,
  userMessage
} from '@/components/assistant-ui/test-utils'
import { Thread } from '@/components/assistant-ui/thread'
import { useIncrementalExternalStoreRuntime } from '@/lib/incremental-external-store-runtime'

import { clearSessionDraft, createComposerAttachmentScope, stashSessionDraft } from './composer'
import { $newVersionReady, applyNewVersionOnMissingChunk } from './new-version'

stubThreadEnvironment()
stubThreadViewportSize()

const pasted = { id: 'pasted', kind: 'file' as const, label: 'Pasted content' }
const splitChat = createComposerAttachmentScope()

const messages = ExportedMessageRepository.fromArray([userMessage(), assistantMessage()])
const noop = async () => {}

function Chat() {
  const runtime = useIncrementalExternalStoreRuntime<ThreadMessage>({
    messageRepository: messages,
    isRunning: false,
    setMessages: () => {},
    onNew: noop,
    onEdit: noop,
    onCancel: noop,
    onReload: noop
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread />
      <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, attachments: splitChat, target: 'tile:split' }}>
        <SplitComposer />
      </ComposerScopeProvider>
    </AssistantRuntimeProvider>
  )
}

function SplitComposer() {
  useComposerDraft({
    activeQueueSessionKey: 'split',
    focusKey: null,
    inputDisabled: false,
    queueEditRef: { current: null },
    sessionId: 'split'
  })

  return null
}

afterEach(() => {
  cleanup()
  $newVersionReady.set(false)
  delete window.document.documentElement.dataset.hermesDesktopHost
})

it('never reloads by itself over an attachment or a message edit that is not sent', async () => {
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  sessionStorage.clear()
  const reload = vi.fn()

  const missingChunk = () =>
    applyNewVersionOnMissingChunk({ running: './assets/index-A.js', served: async () => './assets/index-B.js' }, reload)

  render(<Chat />)

  // In a chat on screen beside the main one.
  act(() => splitChat.add(pasted))
  expect(await missingChunk()).toBe(false)
  act(() => splitChat.clear())

  // In the draft of a chat that is not on screen.
  stashSessionDraft('other', '', [pasted])
  expect(await missingChunk()).toBe(false)
  clearSessionDraft('other')

  fireEvent.click(await screen.findByRole('button', { name: 'Edit message' }))
  const editor = await screen.findByRole('textbox', { name: 'Edit message' })
  editor.textContent = 'a better question'
  fireEvent.input(editor)
  expect(await missingChunk()).toBe(false)
  expect(reload).not.toHaveBeenCalled()

  // Put back as it was, nothing is left to lose.
  editor.textContent = 'edit me please'
  fireEvent.input(editor)
  expect(await missingChunk()).toBe(true)
  expect(reload).toHaveBeenCalledTimes(1)
})
