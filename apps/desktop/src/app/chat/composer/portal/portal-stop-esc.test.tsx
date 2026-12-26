// @vitest-environment jsdom
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '@/app/chat/composer/scope'
import { I18nProvider } from '@/i18n'
import { $replyTargets, replyTargetFor, setReplyTarget } from '@/store/reply-target'
import { $shellChoice } from '@/store/shell-variant'

import { ChatBar } from '../index'
import type { ChatBarState } from '../types'

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: true, active: false }
}

function Harness({ busy, onCancel }: { busy: boolean; onCancel: () => void }) {
  const runtime = useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: false,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })

  return (
    <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, sessionKey: 'chat-1' }}>
      <AssistantRuntimeProvider runtime={runtime}>
        <MemoryRouter>
          <I18nProvider configClient={null} initialLocale="en">
            <ChatBar busy={busy} disabled={false} gateway={null} onCancel={onCancel} onSubmit={vi.fn(async () => true)} state={state} />
          </I18nProvider>
        </MemoryRouter>
      </AssistantRuntimeProvider>
    </ComposerScopeProvider>
  )
}

const editor = () => screen.getByRole('textbox', { name: 'Message Hermes' })
const announcement = () =>
  window.document.querySelector('[data-slot="portal-composer-live-region"]')?.textContent ?? ''

beforeEach(() => {
  $shellChoice.set(true)
  $replyTargets.set({})
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
})

describe('Escape and the running turn', () => {
  it('announces "Stopped" from the shared halt path when Escape cancels a busy turn', () => {
    const onCancel = vi.fn()

    render(<Harness busy onCancel={onCancel} />)
    fireEvent.keyDown(editor(), { key: 'Escape' })

    expect(onCancel).toHaveBeenCalledTimes(1)
    expect(announcement()).toBe('Stopped')
  })

  it('a held Escape that closed a side pane does not stop the turn, in the editor or outside it', () => {
    const onCancel = vi.fn()

    render(<Harness busy onCancel={onCancel} />)
    fireEvent.keyDown(editor(), { key: 'Escape', repeat: true })
    fireEvent.keyDown(window.document.body, { key: 'Escape', repeat: true })

    expect(onCancel).not.toHaveBeenCalled()
  })

  it('cancels a pending quote in the editor without halting the turn', () => {
    const onCancel = vi.fn()
    setReplyTarget('chat-1', { author: 'assistant', excerpt: 'earlier', messageId: 'assistant-1' })

    render(<Harness busy onCancel={onCancel} />)
    fireEvent.keyDown(editor(), { key: 'Escape' })

    expect(replyTargetFor('chat-1')).toBeUndefined()
    expect(onCancel).not.toHaveBeenCalled()
  })
})
