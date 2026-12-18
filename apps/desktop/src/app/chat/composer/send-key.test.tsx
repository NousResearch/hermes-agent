// @vitest-environment jsdom
// The send key (Keyboard Shortcuts → Send messages with) decides which Enter chord sends, driven
// through the REAL ChatBar keydown handler: `mod+enter` makes Enter add a line and ⌘/Ctrl+Enter
// send; `none` makes no chord send, leaving the Send button as the only way to send.
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { mainComposerScope } from '@/store/composer'
import { clearQueuedPrompts, enqueueQueuedPrompt } from '@/store/composer-queue'
import { $composerSendKey, type ComposerSendKey } from '@/store/composer-send-key'

import { editEnterAction } from './enter-key-mode'
import { RICH_INPUT_SLOT } from './rich-editor'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

const QUEUE_KEY = 'send-key-test-session'

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

function Harness({ onSubmit }: { onSubmit: (text: string) => Promise<boolean> }) {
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
            onCancel={vi.fn()}
            onSubmit={onSubmit}
            queueSessionKey={QUEUE_KEY}
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

async function mountWithDraft(sendKey: ComposerSendKey, text: string) {
  $composerSendKey.set(sendKey)
  const onSubmit = vi.fn(async (_text: string) => true)
  const { container } = render(<Harness onSubmit={onSubmit} />)
  const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

  editor.tabIndex = 0
  await act(async () => {
    editor.focus()
    editor.textContent = text
    fireEvent.input(editor)
  })

  const press = (init: KeyboardEventInit & { key?: string }) =>
    act(async () => void fireEvent.keyDown(editor, { key: 'Enter', ...init }))
  // The Send button appears once the draft has a payload.
  const send = () =>
    vi.waitFor(() => {
      const button = container.querySelector<HTMLButtonElement>('button[type="submit"]')

      expect(button).not.toBeNull()

      return button!
    })

  return { onSubmit, press, send }
}

// jsdom has no editing commands; the composer's line break is Chromium's own insertLineBreak.
const execCommand = vi.fn(() => true)

beforeEach(() => {
  execCommand.mockClear()
  Object.defineProperty(window.document, 'execCommand', { configurable: true, value: execCommand })
})

afterEach(() => {
  cleanup()
  mainComposerScope.clear()
  clearQueuedPrompts(QUEUE_KEY)
  $composerSendKey.set('enter')
})

describe('composer send key', () => {
  it('mod+enter: Enter adds a line, Cmd/Ctrl+Enter sends; the default still sends on Enter', async () => {
    const multiline = await mountWithDraft('mod+enter', 'first paragraph')

    await multiline.press({})
    await multiline.press({})
    expect(multiline.onSubmit).not.toHaveBeenCalled()
    expect(execCommand).toHaveBeenCalledWith('insertLineBreak')

    await multiline.press({ ctrlKey: true })
    expect(multiline.onSubmit).toHaveBeenCalledTimes(1)

    const edit = (chord: { ctrlKey?: boolean; shiftKey?: boolean }) =>
      editEnterAction({ ctrlKey: false, key: 'Enter', metaKey: false, shiftKey: false, ...chord })

    expect([edit({}), edit({ ctrlKey: true }), edit({ ctrlKey: true, shiftKey: true })]).toEqual([
      'newline',
      'submit',
      'ignore'
    ])
    expect(multiline.onSubmit.mock.calls[0]?.[0]).toBe('first paragraph')
    cleanup()
    mainComposerScope.clear()

    const fallback = await mountWithDraft('enter', 'one line')

    await fallback.press({})
    expect(fallback.onSubmit).toHaveBeenCalledTimes(1)
    expect([edit({}), edit({ ctrlKey: true }), edit({ ctrlKey: true, shiftKey: true })]).toEqual(['submit', 'submit', null])
  })

  it('none: no chord sends (Enter, the queue drain, an edit resend), and the Send button still does', async () => {
    enqueueQueuedPrompt(QUEUE_KEY, { attachments: [], text: 'parked prompt' })
    const { onSubmit, press, send } = await mountWithDraft('none', 'long draft')

    await press({})
    await press({ shiftKey: true })
    await press({ ctrlKey: true })
    await press({ metaKey: true })
    await press({ ctrlKey: true, shiftKey: true })
    await press({ ctrlKey: true, key: 'K', shiftKey: true })
    expect(onSubmit).not.toHaveBeenCalled()

    // A sent message's edit box: no chord resends it (that rewinds and reruns the turn).
    for (const chord of [{ ctrlKey: true }, { metaKey: true }, { ctrlKey: true, shiftKey: true }]) {
      expect(editEnterAction({ ctrlKey: false, key: 'Enter', metaKey: false, shiftKey: false, ...chord })).toBe('ignore')
    }

    const button = await send()

    await act(async () => void fireEvent.click(button))
    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(onSubmit.mock.calls[0]?.[0]).toBe('long draft')
  })
})
