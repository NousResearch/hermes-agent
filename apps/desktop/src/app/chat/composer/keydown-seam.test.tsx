// @vitest-environment jsdom
// A plugin's `composer.keydown` contribution runs from the composer's own keydown
// handler, BEFORE the built-in Enter / Ctrl(Cmd)+Enter branches (#170448):
//  - returning true claims the key: the built-in send/queue path never runs,
//    the handler receives the native keydown and the session the composer shows;
//  - returning false leaves the built-in behavior intact (Enter still sends);
//  - Ctrl/Cmd+Enter is offered to the seam the same way.
import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import { I18nProvider } from '@/i18n'
import { composerHost } from '@/sdk/composer'
import { announceNewSessionDraftKey, mainComposerScope } from '@/store/composer'
import { $queuedPromptsBySession, resetFrozenQueuedTransportsForTests } from '@/store/composer-queue'
import { setSessionsLoading } from '@/store/session'
import { clearAllSessionStates } from '@/store/session-states'

import { COMPOSER_AREAS, type ComposerKeydownHandler } from './contrib'
import { composerPlainText, RICH_INPUT_SLOT } from './rich-editor'
import type { ChatBarProps, ChatBarState } from './types'

import { ChatBar } from './index'

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

const SESSION = 'rt-seam'

const disposers: Array<() => void> = []

function claimKeydown(id: string, handler: ComposerKeydownHandler['handler']) {
  disposers.push(
    registry.register({ id, area: COMPOSER_AREAS.keydown, data: { handler } satisfies ComposerKeydownHandler })
  )
}

beforeEach(() => {
  window.localStorage.removeItem('hermes.desktop.composerQueue.v1')
  resetFrozenQueuedTransportsForTests()
  setSessionsLoading(false)
})

afterEach(() => {
  disposers.splice(0).forEach(dispose => dispose())
  cleanup()
  $queuedPromptsBySession.set({})
  resetFrozenQueuedTransportsForTests()
  mainComposerScope.clear()
  announceNewSessionDraftKey(null)
  clearAllSessionStates()
  window.localStorage.clear()
})

function Harness({ onSubmit }: { onSubmit: ChatBarProps['onSubmit'] }) {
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
            sessionId={SESSION}
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

const settle = (ms = 0) => act(() => new Promise<void>(resolve => window.setTimeout(resolve, ms)))

function caretToEnd(editor: HTMLElement) {
  const range = window.document.createRange()
  range.selectNodeContents(editor)
  range.collapse(false)
  const selection = window.getSelection()
  selection?.removeAllRanges()
  selection?.addRange(range)
}

function mount() {
  const onSubmit = vi.fn<ChatBarProps['onSubmit']>(async () => true)
  const rendered = render(<Harness onSubmit={onSubmit} />)
  const editor = rendered.container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
  // jsdom does not make contenteditable focusable like Chromium does.
  editor.tabIndex = 0

  return { editor, onSubmit }
}

async function type(editor: HTMLElement, text: string) {
  await act(async () => {
    editor.focus()
    editor.textContent = text
    caretToEnd(editor)
    fireEvent.input(editor)
  })
  await settle(50)
}

async function pressEnter(editor: HTMLElement, mods: { ctrlKey?: boolean; metaKey?: boolean } = {}) {
  await act(async () => {
    fireEvent.keyDown(editor, { key: 'Enter', ...mods })
  })
  await settle(50)
}

describe('composer.keydown seam', () => {
  it('a claiming handler stops the built-in Enter send and sees the event + session', async () => {
    const seen: Array<{ key: string; metaKey?: boolean; sessionId: null | string }> = []

    claimKeydown('seam-claim', ctx => {
      seen.push({ key: ctx.event.key, metaKey: ctx.event.metaKey, sessionId: ctx.sessionId })

      return true
    })

    const { editor, onSubmit } = mount()

    await type(editor, 'hello seam')
    await pressEnter(editor)

    expect(seen).toEqual([{ key: 'Enter', metaKey: false, sessionId: SESSION }])
    expect(onSubmit).not.toHaveBeenCalled()
    expect(composerPlainText(editor)).toBe('hello seam')
  })

  it('declining leaves the built-in Enter send intact', async () => {
    claimKeydown('seam-decline', () => false)

    const { editor, onSubmit } = mount()

    await type(editor, 'hello')
    await pressEnter(editor)

    expect(onSubmit).toHaveBeenCalledTimes(1)
  })

  it('offers Ctrl/Cmd+Enter to the seam as well', async () => {
    const seen: string[] = []

    claimKeydown('seam-mod', ctx => {
      seen.push(`${ctx.event.metaKey ? 'cmd+' : ''}${ctx.event.ctrlKey ? 'ctrl+' : ''}${ctx.event.key}`)

      return true
    })

    const { editor, onSubmit } = mount()

    await type(editor, 'queued follow-up')
    await pressEnter(editor, { metaKey: true })

    expect(seen).toEqual(['cmd+Enter'])
    expect(onSubmit).not.toHaveBeenCalled()
  })

  it('host.composer.insertText with mode caret inserts a newline at the caret', async () => {
    const { editor } = mount()

    await type(editor, 'line one')

    await act(async () => {
      await expect(composerHost.insertText(null, '\n', { mode: 'caret' })).resolves.toBe(true)
    })
    await settle(50)

    expect(composerPlainText(editor)).toBe('line one\n')
  })
})
