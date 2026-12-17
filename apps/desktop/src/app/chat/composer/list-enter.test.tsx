// @vitest-environment jsdom
// Codex-composer list editing in the shared chat composer:
//  - typing `- ` / `* ` / `+ ` at the start of a line opens a bullet (`• `),
//  - Enter at the end of an item starts the next item (ordered numbers increment),
//  - Enter on an empty item leaves the list instead of submitting,
//  - Enter still sends outside a list, Shift+Enter/IME/paste stay untouched,
//  - `/`, `!` and `@` lines are never treated as lists, and
//  - the sent text is Markdown `- `, never the composer's bullet glyph.
import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { I18nProvider } from '@/i18n'
import { mainComposerScope } from '@/store/composer'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, setGatewayState, setSessionsLoading } from '@/store/session'
import { clearAllSessionStates } from '@/store/session-states'

import { composerPlainText, placeCaretAtOffset, RICH_INPUT_SLOT } from './rich-editor'
import type { ChatBarProps, ChatBarState } from './types'

import { ChatBar } from './index'

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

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
            onSteer={vi.fn(async () => true)}
            onSubmit={onSubmit}
            queueSessionKey="stored-list"
            sessionId="rt-list"
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

const settle = (ms = 0) => act(() => new Promise<void>(resolve => window.setTimeout(resolve, ms)))

function caretTo(editor: HTMLElement, offset: number) {
  placeCaretAtOffset(editor, offset)
}

function caretToEnd(editor: HTMLElement) {
  caretTo(editor, composerPlainText(editor).length)
}

async function mount() {
  const onSubmit = vi.fn<ChatBarProps['onSubmit']>(async () => true)
  const rendered = render(<Harness onSubmit={onSubmit} />)
  const editor = rendered.container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

  // jsdom does not make contenteditable focusable like Chromium does.
  editor.tabIndex = 0
  await act(async () => {
    editor.focus()
  })
  await settle(50)

  return { editor, onSubmit, rendered }
}

/** Put text in the editor and let the composer take it in, as typing would. */
async function type(editor: HTMLElement, text: string) {
  await act(async () => {
    editor.textContent = text
    caretToEnd(editor)
    fireEvent.input(editor)
  })
  await settle(50)
}

async function pressKey(editor: HTMLElement, key: string, init: Record<string, unknown> = {}) {
  await act(async () => {
    fireEvent.keyDown(editor, { key, ...init })
  })
  await settle(50)
}

const pressEnter = (editor: HTMLElement) => pressKey(editor, 'Enter')

async function typeMarkerWithSpace(editor: HTMLElement, marker: string) {
  await type(editor, marker)
  await pressKey(editor, ' ')
}

async function clickSend(editor: HTMLElement) {
  await act(async () => {
    fireEvent.submit(editor.closest('form')!)
  })
  await settle(50)
}

beforeEach(() => {
  window.localStorage.clear()
  setSessionsLoading(false)
  setGatewayState('open')
  $connection.set({ mode: 'local', wsUrl: 'ws://localhost/api/ws?native_dial=unminted' } as HermesConnection)
})

afterEach(() => {
  cleanup()
  mainComposerScope.clear()
  clearAllSessionStates()
  $activeGatewayProfile.set('default')
  $connection.set(null)
  setGatewayState('idle')
  setSessionsLoading(true)
  window.localStorage.clear()
})

describe('typed list markers', () => {
  it.each([
    ['-', '• '],
    ['*', '• '],
    ['+', '• ']
  ])('turns %j plus a space into a bullet', async (marker, bullet) => {
    const { editor } = await mount()

    await typeMarkerWithSpace(editor, marker)

    expect(composerPlainText(editor)).toBe(bullet)
  })

  it('undoes a marker conversion back to the typed Markdown', async () => {
    const { editor } = await mount()

    await typeMarkerWithSpace(editor, '-')
    expect(composerPlainText(editor)).toBe('• ')

    await pressKey(editor, 'z', { metaKey: true })

    expect(composerPlainText(editor)).toBe('-')
  })

  it('leaves a literal marker in the middle of a word', async () => {
    const { editor } = await mount()

    await type(editor, '-abc')
    caretTo(editor, 1)
    await pressKey(editor, ' ')

    expect(composerPlainText(editor)).toBe('-abc')
  })

  it('leaves an ordered marker literal and continues it on Enter', async () => {
    const { editor, onSubmit } = await mount()

    await type(editor, '3. first')
    await pressEnter(editor)

    expect(composerPlainText(editor)).toBe('3. first\n4. ')
    expect(onSubmit).not.toHaveBeenCalled()
  })

  it('accepts a typed Unicode bullet as a bullet item', async () => {
    const { editor, onSubmit } = await mount()

    await type(editor, '• first')
    await pressEnter(editor)

    expect(composerPlainText(editor)).toBe('• first\n• ')
    expect(onSubmit).not.toHaveBeenCalled()
  })
})

describe('Enter inside a list', () => {
  it('starts the next bullet at the end of an item', async () => {
    const { editor, onSubmit } = await mount()

    await type(editor, '• first')
    await pressEnter(editor)

    expect(composerPlainText(editor)).toBe('• first\n• ')
    expect(onSubmit).not.toHaveBeenCalled()
  })

  it('starts the next marker for a `*` list', async () => {
    const { editor, onSubmit } = await mount()

    await type(editor, '* first')
    await pressEnter(editor)

    expect(composerPlainText(editor)).toBe('* first\n* ')
    expect(onSubmit).not.toHaveBeenCalled()
  })

  it('leaves an empty item without submitting, and Enter then sends from prose', async () => {
    const { editor, onSubmit } = await mount()

    await type(editor, '• first\n• ')
    await pressEnter(editor)

    expect(composerPlainText(editor)).toBe('• first\n')
    expect(onSubmit).not.toHaveBeenCalled()

    await pressEnter(editor)

    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(onSubmit.mock.calls[0]?.[0]).toBe('- first\n')
    expect(composerPlainText(editor)).toBe('')
  })

  it('ignores a repeated (held) Enter so leaving a list cannot send', async () => {
    const { editor, onSubmit } = await mount()

    await type(editor, '• first\n• ')
    await pressKey(editor, 'Enter', { repeat: true })

    expect(composerPlainText(editor)).toBe('• first\n• ')
    expect(onSubmit).not.toHaveBeenCalled()

    await pressEnter(editor)

    expect(composerPlainText(editor)).toBe('• first\n')
    expect(onSubmit).not.toHaveBeenCalled()
  })

  it('does not split a list item while an IME composition owns Enter', async () => {
    const { editor, onSubmit } = await mount()

    await type(editor, '• first')
    await pressKey(editor, 'Enter', { isComposing: true })

    expect(composerPlainText(editor)).toBe('• first')
    expect(onSubmit).not.toHaveBeenCalled()
  })

  it('leaves Shift+Enter as a plain newline', async () => {
    const { editor, onSubmit } = await mount()

    await type(editor, '• first')

    let event: KeyboardEvent | undefined

    await act(async () => {
      editor.addEventListener(
        'keydown',
        native => {
          event = native
        },
        { capture: true, once: true }
      )
      fireEvent.keyDown(editor, { key: 'Enter', shiftKey: true })
    })
    await settle(50)

    expect(event?.defaultPrevented).toBe(false)
    expect(composerPlainText(editor)).toBe('• first')
    expect(onSubmit).not.toHaveBeenCalled()
  })

  it('sends the list as Markdown from the Send button', async () => {
    const { editor, onSubmit } = await mount()

    await type(editor, '• first')
    await clickSend(editor)

    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(onSubmit.mock.calls[0]?.[0]).toBe('- first')
  })
})

describe('Enter outside a list still sends', () => {
  it.each([
    ['hello world', 'hello world'],
    ['/model sonnet', '/model sonnet'],
    ['!ls -la', '!ls -la'],
    ['@alice can you look', '@alice can you look']
  ])('%j sends instead of continuing a list', async (text, sent) => {
    const { editor, onSubmit } = await mount()

    await type(editor, text)
    await pressEnter(editor)

    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(onSubmit.mock.calls[0]?.[0]).toBe(sent)
  })
})
