// @vitest-environment jsdom
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import { I18nProvider } from '@/i18n'
import { clearSessionDraft, mainComposerScope } from '@/store/composer'

import { COMPOSER_AREAS } from './contrib'
import { RICH_INPUT_SLOT } from './rich-editor'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

afterEach(() => {
  cleanup()
  mainComposerScope.clear()
  clearSessionDraft('chat')
})

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

function Harness() {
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
            onSubmit={vi.fn(async () => true)}
            sessionId="chat"
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

async function openComposer() {
  const { container } = render(<Harness />)
  const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

  // jsdom does not make contenteditable focusable like Chromium does.
  editor.tabIndex = 0

  await act(async () => {
    editor.focus()
  })

  return editor
}

function offer(options: string[], sessionId = 'chat') {
  return registry.register({
    id: 'choices',
    area: COMPOSER_AREAS.tabSuggestions,
    data: { resolve: () => ({ sessionId, options, key: 'turn' }) }
  })
}

describe('composer Tab suggestions', () => {
  it.each([['one'], ['one', 'two', 'three']])('cycles from %s back to an empty draft', async (...options) => {
    const editor = await openComposer()
    const remove = offer(options)
    try {
      for (const text of [...options, '']) {
        expect(fireEvent.keyDown(editor, { key: 'Tab' })).toBe(false)
        expect(editor.textContent).toBe(text)
      }
      // Let the browser move focus instead of starting another pass.
      expect(fireEvent.keyDown(editor, { key: 'Tab' })).toBe(true)
      expect(editor.textContent).toBe('')
      await act(async () => {
        editor.blur()
        editor.focus()
      })
      expect(fireEvent.keyDown(editor, { key: 'Tab' })).toBe(false)
      expect(editor.textContent).toBe('one')
      editor.textContent = 'my edit'
      fireEvent.input(editor)
      expect(fireEvent.keyDown(editor, { key: 'Tab' })).toBe(true)
      expect(editor.textContent).toBe('my edit')
      editor.textContent = ''
      fireEvent.input(editor)
      expect(fireEvent.keyDown(editor, { key: 'Tab' })).toBe(false)
      expect(editor.textContent).toBe('one')
    } finally {
      remove()
    }
  })

  it.each([['one'], ['one', 'two', 'three']])('walks backward from the last choice (%s)', async (...options) => {
    const editor = await openComposer()
    const remove = offer(options)
    const tab = (shiftKey: boolean) => fireEvent.keyDown(editor, { key: 'Tab', shiftKey })
    try {
      for (const text of [...options].reverse().concat('')) {
        expect(tab(true)).toBe(false)
        expect(editor.textContent).toBe(text)
      }
      expect(tab(true)).toBe(true)
      await act(async () => {
        editor.blur()
        editor.focus()
      })
      expect(tab(true)).toBe(false)
      expect(editor.textContent).toBe(options.at(-1))
      expect(tab(false)).toBe(false)
      expect(editor.textContent).toBe('')
      expect(tab(true)).toBe(false)
      expect(editor.textContent).toBe(options.at(-1))
    } finally {
      remove()
    }
  })

  it('reverses direction without restarting or replacing an edit', async () => {
    const editor = await openComposer()
    const remove = offer(['one', 'two', 'three'])
    try {
      for (const [shiftKey, text] of [
        [false, 'one'],
        [false, 'two'],
        [true, 'one'],
        [false, 'two']
      ] as const) {
        expect(fireEvent.keyDown(editor, { key: 'Tab', shiftKey })).toBe(false)
        expect(editor.textContent).toBe(text)
      }
      editor.textContent = 'changed'
      fireEvent.input(editor)
      expect(fireEvent.keyDown(editor, { key: 'Tab', shiftKey: true })).toBe(true)
      expect(editor.textContent).toBe('changed')
    } finally {
      remove()
    }
  })

  it('does not replace a draft after the provider changes or the same text is retyped', async () => {
    const editor = await openComposer()
    const remove = offer(['one', 'two'])
    fireEvent.keyDown(editor, { key: 'Tab' })
    expect(editor.textContent).toBe('one')
    remove()
    const dispose = offer(['one', 'three'])
    try {
      expect(fireEvent.keyDown(editor, { key: 'Tab' })).toBe(true)
      editor.textContent = ''
      fireEvent.input(editor)
      fireEvent.keyDown(editor, { key: 'Tab' })
      expect(editor.textContent).toBe('one')
      fireEvent.input(editor)
      expect(fireEvent.keyDown(editor, { key: 'Tab' })).toBe(true)
      expect(editor.textContent).toBe('one')
    } finally {
      dispose()
    }
  })

  it('leaves navigation, composition and unrelated sessions alone', async () => {
    const editor = await openComposer()
    expect(fireEvent.keyDown(editor, { key: 'Tab' })).toBe(true)
    const remove = offer(['other'], 'other')
    expect(fireEvent.keyDown(editor, { key: 'Tab' })).toBe(true)
    remove()
    const dispose = offer(['one'])
    for (const flags of [
      { altKey: true },
      { ctrlKey: true, shiftKey: true },
      { ctrlKey: true },
      { isComposing: true },
      { keyCode: 229 }
    ]) {
      expect(fireEvent.keyDown(editor, { key: 'Tab', ...flags })).toBe(true)
    }
    dispose()
    expect(editor.textContent).toBe('')
  })
})
