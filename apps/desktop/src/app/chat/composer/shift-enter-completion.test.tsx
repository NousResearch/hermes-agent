// @vitest-environment jsdom
// Shift+Enter is the composer's newline. With a completion list open it must reach the editor,
// not pick the highlighted row — `acceptsTriggerCompletion` has to ignore a shifted Enter/Space
// the way the composer's own Enter handler does.
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { act, cleanup, createEvent, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { mainComposerScope } from '@/store/composer'
import { setReactionsEnabled } from '@/store/reactions-enabled'

import { composerPlainText, RICH_INPUT_SLOT } from './rich-editor'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

// The bundled emoji index the `:` list reads, cut down to one entry.
const EMOJI_DATA = [{ emoji: '😄', hexcode: '1F604', label: 'grinning face with smiling eyes', tags: ['smile'] }]
const EMOJI_CODES = { '1F604': ['smile'] }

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
            onSteer={vi.fn(async () => true)}
            onSubmit={onSubmit}
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

function caretToEnd(editor: HTMLElement) {
  const range = window.document.createRange()
  range.selectNodeContents(editor)
  range.collapse(false)
  const selection = window.getSelection()
  selection?.removeAllRanges()
  selection?.addRange(range)
}

/** Type `text` into a focused, empty composer and wait for the completion list it opens. */
async function openEmojiList(text: string) {
  const onSubmit = vi.fn(async (_text: string) => true)
  const { container } = render(<Harness onSubmit={onSubmit} />)
  const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

  // jsdom does not make contenteditable focusable like Chromium does.
  editor.tabIndex = 0

  await act(async () => {
    editor.focus()
    editor.textContent = text
    caretToEnd(editor)
    fireEvent.input(editor)
    fireEvent.keyUp(editor, { key: text.at(-1) })
  })

  await vi.waitFor(() => expect(container.querySelector('[role="listbox"] button')).not.toBeNull(), {
    timeout: 10_000
  })

  return { container, editor, onSubmit }
}

// The engine signal is `isWebKitEngine` (the `AppleWebKit/` token, not the vendor string); jsdom
// ships Chromium's frozen 537.36, so this file tests the Chromium path and the WebKit case pins a
// Safari user agent (the rest of the WebKit coverage is webkit-shift-enter.test.tsx).
const CHROMIUM_UA =
  'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36'
const SAFARI_UA =
  'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15'
const originalUserAgent = Object.getOwnPropertyDescriptor(window.navigator, 'userAgent')

beforeEach(() => {
  Object.defineProperty(window.navigator, 'userAgent', { configurable: true, value: CHROMIUM_UA })
  setReactionsEnabled(true)
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)

      return new Response(JSON.stringify(url.includes('shortcodes') ? EMOJI_CODES : EMOJI_DATA), {
        headers: { 'content-type': 'application/json' }
      })
    })
  )
})

afterEach(() => {
  cleanup()
  mainComposerScope.clear()
  setReactionsEnabled(false)
  window.document.documentElement.removeAttribute('data-hermes-desktop-host')
  if (originalUserAgent) {
    Object.defineProperty(window.navigator, 'userAgent', originalUserAgent)
  } else {
    delete (window.navigator as { userAgent?: string }).userAgent
  }
  vi.unstubAllGlobals()
})

describe('Shift+Enter with a completion list open', () => {
  it('leaves the newline to the editor instead of taking the highlighted row', async () => {
    const { container, editor } = await openEmojiList('hello :smi')

    const shiftEnter = createEvent.keyDown(editor, { key: 'Enter', shiftKey: true })
    fireEvent(editor, shiftEnter)

    expect(shiftEnter.defaultPrevented).toBe(false)
    expect(composerPlainText(editor)).toBe('hello :smi')
    expect(container.querySelector('[data-slot="composer-completion-drawer"]')).not.toBeNull()

    // Plain Enter still takes the highlighted row.
    fireEvent.keyDown(editor, { key: 'Enter' })
    expect(composerPlainText(editor)).toContain('😄')
  })

  it('leaves Shift+Space to the editor', async () => {
    const { editor } = await openEmojiList('hello :smi')

    const shiftSpace = createEvent.keyDown(editor, { key: ' ', shiftKey: true })
    fireEvent(editor, shiftSpace)

    expect(shiftSpace.defaultPrevented).toBe(false)
    expect(composerPlainText(editor)).toBe('hello :smi')
  })

  it('on WebKit inserts a line break instead of taking the row', async () => {
    Object.defineProperty(window.navigator, 'userAgent', { configurable: true, value: SAFARI_UA })
    const { editor } = await openEmojiList('hello :smi')

    const shiftEnter = createEvent.keyDown(editor, { key: 'Enter', shiftKey: true })
    fireEvent(editor, shiftEnter)

    expect(shiftEnter.defaultPrevented).toBe(true)
    expect(composerPlainText(editor)).toContain('\n')
    expect(composerPlainText(editor)).not.toContain('😄')
  })
})
