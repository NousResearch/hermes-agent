// @vitest-environment jsdom
// The Enter mode through the real composer; the key table itself is in enter-key-mode.test.ts.
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { mainComposerScope } from '@/store/composer'
import { $composerEnterSends } from '@/store/composer-prefs'

import { RICH_INPUT_SLOT } from './rich-editor'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

function Harness({ busy, onSteer, onSubmit }: Pick<ComponentProps<typeof ChatBar>, 'busy' | 'onSteer' | 'onSubmit'>) {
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
            busy={busy}
            disabled={false}
            gateway={null}
            onCancel={vi.fn()}
            onSteer={onSteer}
            onSubmit={onSubmit}
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

const insertLineBreak = vi.fn(() => true)

/** Press Enter in a composer holding `text`. */
async function pressEnter(text: string, keys: { metaKey?: boolean; shiftKey?: boolean } = {}, busy = false) {
  const onSubmit = vi.fn(async (_text: string) => true)
  const onSteer = vi.fn(async (_text: string, _mode?: string) => true)
  const { container } = render(<Harness busy={busy} onSteer={onSteer} onSubmit={onSubmit} />)
  const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

  await act(async () => {
    editor.textContent = text
    fireEvent.input(editor)
    fireEvent.keyDown(editor, { key: 'Enter', ...keys })
  })

  const calls = { broke: insertLineBreak.mock.calls.length, steered: onSteer.mock.calls[0]?.slice(0, 2), sent: onSubmit.mock.calls[0]?.[0] }
  cleanup()
  mainComposerScope.clear()
  insertLineBreak.mockClear()

  return calls
}

beforeEach(() => {
  vi.stubGlobal('fetch', vi.fn(async () => new Response('[]', { headers: { 'content-type': 'application/json' } })))
  // jsdom has no editing commands; the composer's newline is Chromium's own.
  Object.defineProperty(window.document, 'execCommand', { configurable: true, value: insertLineBreak })
})

afterEach(() => {
  cleanup()
  mainComposerScope.clear()
  $composerEnterSends.set(true)
  Reflect.deleteProperty(window.document, 'execCommand')
  vi.unstubAllGlobals()
})

describe('composer Enter mode', () => {
  it('sends with Enter by default, and with Cmd/Ctrl+Enter once Enter is a new line', async () => {
    expect(await pressEnter('hello')).toEqual({ broke: 0, sent: 'hello', steered: undefined })

    $composerEnterSends.set(false)
    expect(await pressEnter('hello')).toEqual({ broke: 1, sent: undefined, steered: undefined })
    expect(await pressEnter('hello', { metaKey: true })).toEqual({ broke: 0, sent: 'hello', steered: undefined })
  })

  it('steers a running reply with Shift+Enter once Enter is a new line', async () => {
    $composerEnterSends.set(false)
    expect(await pressEnter('nudge', { shiftKey: true }, true)).toEqual({ broke: 0, sent: undefined, steered: ['nudge', 'steer'] })
  })
})
