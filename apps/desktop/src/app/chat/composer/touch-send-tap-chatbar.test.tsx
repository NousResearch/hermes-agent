// @vitest-environment jsdom
// End-to-end half of #167389: a touch tap on the composer's Send button, with
// no click at all, must still reach the form's submit — the same path Enter
// takes. The tight button-level tests (touch-send-tap.test.tsx) cover the
// dedupe and the Stop-slot guard; this one proves the real composer form,
// its pointerdown draft sync and submitDraft agree.
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { mainComposerScope } from '@/store/composer'
import { setReactionsEnabled } from '@/store/reactions-enabled'

import { RICH_INPUT_SLOT } from './rich-editor'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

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
            onSteer={vi.fn(async () => true)}
            onSubmit={onSubmit}
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

beforeEach(() => {
  setReactionsEnabled(true)
  vi.stubGlobal(
    'fetch',
    vi.fn(
      async () => new Response('[]', { headers: { 'content-type': 'application/json' } })
    )
  )
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
})

afterEach(() => {
  cleanup()
  mainComposerScope.clear()
  setReactionsEnabled(false)
  window.document.documentElement.removeAttribute('data-hermes-desktop-host')
  vi.unstubAllGlobals()
})

describe('composer Send from a touch tap with no click (#167389)', () => {
  it('submits the typed draft once', async () => {
    const onSubmit = vi.fn(async (_text: string) => true)
    const { container } = render(<Harness onSubmit={onSubmit} />)
    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

    // jsdom does not make contenteditable focusable like Chromium does.
    editor.tabIndex = 0

    await act(async () => {
      editor.focus()
      editor.textContent = 'hello'
      fireEvent.input(editor)
    })

    await waitFor(() =>
      expect(container.querySelector('button[type="submit"]:not([disabled])')).not.toBeNull()
    )

    const send = container.querySelector<HTMLButtonElement>('button[type="submit"]')!

    const tap = { clientX: 10, clientY: 10, isPrimary: true, pointerId: 1, pointerType: 'touch' }

    await act(async () => {
      fireEvent.pointerDown(send, tap)
      fireEvent.pointerUp(send, tap)
    })

    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1))
    expect(onSubmit.mock.calls[0][0]).toBe('hello')
  })
})
