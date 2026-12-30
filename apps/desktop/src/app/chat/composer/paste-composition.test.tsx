// @vitest-environment jsdom
// Regression for #179701: a Ctrl+V while a Japanese IME composition is
// uncommitted must NOT self-insert — the app's own DOM insert mid-composition
// breaks the TSF composition, which then commits the *pasted* text in place of
// the user's preedit (net 2× copies + lost preedit, deterministic on
// Windows). The fix guards the text path on `composingRef.current` and lets
// the browser's native paste land; `compositionend`'s flushCompositionToDraft
// already syncs the DOM into the draft.
//
// Shape follows paste-url-is-text.test.tsx (real ChatBar, pinned
// isContentEditable, fake DataTransfer) and paste-batch-images.test.tsx
// (fake clipboard files with items/getAsFile).
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import {
  $composerDraft,
  clearSessionDraft,
  freshDraftScope,
  mainComposerScope,
  stashedDraftScopes
} from '@/store/composer'

import { composerPlainText, RICH_INPUT_SLOT } from './rich-editor'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

afterEach(cleanup)

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

function Harness({ onAttachDroppedItems }: { onAttachDroppedItems?: (items: unknown) => Promise<boolean> } = {}) {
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
            onAttachDroppedItems={onAttachDroppedItems}
            onCancel={vi.fn()}
            onSubmit={vi.fn(async () => true)}
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

function renderComposer(props: Parameters<typeof Harness>[0] = {}) {
  // A prior test's draft must never bleed into the next editor's initial DOM
  // (the live text atom AND the persisted per-scope draft stash).
  $composerDraft.set('')
  clearSessionDraft(freshDraftScope()) // the no-sessionId ChatBar drafts land here; stashedDraftScopes() excludes it
  for (const scope of stashedDraftScopes()) {
    clearSessionDraft(scope)
  }
  mainComposerScope.clear()
  const view = render(<Harness {...props} />)
  const editor = view.container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

  // jsdom does not implement isContentEditable; without this the app's
  // window-level paste router treats the target as page chrome (siblings pin it too).
  Object.defineProperty(editor, 'isContentEditable', { configurable: true, value: true })
  editor.focus()

  return editor
}

function pasteText(editor: HTMLElement, text: string) {
  const event = new Event('paste', { bubbles: true, cancelable: true }) as ClipboardEvent

  Object.defineProperty(event, 'clipboardData', {
    value: {
      getData: (type: string) => (type === 'text' || type === 'text/plain' ? text : ''),
      files: [],
      items: []
    }
  })

  act(() => {
    fireEvent(editor, event)
  })

  return event
}

function pasteImage(editor: HTMLElement) {
  const file = new File(['clip'], 'clip.png', { type: 'image/png' })
  const event = new Event('paste', { bubbles: true, cancelable: true }) as ClipboardEvent

  Object.defineProperty(event, 'clipboardData', {
    value: {
      files: { length: 1, item: () => file },
      getData: () => '',
      items: [{ kind: 'file', type: file.type, getAsFile: () => file }]
    }
  })

  act(() => {
    fireEvent(editor, event)
  })

  return event
}

describe('paste during an uncommitted IME composition (#179701)', () => {
  afterEach(() => {
    mainComposerScope.clear()
  })

  it('control: with no composition, paste inserts exactly once and is prevented', () => {
    const editor = renderComposer()

    const event = pasteText(editor, 'UNIQUE-CTL')

    expect(event.defaultPrevented).toBe(true)
    expect(composerPlainText(editor)).toBe('UNIQUE-CTL')
  })

  it('does not self-insert text and leaves the paste event un-prevented while composing', () => {
    const editor = renderComposer()

    // The guard only needs the composition to be live; the preedit itself is
    // written by the real IME, which jsdom has — startComposition stands in.
    fireEvent.compositionStart(editor)

    const event = pasteText(editor, 'UNIQUE-IME')

    // The app must NOT run its own insertion (that is what doubled the text)…
    expect(composerPlainText(editor)).toBe('')
    // …and must not swallow the default action: the native paste is the carrier.
    expect(event.defaultPrevented).toBe(false)
  })

  it('still consumes a pasted file through the file path while composing (guard sits after it)', () => {
    // The file path runs BEFORE the composition guard: a file/blob paste is
    // preventDefault'd and returns there, exactly as with no composition.
    // (The attach callback itself is invisible in jsdom — osDropStaging()
    // requires the desktop bridge; the mid-composition attach round-trip is a
    // manual check, see the PR brief.)
    const attach = vi.fn().mockResolvedValue(true)
    const editor = renderComposer({ onAttachDroppedItems: attach })

    fireEvent.compositionStart(editor)
    const event = pasteImage(editor)

    expect(event.defaultPrevented).toBe(true)
  })

  it('inserts normally again after the composition ends', () => {
    const editor = renderComposer()

    fireEvent.compositionStart(editor)
    fireEvent.compositionEnd(editor, { data: '' })

    const event = pasteText(editor, 'UNIQUE-AFTER')

    expect(event.defaultPrevented).toBe(true)
    // The ended empty composition leaves a trailing break in the DOM; the
    // invariant under test is the text and its count, not serializer whitespace.
    expect(composerPlainText(editor).trim()).toBe('UNIQUE-AFTER')
  })
})
