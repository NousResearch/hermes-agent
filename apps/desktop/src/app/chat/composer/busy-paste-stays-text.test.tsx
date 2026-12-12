// @vitest-environment jsdom
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $busyInputConfig, type BusyInputMode, busyInputOwnerKey } from '@/store/busy-input-mode'
import { clearComposerDraft, clearSessionDraft, freshDraftScope, mainComposerScope } from '@/store/composer'
import { endReplyPause, markReplyPaused } from '@/store/paused-replies'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'

import { BUSY_PASTE_INLINE_MAX_CHARS, LARGE_PASTE_ATTACHMENT_THRESHOLD } from './large-paste'
import { composerPlainText, RICH_INPUT_SLOT } from './rich-editor'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

afterEach(cleanup)

// A steer carries text only: with an attachment chip in the composer, Enter
// during a running turn queues the whole payload for the next turn instead.
// So when a busy Enter would steer, a large paste must stay text (up to a
// bound); in interrupt/queue mode, or on an idle composer, it still becomes a
// chip. Driven through the real ChatBar paste handler, with the fake clipboard
// shape paste-url-is-text uses.
const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

function Harness({ busy, onAttachPastedText }: { busy: boolean; onAttachPastedText: (text: string) => boolean }) {
  const runtime = useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: busy,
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
            onAttachPastedText={onAttachPastedText}
            onCancel={vi.fn()}
            onSteer={vi.fn(async () => true)}
            onSubmit={vi.fn(async () => true)}
            sessionId="paste-session"
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

function pasteInto(editor: HTMLElement, text: string) {
  Object.defineProperty(editor, 'isContentEditable', { configurable: true, value: true })
  editor.focus()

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
}

function setBusyMode(mode: BusyInputMode) {
  $activeGatewayProfile.set('default')
  $connection.set({ mode: 'local', wsUrl: 'ws://localhost/api/ws' } as never)
  $gatewayState.set('open')
  $busyInputConfig.set({ owner: busyInputOwnerKey('', 'default'), connection: $connection.get(), mode })
}

function renderComposer(busy: boolean) {
  const onAttachPastedText = vi.fn(() => true)
  const { container } = render(<Harness busy={busy} onAttachPastedText={onAttachPastedText} />)
  const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

  return { editor, onAttachPastedText }
}

describe('a large paste during a running turn', () => {
  // Unmounting stashes the draft, so clear it before each test, not after.
  beforeEach(() => {
    clearSessionDraft(freshDraftScope())
    clearSessionDraft('paste-session')
    clearComposerDraft()
  })

  afterEach(() => {
    mainComposerScope.clear()
    $busyInputConfig.set(null)
    $connection.set(null)
    $gatewayState.set('closed')
  })

  const large = (marker: string) => `${marker} ${'x'.repeat(LARGE_PASTE_ATTACHMENT_THRESHOLD + 500)}`

  it('stays text in the composer when Enter would steer the live turn', () => {
    setBusyMode('steer')
    const { editor, onAttachPastedText } = renderComposer(true)

    pasteInto(editor, large('BUSY-MARKER'))

    expect(onAttachPastedText).not.toHaveBeenCalled()
    expect(composerPlainText(editor)).toContain('BUSY-MARKER')
  })

  it.each(['interrupt', 'queue'] as const)('becomes an attachment when a busy Enter would %s', mode => {
    setBusyMode(mode)
    const { editor, onAttachPastedText } = renderComposer(true)

    pasteInto(editor, large('MODE-MARKER'))

    expect(onAttachPastedText).toHaveBeenCalledOnce()
    expect(composerPlainText(editor)).not.toContain('MODE-MARKER')
  })

  it('becomes an attachment while the reply is paused (Enter queues)', () => {
    setBusyMode('steer')
    act(() => markReplyPaused('paste-session'))
    const { editor, onAttachPastedText } = renderComposer(true)

    pasteInto(editor, large('PAUSED-MARKER'))
    act(() => endReplyPause('paste-session'))

    expect(onAttachPastedText).toHaveBeenCalledOnce()
    expect(composerPlainText(editor)).not.toContain('PAUSED-MARKER')
  })

  it('becomes an attachment when the composer is idle', () => {
    setBusyMode('steer')
    const { editor, onAttachPastedText } = renderComposer(false)

    pasteInto(editor, large('IDLE-MARKER'))

    expect(onAttachPastedText).toHaveBeenCalledOnce()
    expect(composerPlainText(editor)).not.toContain('IDLE-MARKER')
  })

  it('becomes an attachment when the composer already holds one (Enter would queue)', () => {
    setBusyMode('steer')
    const { editor, onAttachPastedText } = renderComposer(true)

    act(() => {
      mainComposerScope.$attachments.set([
        { id: 'file:notes.txt', kind: 'file', label: 'notes.txt', path: '/tmp/notes.txt', refText: '@file:/tmp/notes.txt' }
      ] as never)
    })
    pasteInto(editor, large('WITH-CHIP-MARKER'))

    expect(onAttachPastedText).toHaveBeenCalledOnce()
    expect(composerPlainText(editor)).not.toContain('WITH-CHIP-MARKER')
  })

  it('still becomes an attachment past the inline bound', () => {
    setBusyMode('steer')
    const { editor, onAttachPastedText } = renderComposer(true)

    pasteInto(editor, `BOUND-MARKER ${'y'.repeat(BUSY_PASTE_INLINE_MAX_CHARS)}`)

    expect(onAttachPastedText).toHaveBeenCalledOnce()
    expect(composerPlainText(editor)).not.toContain('BOUND-MARKER')
  })

  it('bounds the whole draft, not each paste: a second paste past the bound attaches', () => {
    setBusyMode('steer')
    const { editor, onAttachPastedText } = renderComposer(true)
    const chunk = Math.floor(BUSY_PASTE_INLINE_MAX_CHARS * 0.6)

    pasteInto(editor, `FIRST-MARKER ${'a'.repeat(chunk)}`)
    expect(onAttachPastedText).not.toHaveBeenCalled()

    pasteInto(editor, `SECOND-MARKER ${'b'.repeat(chunk)}`)
    expect(onAttachPastedText).toHaveBeenCalledOnce()
    expect(composerPlainText(editor)).not.toContain('SECOND-MARKER')
  })

  it('becomes an attachment when the paste itself is a slash command on an empty draft', () => {
    setBusyMode('steer')
    const { editor, onAttachPastedText } = renderComposer(true)

    pasteInto(editor, `/compress ${large('SLASH-PASTE-MARKER')}`)

    expect(onAttachPastedText).toHaveBeenCalledOnce()
    expect(composerPlainText(editor)).not.toContain('SLASH-PASTE-MARKER')
  })

  it('becomes an attachment when a slash-command paste lands before existing text', () => {
    setBusyMode('steer')
    const { editor, onAttachPastedText } = renderComposer(true)

    pasteInto(editor, 'fix this')
    const range = editor.ownerDocument.createRange()
    range.setStart(editor, 0)
    range.collapse(true)
    window.getSelection()?.removeAllRanges()
    window.getSelection()?.addRange(range)
    pasteInto(editor, `/compress ${large('SLASH-FRONT-MARKER')}`)

    expect(onAttachPastedText).toHaveBeenCalledOnce()
    expect(composerPlainText(editor)).not.toContain('SLASH-FRONT-MARKER')
  })

  it('becomes an attachment when the draft is a slash command (Enter would run it)', () => {
    setBusyMode('steer')
    const { editor, onAttachPastedText } = renderComposer(true)

    pasteInto(editor, '/compress ')
    pasteInto(editor, large('SLASH-MARKER'))

    expect(onAttachPastedText).toHaveBeenCalledOnce()
    expect(composerPlainText(editor)).not.toContain('SLASH-MARKER')
  })
})
