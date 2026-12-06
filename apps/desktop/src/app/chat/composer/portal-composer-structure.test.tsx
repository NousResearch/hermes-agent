// @vitest-environment jsdom
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $approvalModes } from '@/store/approval-mode'
import { setInterfaceMode } from '@/store/interface-mode'
import { $shellChoice } from '@/store/shell-variant'

import { PortalComposer } from './portal/portal-composer'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: true, active: false }
}

function useRuntime() {
  return useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: false,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })
}

function Harness() {
  const runtime = useRuntime()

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
            sessionId="rt-1"
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

function renderPortal() {
  $shellChoice.set(true)

  return render(<Harness />)
}

beforeEach(() => {
  setInterfaceMode('advanced')
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  setInterfaceMode('simple')
  $approvalModes.set({})
})

describe('portal composer card structure (HADESK-378)', () => {
  it('renders no sub-row under the card in Engineer mode', () => {
    const { container } = renderPortal()
    const card = container.querySelector<HTMLElement>("[data-slot='composer-surface']")

    expect(card).toBeTruthy()
    // Engineer's folder and approval mode live in the bottom status bar, so nothing is
    // duplicated under the card: it stays a single 52–54px bar in the shell.
    expect(container.querySelector("[data-slot='portal-composer-engineer-row']")).toBeNull()
    expect(container.querySelector("[data-slot='portal-composer-simple-row']")).toBeNull()
    expect(container.querySelector('.portal-composer-meta')).toBeNull()
  })

  it('keeps the card to the queued line, chips and one add · field · tools lane', () => {
    const { container } = renderPortal()
    const card = container.querySelector<HTMLElement>("[data-slot='composer-surface']")

    for (const slot of [
      'composer-leading-actions',
      'composer-tools',
      'composer-trailing-actions',
      'composer-rich-input'
    ]) {
      expect(card!.querySelector(`[data-slot='${slot}']`)).toBeTruthy()
    }

    // The sub-row slots are NOT in there.
    expect(card!.querySelector("[data-slot='portal-composer-engineer-row']")).toBeNull()
    expect(card!.querySelector("[data-slot='portal-composer-simple-row']")).toBeNull()
  })

  it('renders nothing under the card in Simple mode, even with approvals off', () => {
    setInterfaceMode('simple')
    $approvalModes.set({ default: 'off' })

    const { container } = renderPortal()
    const card = container.querySelector<HTMLElement>("[data-slot='composer-surface']")

    expect(card).toBeTruthy()
    // The card is the whole composer in both interface modes: no approvals chip,
    // no meta strip, no engineer row.
    expect(container.querySelector("[data-slot='portal-composer-engineer-row']")).toBeNull()
    expect(container.querySelector("[data-slot='portal-composer-simple-row']")).toBeNull()
    expect(container.querySelector('.portal-composer-meta')).toBeNull()
    expect(container.querySelector('.portal-approvals-off')).toBeNull()
  })

  it('renders nothing under the card in Simple mode while approvals are on', () => {
    setInterfaceMode('simple')
    $approvalModes.set({ default: 'smart' })

    const { container } = renderPortal()

    expect(container.querySelector("[data-slot='portal-composer-engineer-row']")).toBeNull()
    expect(container.querySelector("[data-slot='portal-composer-simple-row']")).toBeNull()
    expect(container.querySelector('.portal-composer-meta')).toBeNull()
  })
})

function DictatingComposer() {
  const runtime = useRuntime()

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <PortalComposer
            announce={() => {}}
            attachments={[]}
            autoSpeak={false}
            busy={false}
            canSteer={false}
            canSubmit
            composing={false}
            conversation={{
              active: false,
              levelStore: atom(0),
              muted: false,
              onEnd: vi.fn(),
              onStart: vi.fn(),
              onStopTurn: vi.fn(),
              onToggleMute: vi.fn(),
              status: 'idle'
            }}
            dictation={{
              activity: { elapsedSeconds: 2, levelStore: atom(0.4), status: 'recording' },
              cancel: vi.fn(),
              status: 'recording',
              stop: vi.fn(),
              stopAndSend: vi.fn()
            }}
            disabled={false}
            editorRef={{ current: null }}
            hasComposerPayload={false}
            input={<div contentEditable data-slot="composer-rich-input" role="textbox" />}
            model={{ canSwitch: false, model: 'm', provider: 'p' }}
            onDictate={vi.fn()}
            onInsertText={vi.fn()}
            onOpenUrlDialog={vi.fn()}
            onQueue={vi.fn()}
            onRemoveAttachment={vi.fn()}
            onStartConversation={vi.fn()}
            onSteer={vi.fn()}
            onStop={vi.fn()}
            onToggleAutoSpeak={vi.fn()}
            queuedOverlapsDrawer={false}
            queuedPrompts={[]}
            region={null}
            scopeKey="s"
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

describe('portal composer while dictating (HADESK-378)', () => {
  it('renders the strip alone: no `+` and no tool lane beside it', () => {
    const { container } = render(<DictatingComposer />)
    const body = container.querySelector<HTMLElement>("[data-slot='portal-composer-body']")

    expect(body?.hasAttribute('data-dictating')).toBe(true)
    expect(body?.hasAttribute('data-empty')).toBe(true)
    expect(container.querySelector('.portal-composer-add')).toBeNull()
    expect(container.querySelector('.portal-composer-tools')).toBeNull()
    expect(container.querySelector("[data-slot='portal-dictation-strip']")).toBeTruthy()
  })
})

describe('portal composer placeholder while a composition is active (HADESK-431)', () => {
  it('hides the cycling headline from compositionstart until an empty compositionend', async () => {
    const { container } = renderPortal()
    const editor = container.querySelector<HTMLElement>("[data-slot='composer-rich-input']")

    expect(editor?.textContent).toBe('')
    expect(container.querySelector("[data-slot='portal-composer-placeholder']")).toBeTruthy()

    fireEvent.compositionStart(editor!)
    await waitFor(() =>
      expect(container.querySelector("[data-slot='portal-composer-placeholder']")).toBeNull()
    )

    // Composition ended with nothing committed: the headline may return.
    fireEvent.compositionEnd(editor!)
    await waitFor(() =>
      expect(container.querySelector("[data-slot='portal-composer-placeholder']")).toBeTruthy()
    )
  })

  it('keeps the headline hidden when the composition commits text', async () => {
    const { container } = renderPortal()
    const editor = container.querySelector<HTMLElement>("[data-slot='composer-rich-input']")

    fireEvent.compositionStart(editor!)
    editor!.textContent = 'こんにちは'
    await waitFor(() =>
      expect(container.querySelector("[data-slot='portal-composer-placeholder']")).toBeNull()
    )

    // The preedit became real draft text; the field is no longer empty.
    fireEvent.compositionEnd(editor!)
    await waitFor(() =>
      expect(container.querySelector("[data-slot='portal-composer-placeholder']")).toBeNull()
    )
    expect(editor!.textContent).toBe('こんにちは')
  })
})
