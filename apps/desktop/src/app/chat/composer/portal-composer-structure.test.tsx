// @vitest-environment jsdom
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { useLayoutEffect } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $approvalModes } from '@/store/approval-mode'
import { setInterfaceMode } from '@/store/interface-mode'
import { $gatewayState } from '@/store/session'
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

function Harness({ disabled = false, sessionId = 'rt-1' }: { disabled?: boolean; sessionId?: string }) {
  const runtime = useRuntime()

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <ChatBar
            busy={false}
            disabled={disabled}
            gateway={null}
            onCancel={vi.fn()}
            onSubmit={vi.fn(async () => true)}
            sessionId={sessionId}
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

function renderPortal(sessionId = 'rt-1') {
  $shellChoice.set(true)

  return render(<Harness sessionId={sessionId} />)
}

beforeEach(() => {
  setInterfaceMode('advanced')
})

afterEach(() => {
  cleanup()
  $gatewayState.set('idle')
  $shellChoice.set(null)
  setInterfaceMode('simple')
  $approvalModes.set({})
  $gatewayState.set('idle')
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

  it('renders the amber `Approvals off` chip outside the card in Simple mode', async () => {
    setInterfaceMode('simple')
    $approvalModes.set({ 'local::default': 'off' })

    const { container } = renderPortal()
    const card = container.querySelector<HTMLElement>("[data-slot='composer-surface']")
    const chip = container.querySelector<HTMLElement>('.portal-approvals-off')

    expect(card).toBeTruthy()
    // The card itself stays a single 52–54px bar; the warning sits under it, outside the card.
    expect(container.querySelector("[data-slot='portal-composer-engineer-row']")).toBeNull()
    expect(container.querySelector('.portal-composer-meta')).toBeNull()
    expect(chip).toBeTruthy()
    expect(card!.contains(chip)).toBe(false)
    expect(chip!.textContent).toContain('Approvals off')
    expect(chip!.getAttribute('data-testid')).toBe('composer-approval-pill')

    $gatewayState.set('open')
    fireEvent.pointerDown(chip!, { button: 0, ctrlKey: false })
    expect(await screen.findByRole('menuitemradio', { name: /Manual/i })).toBeTruthy()
  })

  it('keeps a Simple-mode warning while the agent gateway is down and its mode is unread', () => {
    // No socket is open in this harness: an agent once read as Off whose gateway dropped must
    // not lose its warning to an assumed Smart.
    setInterfaceMode('simple')
    $approvalModes.set({})

    const { container } = renderPortal()
    const chip = container.querySelector<HTMLElement>('.portal-approvals-off')

    expect(chip).toBeTruthy()
    expect(chip!.textContent).toContain('Approvals unknown')
  })

  it('renders nothing under the card in Simple mode while approvals are on', () => {
    setInterfaceMode('simple')
    $approvalModes.set({ 'local::default': 'smart' })

    const { container } = renderPortal()

    expect(container.querySelector("[data-slot='portal-composer-engineer-row']")).toBeNull()
    expect(container.querySelector("[data-slot='portal-composer-simple-row']")).toBeNull()
    expect(container.querySelector('.portal-composer-meta')).toBeNull()
    expect(container.querySelector('.portal-approvals-off')).toBeNull()
  })
})

function DictatingComposer({
  disabled = false,
  draft = '',
  onDictate = vi.fn(),
  partial,
  status = 'recording'
}: {
  disabled?: boolean
  draft?: string
  onDictate?: () => void
  partial?: string
  status?: 'idle' | 'recording' | 'transcribing'
}) {
  const runtime = useRuntime()

  useLayoutEffect(() => {
    runtime.thread.composer.setText(draft)
  }, [draft, runtime])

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
              micLevelStore: atom(0),
              wordsStore: atom(''),
              muted: false,
              onEnd: vi.fn(),
              onStart: vi.fn(),
              onStopTurn: vi.fn(),
              onToggleMute: vi.fn(),
              status: 'idle'
            }}
            dictation={{
              activity: { elapsedSeconds: 2, levelStore: atom(0.4), partial, status },
              cancel: vi.fn(),
              status,
              stop: vi.fn(),
              stopAndSend: vi.fn()
            }}
            disabled={disabled}
            editorRef={{ current: null }}
            hasComposerPayload={false}
            input={
              <div contentEditable data-slot="composer-rich-input" role="textbox" suppressContentEditableWarning>
                {draft}
              </div>
            }
            model={{ canSwitch: false, model: 'm', provider: 'p' }}
            onDictate={onDictate}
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

describe('portal composer while dictating: one on/off switch', () => {
  it('keeps every control; the mic reads on, with its waveform, and no record/stop strip', () => {
    const { container } = render(<DictatingComposer />)
    const body = container.querySelector<HTMLElement>("[data-slot='portal-composer-body']")
    const mic = container.querySelector<HTMLElement>('.portal-composer-mic')

    expect(body?.hasAttribute('data-dictating')).toBe(true)
    expect(container.querySelector('.portal-composer-add')).toBeTruthy()
    expect(container.querySelector('.portal-composer-tools')).toBeTruthy()
    expect(container.querySelector("[aria-label='Talk to Hermes']")).toBeTruthy()
    expect(container.querySelector("[data-slot='portal-dictation-strip']")).toBeNull()
    expect(container.querySelector("[data-slot='portal-dictation-timer']")).toBeNull()
    expect(mic?.getAttribute('aria-pressed')).toBe('true')
    expect(mic?.getAttribute('aria-label')).toBe('Turn off dictation')
    expect(mic?.querySelector("[data-slot='portal-mic-waveform']")).toBeTruthy()
  })

  it('still turns recording off after the gateway disconnects', () => {
    const onDictate = vi.fn()
    const view = render(<DictatingComposer onDictate={onDictate} />)
    view.rerender(<DictatingComposer disabled onDictate={onDictate} />)

    fireEvent.click(screen.getByRole('button', { name: 'Turn off dictation' }))
    expect(onDictate).toHaveBeenCalledTimes(1)
  })

  it('reads off (no waveform) while the last words land in the draft', () => {
    const { container } = render(<DictatingComposer partial="three" status="transcribing" />)
    const mic = container.querySelector<HTMLElement>('.portal-composer-mic')

    expect(mic?.getAttribute('aria-pressed')).toBe('false')
    expect(mic?.getAttribute('aria-label')).toBe('Dictate')
    expect(mic?.querySelector("[data-slot='portal-mic-waveform']")).toBeNull()
  })
})

describe('portal composer live dictation transcript (HADESK-621)', () => {
  it('shows pending transcription after recording stops, even without partial words', () => {
    const view = render(<DictatingComposer />)
    const pending = () => view.container.querySelector<HTMLElement>("[data-slot='portal-dictation-pending']")
    expect(pending()?.textContent ?? '').toBe('')
    expect(view.container.querySelector("[data-slot='portal-mic-waveform']")).toBeTruthy()

    view.rerender(<DictatingComposer status="transcribing" />)
    expect(pending()?.getAttribute('role')).toBe('status')
    expect(pending()?.textContent).toBe('Transcribing')
    expect(pending()?.querySelector('svg.animate-spin')).toBeTruthy()
    expect(view.container.querySelector("[data-slot='portal-mic-waveform']")).toBeNull()
    expect(screen.getByRole('button', { name: 'Dictate' }).hasAttribute('disabled')).toBe(true)

    view.rerender(<DictatingComposer partial="three" status="transcribing" />)
    expect(screen.getByText('three')).toBeTruthy()
    expect(pending()?.textContent).toBe('Transcribing')

    view.rerender(<DictatingComposer draft="three" status="idle" />)
    expect(pending()?.textContent ?? '').toBe('')
    expect(view.container.querySelector("[data-slot='portal-dictation-transcript']")).toBeNull()
    expect(screen.getByRole('button', { name: 'Dictate' }).hasAttribute('disabled')).toBe(false)
  })

  it('shows no words pane while the engine streams nothing', () => {
    const { container } = render(<DictatingComposer />)

    expect(container.querySelector("[data-slot='portal-dictation-transcript']")).toBeNull()
  })

  it('leaves the draft in the editor above the live words and the words alone in the pane', async () => {
    const { container } = render(<DictatingComposer draft="Hi, can you summarize" partial="three?" />)
    const editor = container.querySelector<HTMLElement>("[data-slot='composer-rich-input']")
    const pane = container.querySelector<HTMLElement>("[data-slot='portal-dictation-transcript']")
    const tools = container.querySelector<HTMLElement>("[data-slot='composer-tools']")

    // The draft keeps the editor it was typed in — never a second copy inside the pane.
    expect(editor!.textContent).toBe('Hi, can you summarize')
    await waitFor(() => expect(container.querySelector('.portal-composer-body')!.hasAttribute('data-empty')).toBe(false))
    expect(editor!.compareDocumentPosition(pane!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(pane!.textContent).toBe('three?')
    // Between the draft and the controls, inside the same card.
    expect(pane!.compareDocumentPosition(tools!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(pane!.getAttribute('aria-live')).toBe('polite')
    expect(pane!.hasAttribute('data-live')).toBe(true)
  })

  it('grows with the hypothesis, settles on transcribe and leaves with the take', () => {
    const view = render(<DictatingComposer partial="three" />)

    view.rerender(<DictatingComposer partial="three four" />)

    const grown = view.container.querySelector<HTMLElement>("[data-slot='portal-dictation-transcript']")

    expect(grown!.textContent).toBe('three four')
    expect(grown!.querySelectorAll('.portal-dictation-transcript-word')).toHaveLength(2)

    // The stream stopped: the words stay, the reveal layer is dropped.
    view.rerender(<DictatingComposer partial="three four" status="transcribing" />)

    const settled = view.container.querySelector<HTMLElement>("[data-slot='portal-dictation-transcript']")

    expect(settled!.textContent).toBe('three four')
    expect(settled!.hasAttribute('data-live')).toBe(false)

    // The transcript took their place in the draft: the pane goes with the take.
    view.rerender(<DictatingComposer />)
    expect(view.container.querySelector("[data-slot='portal-dictation-transcript']")).toBeNull()
  })
})

describe('portal composer placeholder while a composition is active (HADESK-431)', () => {
  it('hides the cycling headline from compositionstart until an empty compositionend', async () => {
    const { container } = renderPortal('rt-ime-hide')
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
    const { container } = renderPortal('rt-ime-commit')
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

  it('never re-mounts the headline in the frame after a committing compositionend (#168319)', async () => {
    const { container } = renderPortal('rt-ime-commit-frame')
    const editor = container.querySelector<HTMLElement>("[data-slot='composer-rich-input']")
    const placeholder = () => container.querySelector("[data-slot='portal-composer-placeholder']")

    fireEvent.compositionStart(editor!)
    editor!.textContent = '你好'
    await waitFor(() => expect(placeholder()).toBeNull())

    let mounts = 0
    const observer = new MutationObserver(() => {
      if (placeholder()) {
        mounts += 1
      }
    })
    observer.observe(container, { childList: true, subtree: true })

    fireEvent.compositionEnd(editor!)
    // Right after the commit, before the composer store catches up with the flushed text.
    expect(placeholder()).toBeNull()
    await new Promise(resolve => setTimeout(resolve, 50))
    observer.disconnect()

    expect(mounts).toBe(0)
    expect(placeholder()).toBeNull()

    // The hold lets go once the store has the text: emptying the draft brings the hint back
    // without a blur or a session switch.
    editor!.textContent = ''
    fireEvent.input(editor!)
    await waitFor(() => expect(placeholder()).toBeTruthy())
  })

  it('heals the reactive flag when a keydown proves the composition already ended', async () => {
    const { container } = renderPortal('rt-ime-heal')
    const editor = container.querySelector<HTMLElement>("[data-slot='composer-rich-input']")

    fireEvent.compositionStart(editor!)
    await waitFor(() =>
      expect(container.querySelector("[data-slot='portal-composer-placeholder']")).toBeNull()
    )

    // compositionend was missed; Chromium stamps isComposing=false on the next key.
    fireEvent.keyDown(editor!, { isComposing: false, key: 'a' })
    await waitFor(() =>
      expect(container.querySelector("[data-slot='portal-composer-placeholder']")).toBeTruthy()
    )
  })

  it('clears a stuck composing state when the session switches', async () => {
    $shellChoice.set(true)
    const view = render(<Harness sessionId="rt-ime-before" />)

    fireEvent.compositionStart(view.container.querySelector<HTMLElement>("[data-slot='composer-rich-input']")!)
    await waitFor(() =>
      expect(view.container.querySelector("[data-slot='portal-composer-placeholder']")).toBeNull()
    )

    view.rerender(<Harness sessionId="rt-ime-after" />)
    await waitFor(() =>
      expect(view.container.querySelector("[data-slot='portal-composer-placeholder']")).toBeTruthy()
    )
  })

  it('clears a stuck composing state when the editor becomes disabled', async () => {
    $shellChoice.set(true)
    $gatewayState.set('open')
    const view = render(<Harness sessionId="rt-ime-disabled" />)

    fireEvent.compositionStart(view.container.querySelector<HTMLElement>("[data-slot='composer-rich-input']")!)
    await waitFor(() =>
      expect(view.container.querySelector("[data-slot='portal-composer-placeholder']")).toBeNull()
    )

    view.rerender(<Harness disabled />)
    await waitFor(() =>
      expect(view.container.querySelector("[data-slot='portal-composer-placeholder']")).toBeTruthy()
    )
  })
})

describe('portal composer placeholder over a draft (#166717)', () => {
  it.each([
    { format: 'Chromium text', inserted: '\n\n', scaffold: '\n' },
    { format: 'Chromium with a trailing break', inserted: '\n<br>', scaffold: '<br>' },
    { format: 'rendered draft', inserted: '<br><br>', scaffold: '<br>' }
  ])(
    'hides the headline over a line break and restores it after clearing ($format)',
    async ({ inserted, scaffold }) => {
      const { container } = renderPortal('rt-line-breaks')
      const editor = container.querySelector<HTMLElement>("[data-slot='composer-rich-input']")!
      const placeholder = () => container.querySelector("[data-slot='portal-composer-placeholder']")

      expect(placeholder()).toBeTruthy()

      editor.innerHTML = inserted
      fireEvent.input(editor, { inputType: 'insertLineBreak' })
      await waitFor(() => expect(placeholder()).toBeNull())

      editor.innerHTML = scaffold
      fireEvent.input(editor, { inputType: 'deleteContentBackward' })
      await waitFor(() => expect(placeholder()).toBeTruthy())
    }
  )

  it('takes the cycling headline down for a typed space, as the classic editor does', async () => {
    const { container } = renderPortal('rt-space')
    const editor = container.querySelector<HTMLElement>("[data-slot='composer-rich-input']")
    const placeholder = () => container.querySelector("[data-slot='portal-composer-placeholder']")

    expect(placeholder()).toBeTruthy()

    editor!.textContent = ' '
    fireEvent.input(editor!)
    await waitFor(() => expect(placeholder()).toBeNull())

    editor!.textContent = ''
    fireEvent.input(editor!)
    await waitFor(() => expect(placeholder()).toBeTruthy())
  })
})

// The status drawer's relations are anchored on the drawer and the grip, never on the dock (an
// ancestor of the editor, where a `:has()` restyled the thread per keystroke). Those sibling
// selectors only match while the composer renders the drawer before the composer root, and the
// grip before the surface, under one parent each.
describe('status drawer sibling order the drawer relations read', () => {
  it.each([
    ['classic', false],
    ['portal', true]
  ])('%s: the drawer precedes the composer root and the grip precedes the surface', (_shell, portal) => {
    $shellChoice.set(portal)
    const { container } = render(<Harness />)

    expect(container.querySelector("[data-slot='composer-dock'] > .status-drawer ~ [data-slot='composer-root']")).toBeTruthy()
    expect(container.querySelector(".status-drawer-toggle ~ [data-slot='composer-surface']")).toBeTruthy()
  })

  it('portal: the open drawer relation reaches the portal composer', () => {
    const { container } = renderPortal()

    expect(container.querySelector('[data-redesigned-composer] > .status-drawer ~ [data-portal-composer]')).toBeTruthy()
  })
})
