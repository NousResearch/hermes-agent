// @vitest-environment jsdom
import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, render } from '@testing-library/react'
import { atom } from 'nanostores'
import { Profiler } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'
import { I18nProvider } from '@/i18n'
import { completeDesktopBoot } from '@/store/boot'
import { NEW_SESSION_DRAFT_KEY } from '@/store/composer'
import { $shellChoice } from '@/store/shell-variant'
import { $threadScrolledUpBySession, setThreadAtBottom } from '@/store/thread-scroll'

import { PortalComposer } from './portal/portal-composer'
import type * as PortalVoiceStripModule from './portal/portal-voice-strip'
import type { PortalComposerProps } from './portal/types'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

// `useAgentName` runs exactly once per PortalComposer render, so its call
// count is the card's own render count — a React.Profiler around the card
// would also report the placeholder leaf's commits.
const useAgentName = vi.hoisted(() => vi.fn(() => 'Hermes'))

vi.mock('./portal/portal-voice-strip', async importOriginal => ({
  ...(await importOriginal<typeof PortalVoiceStripModule>()),
  useAgentName
}))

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

function ChatBarHarness({ onRender }: { onRender: () => void }) {
  return (
    <AssistantRuntimeProvider runtime={useRuntime()}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <Profiler id="chat-bar" onRender={onRender}>
            <ChatBar
              busy={false}
              disabled={false}
              gateway={null}
              onCancel={vi.fn()}
              onSubmit={vi.fn(async () => true)}
              sessionId="rt-1"
              state={state}
            />
          </Profiler>
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

const portalProps: Omit<PortalComposerProps, 'scopeKey'> = {
  announce: () => {},
  attachments: [],
  autoSpeak: false,
  busy: false,
  canSteer: false,
  canSubmit: true,
  composing: false,
  conversation: {
    active: false,
    levelStore: atom(0),
    micLevelStore: atom(0),
    muted: false,
    onEnd: vi.fn(),
    onStart: vi.fn(),
    onStopTurn: vi.fn(),
    onToggleMute: vi.fn(),
    status: 'idle',
    wordsStore: atom('')
  },
  dictation: {
    activity: { elapsedSeconds: 0, levelStore: atom(0), status: 'idle' },
    cancel: vi.fn(),
    status: 'idle',
    stop: vi.fn(),
    stopAndSend: vi.fn()
  },
  disabled: false,
  editorRef: { current: null },
  hasComposerPayload: false,
  input: <div contentEditable data-slot="composer-rich-input" role="textbox" />,
  model: { canSwitch: false, model: 'm', provider: 'p' },
  onDictate: vi.fn(),
  onInsertText: vi.fn(),
  onOpenUrlDialog: vi.fn(),
  onQueue: vi.fn(),
  onStartConversation: vi.fn(),
  onStop: vi.fn(),
  onToggleAutoSpeak: vi.fn(),
  queuedPrompts: [],
  region: null
}

function PortalComposerHarness({ onRender }: { onRender: () => void }) {
  return (
    <SessionViewProvider value={{ ...PRIMARY_SESSION_VIEW, $messagesEmpty: atom(true) }}>
      <AssistantRuntimeProvider runtime={useRuntime()}>
        <MemoryRouter>
          <I18nProvider configClient={null} initialLocale="en">
            <Profiler id="portal-composer" onRender={onRender}>
              <PortalComposer {...portalProps} scopeKey={`${NEW_SESSION_DRAFT_KEY}:scroll-render-1`} />
            </Profiler>
          </I18nProvider>
        </MemoryRouter>
      </AssistantRuntimeProvider>
    </SessionViewProvider>
  )
}

beforeEach(() => {
  completeDesktopBoot()
  vi.useFakeTimers()
  $shellChoice.set(true)
  $threadScrolledUpBySession.set({})
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  $threadScrolledUpBySession.set({})
  vi.clearAllTimers()
  vi.useRealTimers()
  vi.restoreAllMocks()
})

function placeholderText(container: HTMLElement) {
  return container
    .querySelector('[data-slot="portal-composer-placeholder"]')
    ?.textContent?.replace(/\s+/g, ' ')
    .trim()
}

describe('thread scroll chrome', () => {
  it('toggles data-thread-scrolled-up without committing the composer bar', async () => {
    const commits = vi.fn()
    const view = render(<ChatBarHarness onRender={commits} />)
    await act(async () => {})

    const dock = view.container.querySelector<HTMLElement>('[data-slot="composer-dock"]')!
    const root = view.container.querySelector<HTMLElement>('[data-slot="composer-root"]')!

    expect(dock.hasAttribute('data-thread-scrolled-up')).toBe(false)
    expect(root.hasAttribute('data-thread-scrolled-up')).toBe(false)
    commits.mockClear()

    act(() => setThreadAtBottom(false, 'rt-1'))
    expect(dock.hasAttribute('data-thread-scrolled-up')).toBe(true)
    expect(root.hasAttribute('data-thread-scrolled-up')).toBe(true)

    act(() => setThreadAtBottom(true, 'rt-1'))
    expect(dock.hasAttribute('data-thread-scrolled-up')).toBe(false)
    expect(root.hasAttribute('data-thread-scrolled-up')).toBe(false)

    // Scrolling the thread is a DOM attribute write, not a render of the card.
    expect(commits).not.toHaveBeenCalled()
  })
})

describe('portal placeholder rotation', () => {
  it('cycles the placeholder without re-rendering the composer card', async () => {
    const commits = vi.fn()
    const view = render(<PortalComposerHarness onRender={commits} />)
    await act(async () => {})

    expect(placeholderText(view.container)).toBe('Ask Hermes anything')
    const cardRendersAfterMount = useAgentName.mock.calls.length

    act(() => void vi.advanceTimersByTime(9_600))
    expect(placeholderText(view.container)).toContain('Give Hermes a task')

    act(() => void vi.advanceTimersByTime(300))
    expect(view.container.querySelector('.is-leaving')).toBeNull()

    // Only the memoized placeholder leaf re-rendered; the card body did not.
    expect(useAgentName).toHaveBeenCalledTimes(cardRendersAfterMount)
    expect(commits).toHaveBeenCalled()
  })
})
