// @vitest-environment jsdom
import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, render, renderHook } from '@testing-library/react'
import { atom, type ReadableAtom } from 'nanostores'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'
import { markSessionCreatedThisRun } from '@/app/session/hooks/use-session-actions/created-this-run'
import { I18nProvider } from '@/i18n'
import { registerAppLocale, resetAppLocaleRegistry } from '@/i18n/registry'
import { NEW_SESSION_DRAFT_KEY } from '@/store/composer'
import { $profiles } from '@/store/profile'
import { $shellChoice } from '@/store/shell-variant'

import { PortalComposer } from './portal-composer'
import { PortalPlaceholder, useCyclingPlaceholder } from './portal-placeholder'
import { useAgentName } from './portal-voice-strip'

function wrapper({ children }: { children: ReactNode }) {
  return (
    <I18nProvider configClient={null} initialLocale="en">
      {children}
    </I18nProvider>
  )
}

function mockMotion(matches: boolean) {
  Object.defineProperty(window, 'matchMedia', {
    configurable: true,
    value: (query: string) =>
      ({
        addEventListener: () => {},
        addListener: () => {},
        dispatchEvent: () => false,
        matches,
        media: query,
        onchange: null,
        removeEventListener: () => {},
        removeListener: () => {}
      }) as unknown as MediaQueryList,
    writable: true
  })
}

beforeEach(() => {
  $shellChoice.set(true)
  mockMotion(false)
})

afterEach(() => {
  cleanup()
  $profiles.set([])
  $shellChoice.set(null)
  resetAppLocaleRegistry()
  window.document.documentElement.removeAttribute('data-renderer-animations-paused')
  delete (window as { matchMedia?: unknown }).matchMedia
  vi.useRealTimers()
  vi.restoreAllMocks()
})

describe('useCyclingPlaceholder', () => {
  it('starts settled on the first phrase and only animates a real cycle', () => {
    vi.useFakeTimers()

    const { result } = renderHook(() => useCyclingPlaceholder({ agent: 'Hermes', scopeKey: 'a', stopped: false }), {
      wrapper
    })

    expect(result.current).toMatchObject({ animated: false, leaving: null, phrase: 'Ask Hermes anything' })

    act(() => void vi.advanceTimersByTime(9_599))
    expect(result.current).toMatchObject({ animated: false, leaving: null, phrase: 'Ask Hermes anything' })

    act(() => void vi.advanceTimersByTime(1))

    expect(result.current.animated).toBe(true)
    expect(result.current.leaving).toBe('Ask Hermes anything')
    expect(result.current.phrase).toBe('Give Hermes a task')

    act(() => void vi.advanceTimersByTime(300))
    expect(result.current.leaving).toBeNull()
  })

  it('stops permanently once the composer is touched (including mount auto-focus)', () => {
    vi.useFakeTimers()

    const { result, rerender } = renderHook(
      ({ stopped }: { stopped: boolean }) => useCyclingPlaceholder({ agent: 'Hermes', scopeKey: 'a', stopped }),
      { initialProps: { stopped: false }, wrapper }
    )

    rerender({ stopped: true })
    act(() => void vi.advanceTimersByTime(20_000))

    expect(result.current).toMatchObject({ animated: false, leaving: null, phrase: 'Ask Hermes anything' })
  })

  it('restarts on another scope', () => {
    vi.useFakeTimers()

    const { result, rerender } = renderHook(
      ({ scopeKey }: { scopeKey: string }) => useCyclingPlaceholder({ agent: 'Hermes', scopeKey, stopped: false }),
      { initialProps: { scopeKey: 'a' }, wrapper }
    )

    act(() => void vi.advanceTimersByTime(9_600))
    expect(result.current.phrase).toBe('Give Hermes a task')

    rerender({ scopeKey: 'b' })
    expect(result.current).toMatchObject({ leaving: null, phrase: 'Ask Hermes anything' })
  })

  it('stays static under prefers-reduced-motion', () => {
    mockMotion(true)
    vi.useFakeTimers()

    const { result } = renderHook(() => useCyclingPlaceholder({ agent: 'Hermes', scopeKey: 'a', stopped: false }), {
      wrapper
    })

    act(() => void vi.advanceTimersByTime(20_000))

    expect(result.current).toMatchObject({ animated: false, leaving: null })
  })

  it('stays static while renderer animations are paused', () => {
    window.document.documentElement.setAttribute('data-renderer-animations-paused', '')
    vi.useFakeTimers()

    const { result } = renderHook(() => useCyclingPlaceholder({ agent: 'Hermes', scopeKey: 'a', stopped: false }), {
      wrapper
    })

    act(() => void vi.advanceTimersByTime(20_000))

    expect(result.current).toMatchObject({ animated: false, leaving: null })
  })
})

describe('the chat agent’s name in the rotating placeholder', () => {
  it('names the agent in every starter line, leaving the rest of the wording alone', () => {
    vi.useFakeTimers()

    const { result } = renderHook(() => useCyclingPlaceholder({ agent: 'Research', scopeKey: 'a', stopped: false }), {
      wrapper
    })

    expect(result.current.phrase).toBe('Ask Research anything')

    act(() => void vi.advanceTimersByTime(9_600))
    expect(result.current.phrase).toBe('Give Research a task')

    act(() => void vi.advanceTimersByTime(9_600))
    expect(result.current.phrase).toBe('Make a routine with Research')
  })

  it('still reads “Hermes” for the default agent', () => {
    const { result } = renderHook(() => useCyclingPlaceholder({ agent: 'Hermes', scopeKey: 'a', stopped: false }), {
      wrapper
    })

    expect(result.current.phrase).toBe('Ask Hermes anything')
  })

  it('re-names the line immediately when a split tile belongs to another agent', () => {
    const { result, rerender } = renderHook(
      ({ agent, scopeKey }: { agent: string; scopeKey: string }) =>
        useCyclingPlaceholder({ agent, scopeKey, stopped: false }),
      { initialProps: { agent: 'Research', scopeKey: 'main' }, wrapper }
    )

    expect(result.current.phrase).toBe('Ask Research anything')

    rerender({ agent: 'Hermes', scopeKey: 'session-tile:second' })
    expect(result.current).toMatchObject({ leaving: null, phrase: 'Ask Hermes anything' })
  })

  it('resolves the name from each chat’s own profile', () => {
    $profiles.set([
      { name: 'default', is_default: true },
      { name: 'research', display_name: 'Research', is_default: false }
    ] as typeof $profiles.value)

    const { result, rerender } = renderHook(
      ({ profile, scopeKey }: { profile: string; scopeKey: string }) =>
        useCyclingPlaceholder({ agent: useAgentName(profile), scopeKey, stopped: false }),
      { initialProps: { profile: 'research', scopeKey: 'main' }, wrapper }
    )

    expect(result.current.phrase).toBe('Ask Research anything')

    rerender({ profile: 'default', scopeKey: 'session-tile:second' })
    expect(result.current.phrase).toBe('Ask Hermes anything')
  })

  it('uses “Hermes” when the chat reports no agent name', () => {
    const { result } = renderHook(() => useCyclingPlaceholder({ agent: '   ', scopeKey: 'a', stopped: false }), {
      wrapper
    })

    expect(result.current.phrase).toBe('Ask Hermes anything')
  })
})

describe('placeholder copy from a language pack', () => {
  it('renders plain-string phrases with the agent substituted', () => {
    vi.useFakeTimers()
    registerAppLocale(
      'en',
      {
        translations: {
          composer: { portalPlaceholders: ['Ask {agent} from the pack', 'Give {0} a packed task'] }
        }
      } as never,
      'plugin:test'
    )

    const { result } = renderHook(() => useCyclingPlaceholder({ agent: 'Research', scopeKey: 'a', stopped: false }), {
      wrapper
    })

    expect(result.current.phrase).toBe('Ask Research from the pack')

    act(() => void vi.advanceTimersByTime(9_600))
    expect(result.current.phrase).toBe('Give Research a packed task')
  })

  it('falls back to the bundled starters when the override is not an array', () => {
    registerAppLocale(
      'en',
      { translations: { composer: { portalPlaceholders: 'not a starter list' } } } as never,
      'plugin:test'
    )

    const { result } = renderHook(() => useCyclingPlaceholder({ agent: 'Research', scopeKey: 'a', stopped: false }), {
      wrapper
    })

    expect(result.current.phrase).toBe('Ask Research anything')
  })
})

describe('PortalPlaceholder', () => {
  it('keeps word spaces and stays out of the accessibility tree', () => {
    const view = render(<PortalPlaceholder animated={false} leaving={null} phrase="Ask Hermes anything" />)
    const overlay = view.container.querySelector('[data-slot="portal-composer-placeholder"]')

    expect(overlay?.getAttribute('aria-hidden')).toBe('true')
    expect(overlay?.textContent).toBe('Ask Hermes anything')
    expect(overlay?.hasAttribute('data-animated')).toBe(false)
  })

  it('marks only an animated cycle for the enter animation', () => {
    const view = render(<PortalPlaceholder animated leaving="Ask Hermes anything" phrase="Give Hermes a task" />)
    const overlay = view.container.querySelector('[data-slot="portal-composer-placeholder"]')

    expect(overlay?.hasAttribute('data-animated')).toBe(true)
    expect(view.container.querySelector('.is-leaving')?.textContent).toBe('Ask Hermes anything')
  })
})

function ComposerFixture({ messagesEmpty, scopeKey }: { messagesEmpty: ReadableAtom<boolean>; scopeKey: string }) {
  const runtime = useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: false,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })

  return (
    <SessionViewProvider value={{ ...PRIMARY_SESSION_VIEW, $messagesEmpty: messagesEmpty }}>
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
                muted: false,
                onEnd: vi.fn(),
                onStart: vi.fn(),
                onStopTurn: vi.fn(),
                onToggleMute: vi.fn(),
                status: 'idle',
                wordsStore: atom('')
              }}
              dictation={{
                activity: { elapsedSeconds: 0, levelStore: atom(0), status: 'idle' },
                cancel: vi.fn(),
                status: 'idle',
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
              onStartConversation={vi.fn()}
              onStop={vi.fn()}
              onToggleAutoSpeak={vi.fn()}
              queuedPrompts={[]}
              region={null}
              scopeKey={scopeKey}
            />
          </I18nProvider>
        </MemoryRouter>
      </AssistantRuntimeProvider>
    </SessionViewProvider>
  )
}

function readPlaceholder(container: HTMLElement) {
  const el = container.querySelector('[data-slot="portal-composer-placeholder"]')

  return {
    animated: el?.hasAttribute('data-animated') ?? false,
    text: el?.textContent?.replace(/\s+/g, ' ').trim() ?? ''
  }
}

describe('PortalComposer placeholder rotation gating (HADESK-878)', () => {
  it('rotates starter phrases on a fresh empty chat', () => {
    vi.useFakeTimers()
    const $messagesEmpty = atom(true)
    const view = render(
      <ComposerFixture messagesEmpty={$messagesEmpty} scopeKey={`${NEW_SESSION_DRAFT_KEY}:fresh-1`} />
    )

    expect(readPlaceholder(view.container)).toEqual({ animated: false, text: 'Ask Hermes anything' })

    act(() => void vi.advanceTimersByTime(9_600))
    expect(readPlaceholder(view.container).text).toContain('Give Hermes a task')
    expect(readPlaceholder(view.container).animated).toBe(true)
  })

  it('rotates on a newly created empty tab/split tile and stops once it receives a message', () => {
    vi.useFakeTimers()
    const tileId = 'created-tile-fresh-1'
    markSessionCreatedThisRun(tileId)
    const $messagesEmpty = atom(true)
    const view = render(<ComposerFixture messagesEmpty={$messagesEmpty} scopeKey={tileId} />)

    act(() => void vi.advanceTimersByTime(9_600))
    expect(readPlaceholder(view.container).text).toContain('Give Hermes a task')

    act(() => $messagesEmpty.set(false))
    act(() => void vi.advanceTimersByTime(30_000))
    expect(readPlaceholder(view.container)).toEqual({ animated: false, text: 'Ask Hermes anything' })
  })

  it('keeps the placeholder static on an existing chat with messages', () => {
    vi.useFakeTimers()
    const $messagesEmpty = atom(false)
    const view = render(<ComposerFixture messagesEmpty={$messagesEmpty} scopeKey="session-42" />)

    act(() => void vi.advanceTimersByTime(30_000))
    expect(readPlaceholder(view.container)).toEqual({ animated: false, text: 'Ask Hermes anything' })
  })

  it('keeps the placeholder static on an existing session even before history hydrates', () => {
    vi.useFakeTimers()
    const $messagesEmpty = atom(true)
    const view = render(<ComposerFixture messagesEmpty={$messagesEmpty} scopeKey="session-42" />)

    act(() => void vi.advanceTimersByTime(30_000))
    expect(readPlaceholder(view.container)).toEqual({ animated: false, text: 'Ask Hermes anything' })
  })

  it('stops rotation once a fresh chat receives messages and resumes on a new fresh chat', () => {
    vi.useFakeTimers()
    const $messagesEmpty = atom(true)
    const view = render(
      <ComposerFixture messagesEmpty={$messagesEmpty} scopeKey={`${NEW_SESSION_DRAFT_KEY}:fresh-1`} />
    )

    act(() => void vi.advanceTimersByTime(9_600))
    expect(readPlaceholder(view.container).text).toContain('Give Hermes a task')

    act(() => $messagesEmpty.set(false))
    act(() => void vi.advanceTimersByTime(30_000))
    expect(readPlaceholder(view.container)).toEqual({ animated: false, text: 'Ask Hermes anything' })

    act(() => $messagesEmpty.set(true))
    view.rerender(<ComposerFixture messagesEmpty={$messagesEmpty} scopeKey={`${NEW_SESSION_DRAFT_KEY}:fresh-2`} />)
    expect(readPlaceholder(view.container)).toEqual({ animated: false, text: 'Ask Hermes anything' })

    act(() => void vi.advanceTimersByTime(9_600))
    expect(readPlaceholder(view.container).text).toContain('Give Hermes a task')
    expect(readPlaceholder(view.container).animated).toBe(true)
  })

  it('skips MutationObserver registration when placeholder rotation is stopped', () => {
    const observe = vi.spyOn(MutationObserver.prototype, 'observe')
    const $messagesEmpty = atom(false)

    render(<ComposerFixture messagesEmpty={$messagesEmpty} scopeKey="session-42" />)
    expect(observe).not.toHaveBeenCalled()
  })
})
