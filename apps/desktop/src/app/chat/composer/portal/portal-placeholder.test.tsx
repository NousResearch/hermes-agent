// @vitest-environment jsdom
import { act, cleanup, render, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { registerAppLocale, resetAppLocaleRegistry } from '@/i18n/registry'
import { $clarifyOtherTargets, clearClarifyRequest, setClarifyOther, setClarifyRequest } from '@/store/clarify'
import { $profiles } from '@/store/profile'
import { $activeSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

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
  clearClarifyRequest()
  $clarifyOtherTargets.set({})
  $activeSessionId.set(null)
  $profiles.set([])
  $shellChoice.set(null)
  resetAppLocaleRegistry()
  window.document.documentElement.removeAttribute('data-renderer-animations-paused')
  delete (window as { matchMedia?: unknown }).matchMedia
  vi.useRealTimers()
  vi.restoreAllMocks()
})

describe('useCyclingPlaceholder', () => {
  it("holds still on 'Type your answer…' while the composer types a waiting question's Other answer", () => {
    $activeSessionId.set('session-1')
    setClarifyRequest({
      questions: [{ choices: ['red', 'blue'], multiSelect: false, qid: 'q0', question: 'Color?' }],
      requestId: 'request-1',
      sessionId: 'session-1'
    })

    const { result } = renderHook(() => useCyclingPlaceholder({ agent: 'Hermes', scopeKey: 'a', stopped: false }), { wrapper })

    expect(result.current.phrase).toBe('Ask Hermes anything')

    act(() => setClarifyOther('session-1', { choices: [], qid: 'q0', requestId: 'request-1' }))
    expect(result.current).toEqual({ animated: false, leaving: null, phrase: 'Type your answer…' })

    act(() => clearClarifyRequest('request-1', 'session-1'))
    expect(result.current.phrase).toBe('Ask Hermes anything')
  })

  it('starts settled on the first phrase and only animates a real cycle', () => {
    vi.useFakeTimers()

    const { result } = renderHook(() => useCyclingPlaceholder({ agent: 'Hermes', scopeKey: 'a', stopped: false }), { wrapper })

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

    const { result } = renderHook(() => useCyclingPlaceholder({ agent: 'Hermes', scopeKey: 'a', stopped: false }), { wrapper })

    act(() => void vi.advanceTimersByTime(20_000))

    expect(result.current).toMatchObject({ animated: false, leaving: null })
  })

  it('stays static while renderer animations are paused', () => {
    window.document.documentElement.setAttribute('data-renderer-animations-paused', '')
    vi.useFakeTimers()

    const { result } = renderHook(() => useCyclingPlaceholder({ agent: 'Hermes', scopeKey: 'a', stopped: false }), { wrapper })

    act(() => void vi.advanceTimersByTime(20_000))

    expect(result.current).toMatchObject({ animated: false, leaving: null })
  })
})

describe('the chat agent’s name in the rotating placeholder', () => {
  it('names the agent in every starter line, leaving the rest of the wording alone', () => {
    vi.useFakeTimers()

    const { result } = renderHook(
      () => useCyclingPlaceholder({ agent: 'Research', scopeKey: 'a', stopped: false }),
      { wrapper }
    )

    expect(result.current.phrase).toBe('Ask Research anything')

    act(() => void vi.advanceTimersByTime(9_600))
    expect(result.current.phrase).toBe('Give Research a task')

    act(() => void vi.advanceTimersByTime(9_600))
    expect(result.current.phrase).toBe('Make a routine with Research')
  })

  it('still reads “Hermes” for the default agent', () => {
    const { result } = renderHook(
      () => useCyclingPlaceholder({ agent: 'Hermes', scopeKey: 'a', stopped: false }),
      { wrapper }
    )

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
    const { result } = renderHook(
      () => useCyclingPlaceholder({ agent: '   ', scopeKey: 'a', stopped: false }),
      { wrapper }
    )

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

    const { result } = renderHook(
      () => useCyclingPlaceholder({ agent: 'Research', scopeKey: 'a', stopped: false }),
      { wrapper }
    )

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

    const { result } = renderHook(
      () => useCyclingPlaceholder({ agent: 'Research', scopeKey: 'a', stopped: false }),
      { wrapper }
    )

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
