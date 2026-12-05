// @vitest-environment jsdom
import { act, cleanup, render, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $shellChoice } from '@/store/shell-variant'

import { PortalPlaceholder, useCyclingPlaceholder } from './portal-placeholder'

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
  $shellChoice.set(null)
  window.document.documentElement.removeAttribute('data-renderer-animations-paused')
  delete (window as { matchMedia?: unknown }).matchMedia
  vi.useRealTimers()
  vi.restoreAllMocks()
})

describe('useCyclingPlaceholder', () => {
  it('starts settled on the first phrase and only animates a real cycle', () => {
    vi.useFakeTimers()

    const { result } = renderHook(() => useCyclingPlaceholder({ scopeKey: 'a', stopped: false }), { wrapper })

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
      ({ stopped }: { stopped: boolean }) => useCyclingPlaceholder({ scopeKey: 'a', stopped }),
      { initialProps: { stopped: false }, wrapper }
    )

    rerender({ stopped: true })
    act(() => void vi.advanceTimersByTime(20_000))

    expect(result.current).toMatchObject({ animated: false, leaving: null, phrase: 'Ask Hermes anything' })
  })

  it('restarts on another scope', () => {
    vi.useFakeTimers()

    const { result, rerender } = renderHook(
      ({ scopeKey }: { scopeKey: string }) => useCyclingPlaceholder({ scopeKey, stopped: false }),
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

    const { result } = renderHook(() => useCyclingPlaceholder({ scopeKey: 'a', stopped: false }), { wrapper })

    act(() => void vi.advanceTimersByTime(20_000))

    expect(result.current).toMatchObject({ animated: false, leaving: null })
  })

  it('stays static while renderer animations are paused', () => {
    window.document.documentElement.setAttribute('data-renderer-animations-paused', '')
    vi.useFakeTimers()

    const { result } = renderHook(() => useCyclingPlaceholder({ scopeKey: 'a', stopped: false }), { wrapper })

    act(() => void vi.advanceTimersByTime(20_000))

    expect(result.current).toMatchObject({ animated: false, leaving: null })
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
