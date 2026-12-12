// @vitest-environment jsdom
import { focusManager, QueryObserver } from '@tanstack/react-query'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { installWindowFocusPolling, isWindowActive, queryClient } from './query-client'

describe('window-focus polling gate', () => {
  beforeEach(() => {
    queryClient.clear()
    installWindowFocusPolling()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  const blur = () => window.dispatchEvent(new Event('blur'))
  const focus = () => window.dispatchEvent(new Event('focus'))

  it('treats a visible but blurred window as inactive', () => {
    expect(isWindowActive('visible', true)).toBe(true)
    expect(isWindowActive('visible', false)).toBe(false)
    expect(isWindowActive('hidden', true)).toBe(false)
  })

  it('starts focused (fails open) and follows blur/focus', () => {
    expect(focusManager.isFocused()).toBe(true)
    blur()
    expect(focusManager.isFocused()).toBe(false)
    focus()
    expect(focusManager.isFocused()).toBe(true)
  })

  it('stays focused when focus moves into an embedded iframe', () => {
    const frame = document.createElement('iframe')
    document.body.appendChild(frame)
    const active = vi.spyOn(document, 'activeElement', 'get').mockReturnValue(frame)
    const hasFocus = vi.spyOn(document, 'hasFocus').mockReturnValue(true)

    blur()
    expect(focusManager.isFocused()).toBe(true)

    active.mockRestore()
    hasFocus.mockRestore()
    frame.remove()
  })

  it('stops interval polling while blurred and refreshes immediately on focus', async () => {
    vi.useFakeTimers()
    const queryFn = vi.fn(async () => 'ok')
    const observer = new QueryObserver(queryClient, { queryKey: ['poll-test'], queryFn, refetchInterval: 1000, staleTime: 0 })
    const unsubscribe = observer.subscribe(() => {})

    await vi.advanceTimersByTimeAsync(3100)
    const whileFocused = queryFn.mock.calls.length
    expect(whileFocused).toBeGreaterThanOrEqual(3)

    blur()
    await vi.advanceTimersByTimeAsync(5000)
    expect(queryFn.mock.calls.length).toBe(whileFocused)

    focus()
    await vi.advanceTimersByTimeAsync(10)
    expect(queryFn.mock.calls.length).toBe(whileFocused + 1)

    unsubscribe()
  })

  it('keeps refetchIntervalInBackground queries polling while blurred', async () => {
    vi.useFakeTimers()
    const queryFn = vi.fn(async () => 'ok')

    const observer = new QueryObserver(queryClient, {
      queryKey: ['bg-test'],
      queryFn,
      refetchInterval: 1000,
      refetchIntervalInBackground: true
    })

    const unsubscribe = observer.subscribe(() => {})

    await vi.advanceTimersByTimeAsync(50)
    blur()
    const before = queryFn.mock.calls.length
    await vi.advanceTimersByTimeAsync(3100)
    expect(queryFn.mock.calls.length).toBeGreaterThanOrEqual(before + 3)

    focus()
    unsubscribe()
  })
})
