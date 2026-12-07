// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  $terminalAvailable,
  isLayoutAvailable,
  isTerminalAvailable,
  syncTerminalAvailability
} from './terminal-availability'

interface HostGlobalsWindow extends Window {
  __HERMES_AUTH_REQUIRED__?: boolean
  __HERMES_HOST_TERMINAL__?: boolean
  __HERMES_UI_SURFACE__?: string
}

const hostWindow = () => window as HostGlobalsWindow

function setOrigin(origin: string): void {
  Object.defineProperty(window, 'location', {
    configurable: true,
    value: { origin }
  })
}

const originalLocation = window.location

afterEach(() => {
  const win = hostWindow()

  delete win.__HERMES_AUTH_REQUIRED__
  delete win.__HERMES_HOST_TERMINAL__
  delete win.__HERMES_UI_SURFACE__
  delete document.documentElement.dataset.hermesDesktopHost
  Object.defineProperty(window, 'location', { configurable: true, value: originalLocation })
  syncTerminalAvailability()
})

describe('terminal-availability', () => {
  it('allows terminal on native Desktop and self-hosted Webapp', () => {
    expect(isTerminalAvailable()).toBe(true)
    expect(isLayoutAvailable('terminal-deck')).toBe(true)
    expect(isLayoutAvailable('sidebar-left')).toBe(true)

    hostWindow().__HERMES_UI_SURFACE__ = 'webapp'
    setOrigin('https://self-hosted.example.com')

    expect(isTerminalAvailable()).toBe(true)
    expect(isLayoutAvailable('terminal-deck')).toBe(true)
  })

  it('disables terminal when backend injects __HERMES_HOST_TERMINAL__ = false', () => {
    hostWindow().__HERMES_UI_SURFACE__ = 'webapp'
    hostWindow().__HERMES_HOST_TERMINAL__ = false
    setOrigin('http://127.0.0.1:9120')
    syncTerminalAvailability()

    expect(isTerminalAvailable()).toBe(false)
    expect($terminalAvailable.get()).toBe(false)
    expect(isLayoutAvailable('terminal-deck')).toBe(false)
    expect(isLayoutAvailable('sidebar-left')).toBe(true)
    expect(isLayoutAvailable('basic')).toBe(true)
  })

  it('disables terminal on Nous Portal cloud Webapp origins even without bootstrap flag', () => {
    hostWindow().__HERMES_UI_SURFACE__ = 'webapp'

    for (const origin of [
      'https://agent-123.agents.nousresearch.com',
      'https://agent-123.agents.staging-nousresearch.com'
    ]) {
      setOrigin(origin)
      expect(isTerminalAvailable()).toBe(false)
      expect(isLayoutAvailable('terminal-deck')).toBe(false)
    }
  })

  it('keeps terminal enabled in native Desktop even if window.location is mocked', () => {
    setOrigin('https://agent-123.agents.nousresearch.com')

    expect(isTerminalAvailable()).toBe(true)
  })

  it('notifies $terminalAvailable listeners only when syncTerminalAvailability() changes availability', () => {
    const listener = vi.fn()
    const unsubscribe = $terminalAvailable.listen(listener)

    syncTerminalAvailability()
    expect(listener).not.toHaveBeenCalled()

    hostWindow().__HERMES_HOST_TERMINAL__ = false
    syncTerminalAvailability()

    expect(listener).toHaveBeenCalledTimes(1)
    expect(listener.mock.calls[0]?.slice(0, 2)).toEqual([false, true])

    syncTerminalAvailability()
    expect(listener).toHaveBeenCalledTimes(1)
    unsubscribe()
  })
})
