// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { armInstructionsGuard } from './instructions-guard'

afterEach(() => {
  delete (window.history as unknown as Record<string, unknown>).pushState
  delete (window.history as unknown as Record<string, unknown>).replaceState
  History.prototype.replaceState.call(window.history, null, '', '/')
})

it('a guard released under a later history wrapper never blocks again for a newer guard', () => {
  History.prototype.replaceState.call(window.history, null, '', '/#/settings')
  const guarded = window.location.href
  const first = armInstructionsGuard(guarded, () => {})

  // Something else wrapped history while the first guard was armed; it outlives that guard.
  const below = window.history.pushState
  const wrapper: History['pushState'] = (...args) => below.apply(window.history, args)
  Object.defineProperty(window.history, 'pushState', { configurable: true, value: wrapper, writable: true })
  first.release()

  const onBlocked = vi.fn()
  const second = armInstructionsGuard(guarded, onBlocked)

  try {
    // Browser Back leaves the guarded URL; the guard must restore it once and ask once.
    History.prototype.pushState.call(window.history, null, '', '/#/profiles')
    window.dispatchEvent(new PopStateEvent('popstate', { state: null }))

    expect(window.location.href).toBe(guarded)
    expect(onBlocked).toHaveBeenCalledTimes(1)
  } finally {
    second.release()
  }
})
