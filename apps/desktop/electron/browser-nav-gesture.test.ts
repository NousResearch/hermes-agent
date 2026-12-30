import { describe, expect, it } from 'vitest'

import { browserNavOwner } from './browser-nav-gesture'

describe('browserNavOwner', () => {
  it('lets a focused preview page take the gesture on every platform', () => {
    expect(browserNavOwner('app-command', true, 'linux')).toBe('guest')
    expect(browserNavOwner('app-command', true, 'win32')).toBe('guest')
    expect(browserNavOwner('swipe', true, 'darwin')).toBe('guest')
  })

  it('leaves a Linux app command to Chromium, which already walks the host history', () => {
    expect(browserNavOwner('app-command', false, 'linux')).toBe('native')
  })

  it('suppresses Chromium on Windows and lets the renderer press handler take one step', () => {
    expect(browserNavOwner('app-command', false, 'win32')).toBe('renderer')
  })

  it('walks the host history itself for a swipe, which never reaches the renderer', () => {
    expect(browserNavOwner('swipe', false, 'darwin')).toBe('host')
  })
})
