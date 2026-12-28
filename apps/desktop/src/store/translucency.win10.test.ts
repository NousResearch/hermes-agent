// @vitest-environment jsdom
import { describe, expect, it, vi } from 'vitest'

// Simulate Windows 10: pin the platform to Win32 AND tell the preload bridge
// that glass is unsupported (Electron computes `glassSupported` from
// `os.release()`, so Win10 — below the 22H2 floor — reports false). Both must
// be in place BEFORE the store module is evaluated (hoisted above the imports)
// so GLASS_SUPPORTED resolves false and GLASS_IS_WINDOWS collapses to false.
//
// That is the exact shape of the bug this test guards: the $translucency
// computed used to pass GLASS_IS_WINDOWS as the "isWindows" argument to
// resolveTranslucency. On Win10 glass is unsupported, so GLASS_IS_WINDOWS is
// false and the fallback defaults came from the MAC table instead of the
// WINDOWS table. The fix passes isWindowsPlatform() instead, which is true
// on Win32 regardless of glass support.
vi.hoisted(() => {
  Object.defineProperty(globalThis.navigator, 'platform', { configurable: true, value: 'Win32' })
  Object.defineProperty(globalThis.window, 'hermesDesktop', {
    configurable: true,
    value: { glassSupported: false }
  })
})

import { defaultTranslucencyValues, windowOpacityFor } from '@hermes/shared/translucency'

import { $translucency, GLASS_SUPPORTED, setAppearance, setTranslucency } from './translucency'

// The Windows table must win on Win10, even when tint matches macOS.
const WINDOWS_DARK = defaultTranslucencyValues('dark', true, false)
const WINDOWS_LIGHT = defaultTranslucencyValues('light', true, false)

describe('Win10 translucency defaults (regression for #90824)', () => {
  it('runs its assertions for real in this environment', () => {
    // Guard the guard: if the platform pin or the glass bridge ever stops
    // landing, every assertion below silently tests the wrong table.
    expect(navigator.platform).toBe('Win32')
    expect(GLASS_SUPPORTED).toBe(false)
  })

  it('resolves an untouched profile to the WINDOWS defaults, not the mac ones', () => {
    // Untouched profile: no persisted book, so the store falls through to the
    // platform defaults. The store's initial appearance is dark.
    expect($translucency.get()).toEqual({ ...WINDOWS_DARK, mode: 'clear' })

    expect($translucency.get().material).not.toBe(defaultTranslucencyValues('dark', false).material)

    // Light appearance must resolve the windows light table too.
    setAppearance('light')
    expect($translucency.get()).toEqual({ ...WINDOWS_LIGHT, mode: 'clear' })
    expect($translucency.get().material).not.toBe(defaultTranslucencyValues('light', false).material)
  })
  // Without a glass material the lever fades the whole window, so the 29% glass
  // tint must not become a see-through window nobody asked for (#173839).
  it('keeps an untouched window solid and honours the slider once it moves', () => {
    for (const appearance of ['dark', 'light'] as const) {
      setAppearance(appearance)
      expect(windowOpacityFor($translucency.get()), appearance).toBe(1)
    }

    setTranslucency(29)
    expect(windowOpacityFor($translucency.get())).toBeLessThan(1)
  })
})
