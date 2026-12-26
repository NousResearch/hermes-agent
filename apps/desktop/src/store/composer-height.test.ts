// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $composerInputMax } from './composer-height'

describe('composer input height limit', () => {
  afterEach(() => {
    $composerInputMax.set(null)
    window.localStorage.clear()
  })

  it('defaults to the shell cap and is remembered in local storage', () => {
    expect($composerInputMax.get()).toBeNull()
    $composerInputMax.set(220)
    expect(window.localStorage.getItem('hermes.desktop.composerInputMax')).toBe('220')
  })

  it('pulls a stored value into the range it accepts, whole pixels', async () => {
    for (const [raw, expected] of [
      ['3', 24],
      ['180.4', 180],
      ['99999', 2000],
      ['"tall"', null]
    ] as const) {
      window.localStorage.setItem('hermes.desktop.composerInputMax', raw)
      vi.resetModules()
      const fresh = await import('./composer-height')
      expect(fresh.$composerInputMax.get()).toBe(expected)
    }
  })
})
