import { describe, expect, it } from 'vitest'

import { $urlChips, setUrlChipsForTest, setUrlChipsFromConfig } from './url-chips'

describe('display.url_chips', () => {
  it('chips by default, matching every release before the setting existed', () => {
    setUrlChipsFromConfig(undefined)
    expect($urlChips.get()).toBe(true)
  })

  it('keeps links as plain text for an explicit off, in any spelling YAML hands back', () => {
    for (const off of [false, 'false', 0, 'off', 'no']) {
      setUrlChipsFromConfig(off)
      expect($urlChips.get(), `value ${JSON.stringify(off)}`).toBe(false)
    }
  })

  it('stays on for anything that is not an explicit off', () => {
    for (const on of [true, 'true', 1, 'on', 'yes', '', 'sometimes']) {
      setUrlChipsFromConfig(on)
      expect($urlChips.get(), `value ${JSON.stringify(on)}`).toBe(true)
    }
  })

  it('exposes a seam for tests that do not want a config round-trip', () => {
    setUrlChipsForTest(false)
    expect($urlChips.get()).toBe(false)
    setUrlChipsForTest(true)
    expect($urlChips.get()).toBe(true)
  })
})
