// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { readWindowKey, writeWindowKey } from './window-storage'

const KEY = 'hermes.desktop.sessionTiles.v2'

beforeEach(() => {
  window.localStorage.clear()
  window.sessionStorage.clear()
})

afterEach(() => window.history.replaceState(null, '', '/'))

describe('a window keeps its own tabs (#178649)', () => {
  it('a refresh brings back this window’s set, not the one another window saved after it', () => {
    writeWindowKey(KEY, 'mine')
    window.localStorage.setItem(KEY, 'another window')
    expect(readWindowKey(KEY)).toBe('mine')

    // Closing every tab is a set too.
    writeWindowKey(KEY, null)
    window.localStorage.setItem(KEY, 'another window')
    expect(readWindowKey(KEY)).toBeNull()

    // The next launch has no copy of its own: it opens with the saved set.
    window.sessionStorage.clear()
    expect(readWindowKey(KEY)).toBe('another window')
  })

  it.each(['?peer=1', '?win=hud', '?win=secondary'])('an extra window (%s) never replaces the saved set', search => {
    window.localStorage.setItem(KEY, 'main window')
    window.history.replaceState(null, '', `/${search}`)
    writeWindowKey(KEY, 'extra')

    expect(window.localStorage.getItem(KEY)).toBe('main window')
    expect(readWindowKey(KEY)).toBe('extra')
  })
})
