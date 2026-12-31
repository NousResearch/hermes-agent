// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

const setPlatform = (value: string) => Object.defineProperty(navigator, 'platform', { configurable: true, value })

afterEach(() => setPlatform(''))

describe('pane focus defaults', () => {
  it.each([
    ['Linux x86_64', 'alt+shift'],
    ['Win32', 'mod+alt'],
    ['MacIntel', 'mod+alt']
  ])('on %s ships %s + arrows, which fire while typing', async (platform, chord) => {
    vi.resetModules()
    setPlatform(platform)
    const { keybindAction } = await import('./actions')
    const { actionAllowedInInput } = await import('./combo')

    for (const side of ['Left', 'Right', 'Up', 'Down']) {
      const combo = `${chord}+${side.toLowerCase()}`

      expect(keybindAction(`view.focusPane${side}`)?.defaults).toEqual([combo])
      expect(actionAllowedInInput(`view.focusPane${side}`, combo)).toBe(true)
    }

    // Arrow chords of other actions, and a plain word-jump, stay with the text.
    expect(actionAllowedInInput('session.next', 'alt+shift+left')).toBe(false)
    expect(actionAllowedInInput('view.focusPaneLeft', 'alt+left')).toBe(false)
  })
})
