import { afterEach, describe, expect, it, vi } from 'vitest'

import { isComposerChord } from '@/lib/keybinds/chords'

import { isMacPlatform, resolveSurfaceColor, shouldOwnAddSelectionShortcut } from './selection'

const key = (init: Partial<KeyboardEvent> & { key: string }) =>
  ({
    altKey: false,
    ctrlKey: false,
    metaKey: false,
    shiftKey: false,
    type: 'keydown',
    ...init
  }) as KeyboardEvent

/** Chord that the composer-focus ladder accepts on this host. */
const addSelectionKey = () => (isMacPlatform() ? key({ key: 'l', metaKey: true }) : key({ key: 'l', ctrlKey: true }))

describe('resolveSurfaceColor', () => {
  afterEach(async () => {
    await new Promise(resolve => requestAnimationFrame(() => resolve(undefined)))
    vi.restoreAllMocks()
  })

  it('probes the surface once per turn when two terminals mount together', () => {
    const appends: Node[] = []
    vi.spyOn(document.body, 'appendChild').mockImplementation(node => {
      appends.push(node)

      return node
    })
    vi.spyOn(window, 'getComputedStyle').mockReturnValue({ backgroundColor: 'rgb(1, 2, 3)' } as CSSStyleDeclaration)

    expect(resolveSurfaceColor('#ffffff')).toBe('rgb(1, 2, 3)')
    expect(resolveSurfaceColor('#000000')).toBe('rgb(1, 2, 3)')
    expect(appends).toHaveLength(1)
  })
})

describe('shouldOwnAddSelectionShortcut', () => {
  it('only the active tab claims the add-selection shortcut when text is selected (#76116)', () => {
    const chord = addSelectionKey()

    expect(shouldOwnAddSelectionShortcut(chord, { active: true, hasSelection: true })).toBe(true)

    // Inactive mounted tabs must not also fire — that was the N-pill bug.
    expect(shouldOwnAddSelectionShortcut(chord, { active: false, hasSelection: true })).toBe(false)
  })

  it('never claims the shortcut with no selection so clear-screen still reaches the shell', () => {
    const chord = addSelectionKey()

    expect(shouldOwnAddSelectionShortcut(chord, { active: true, hasSelection: false })).toBe(false)
    expect(isComposerChord(chord)).toBe(true)
  })
})
