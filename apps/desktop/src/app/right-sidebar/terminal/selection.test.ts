// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { isComposerChord } from '@/lib/keybinds/chords'

import { isMacPlatform, resolveSurfaceColor, shouldOwnAddSelectionShortcut, terminalSelectionAnchor } from './selection'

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
    vi.restoreAllMocks()
    await Promise.resolve()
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

  it('re-reads the new theme in a theme-switch rAF registered before a same-turn probe', async () => {
    const queue: FrameRequestCallback[] = []
    vi.spyOn(window, 'requestAnimationFrame').mockImplementation(cb => {
      queue.push(cb)

      return queue.length
    })

    let currentBg = 'rgb(255, 255, 255)'
    vi.spyOn(window, 'getComputedStyle').mockImplementation(
      () => ({ backgroundColor: currentBg }) as CSSStyleDeclaration
    )

    let resolvedInThemeRaf = ''
    window.requestAnimationFrame(() => {
      resolvedInThemeRaf = resolveSurfaceColor('#000000')
    })

    expect(resolveSurfaceColor('#ffffff')).toBe('rgb(255, 255, 255)')
    await Promise.resolve()

    currentBg = 'rgb(16, 18, 24)'

    while (queue.length > 0) {
      queue.shift()!(16)
    }

    expect(resolvedInThemeRaf).toBe('rgb(16, 18, 24)')
  })

  it('does not cache a caller fallback when the computed surface is transparent', () => {
    vi.spyOn(window, 'getComputedStyle').mockReturnValue({ backgroundColor: 'rgba(0, 0, 0, 0)' } as CSSStyleDeclaration)

    expect(resolveSurfaceColor('#ffffff')).toBe('#ffffff')
    expect(resolveSurfaceColor('#0f1117')).toBe('#0f1117')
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

describe('terminalSelectionAnchor', () => {
  const domRect = (left: number, top: number, width: number, height: number): DOMRect =>
    ({
      bottom: top + height,
      height,
      left,
      right: left + width,
      top,
      width,
      x: left,
      y: top,
      toJSON: () => ({})
    }) as DOMRect

  it('converts selection screen bounds into the scaled terminal-instance containing block space', () => {
    const instance = document.createElement('div')
    const host = document.createElement('div')
    const selectionLayer = document.createElement('div')
    selectionLayer.className = 'xterm-selection'
    const selectionBox = document.createElement('div')
    selectionLayer.appendChild(selectionBox)
    host.appendChild(selectionLayer)
    instance.appendChild(host)

    // Parent instance is at 1.5× CSS zoom while host is counter-zoomed to 1×.
    Object.defineProperty(instance, 'currentCSSZoom', { configurable: true, value: 1.5 })
    Object.defineProperty(host, 'currentCSSZoom', { configurable: true, value: 1 })
    instance.getBoundingClientRect = () => domRect(300, 150, 900, 600)
    host.getBoundingClientRect = () => domRect(330, 150, 840, 582)
    selectionBox.getBoundingClientRect = () => domRect(450, 300, 180, 24)

    const anchor = terminalSelectionAnchor(host)
    // (450 - 300) / 1.5 = 100, (324 - 150) / 1.5 + 4 = 120
    expect(anchor).toEqual({ left: 100, top: 120 })
  })
})
