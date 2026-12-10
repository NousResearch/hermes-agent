// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { allPaneIds, findGroupOfPane, type LayoutNode } from '@/components/pane-shell/tree/model'
import { layoutPresetResting, LAYOUTS_AREA } from '@/components/pane-shell/tree/presets'
import { registry } from '@/contrib/registry'

import { registerLayoutPresets, TERMINAL_CENTER_TREE } from './layout-presets'

// The terminal-center preset answers a layout the bundled shelves did not have:
// the terminal opens in the CENTER panel (a tab in the main zone beside the
// chat, full height) instead of a rail under the right sidebars, while files and
// review keep the right column so no zone is left empty.

const groupOf = (tree: LayoutNode, pane: string) => findGroupOfPane(tree, pane)

let dispose: (() => void) | undefined

beforeEach(() => {
  dispose = registerLayoutPresets()
})

afterEach(() => {
  dispose?.()
  dispose = undefined
})

describe('terminal-center preset', () => {
  it('is registered as an advanced preset', () => {
    const preset = registry.getArea(LAYOUTS_AREA).find(entry => entry.id === 'terminal-center')

    expect(preset).toBeDefined()
    expect(preset?.title).toBe('Terminal center')
  })

  it('places the terminal in the same zone as the chat', () => {
    const main = groupOf(TERMINAL_CENTER_TREE, 'workspace')

    expect(main).not.toBeNull()
    expect(main?.panes).toEqual(['workspace', 'terminal'])
    // The chat stays the zone's active tab, so the preset opens on the chat and
    // the terminal takes the zone when it is revealed.
    expect(main?.active).toBe('workspace')
    expect(groupOf(TERMINAL_CENTER_TREE, 'terminal')).toBe(main)
  })

  it('keeps files and review in the right column, not behind the chat', () => {
    const files = groupOf(TERMINAL_CENTER_TREE, 'files')
    const review = groupOf(TERMINAL_CENTER_TREE, 'review')
    const main = groupOf(TERMINAL_CENTER_TREE, 'workspace')

    expect(files).not.toBeNull()
    expect(review).not.toBeNull()
    expect(files).not.toBe(main)
    expect(review).not.toBe(main)
    expect(groupOf(TERMINAL_CENTER_TREE, 'sessions')).not.toBe(main)
  })

  it('places every pane exactly once', () => {
    const ids = allPaneIds(TERMINAL_CENTER_TREE)

    expect(ids.slice().sort()).toEqual(['files', 'review', 'sessions', 'terminal', 'workspace'])
    expect(new Set(ids).size).toBe(ids.length)
  })

  it('rests files and review but opens the terminal', () => {
    const resting = layoutPresetResting('terminal-center')

    expect(resting.has('files')).toBe(true)
    expect(resting.has('review')).toBe(true)
    // A resting terminal would apply with nothing in the center panel.
    expect(resting.has('terminal')).toBe(false)
  })
})
