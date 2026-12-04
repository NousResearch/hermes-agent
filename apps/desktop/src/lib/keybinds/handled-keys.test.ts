import { describe, expect, it } from 'vitest'

import { keybindHandled, markKeybindHandled, verticalArrowClaimedByKeybind } from './handled-keys'

const keydown = (init: KeyboardEventInit) => new KeyboardEvent('keydown', init)

describe('verticalArrowClaimedByKeybind', () => {
  it('claims ↑/↓ only when the dispatcher ran an action on that keydown', () => {
    const altDown = keydown({ key: 'ArrowDown', code: 'ArrowDown', altKey: true })
    const altUp = keydown({ key: 'ArrowUp', code: 'ArrowUp', altKey: true })

    // Not dispatched: the composer keeps plain ↑/↓ (history, queue, menus).
    expect(verticalArrowClaimedByKeybind(altDown)).toBe(false)
    expect(verticalArrowClaimedByKeybind(keydown({ key: 'ArrowUp', code: 'ArrowUp' }))).toBe(false)

    markKeybindHandled(altDown)
    markKeybindHandled(altUp)

    expect(keybindHandled(altDown)).toBe(true)
    expect(verticalArrowClaimedByKeybind(altDown)).toBe(true)
    expect(verticalArrowClaimedByKeybind(altUp)).toBe(true)
  })

  it('never claims other keys, even when handled', () => {
    const enter = keydown({ key: 'Enter', code: 'Enter', ctrlKey: true })

    markKeybindHandled(enter)

    expect(verticalArrowClaimedByKeybind(enter)).toBe(false)
  })
})
