import { describe, expect, it } from 'vitest'

import { isLetterKey } from './letter-key'

describe('isLetterKey', () => {
  it('follows the character a Latin layout types, whatever the physical key', () => {
    expect(isLetterKey({ code: 'KeyW', key: 'W' }, 'w')).toBe(true)
    // Dvorak types "w" on the comma key; AZERTY types "z" on KeyW.
    expect(isLetterKey({ code: 'Comma', key: 'w' }, 'w')).toBe(true)
    expect(isLetterKey({ code: 'KeyW', key: 'z' }, 'w')).toBe(false)
  })

  it('falls back to the physical key when the layout types another script', () => {
    // Russian, Greek and Hebrew letters on the C key.
    for (const key of ['с', 'С', 'ψ', 'ב']) {
      expect(isLetterKey({ code: 'KeyC', key }, 'c')).toBe(true)
      expect(isLetterKey({ code: 'KeyC', key }, 'v')).toBe(false)
    }
  })

  it('ignores composition, named keys and punctuation', () => {
    expect(isLetterKey({ code: 'KeyC', isComposing: true, key: 'ㅊ' }, 'c')).toBe(false)
    expect(isLetterKey({ code: 'KeyC', key: 'Process' }, 'c')).toBe(false)
    expect(isLetterKey({ code: 'KeyW', key: ',' }, 'w')).toBe(false)
    expect(isLetterKey({}, 'c')).toBe(false)
  })
})
