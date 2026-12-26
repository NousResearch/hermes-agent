import { describe, expect, it } from 'vitest'

import { hydrationTarget } from './hydration-target'

describe('hydrationTarget', () => {
  it('accepts the opened id and its aliases, and nothing else', () => {
    const target = hydrationTarget('reset-tip', [' owner-root ', 'reset-tip', ' '])

    expect(target.matches('reset-tip')).toBe(true)
    expect(target.matches('owner-root')).toBe(true)
    expect(target.matches('some-other-chat')).toBe(false)
    expect(target.matches('')).toBe(false)
    expect(target.matches(null)).toBe(false)
  })

  it('accepts only the opened id when there are no aliases', () => {
    const target = hydrationTarget('chat')

    expect(target.matches('chat')).toBe(true)
    expect(target.matches('owner-root')).toBe(false)
  })

  it('prefers the opened tile over an alias tile, whatever their order', () => {
    const target = hydrationTarget('reset-tip', ['owner-root'])
    const other = { storedSessionId: 'some-other-chat' }
    const owner = { storedSessionId: 'owner-root' }
    const tip = { storedSessionId: 'reset-tip' }

    expect(target.findTile([other, owner, tip])).toBe(tip)
    expect(target.findTile([other, owner])).toBe(owner)
    expect(target.findTile([other])).toBeUndefined()
  })

  it('reports where the selection ended up', () => {
    const target = hydrationTarget('reset-tip', ['owner-root'])

    expect(target.selectionDetails('owner-root')).toEqual({
      selectedStoredSessionId: 'owner-root',
      selectionSettled: true,
      storedSessionId: 'reset-tip'
    })
    expect(target.selectionDetails(null)).toEqual({
      selectedStoredSessionId: '',
      selectionSettled: false,
      storedSessionId: 'reset-tip'
    })
  })
})
