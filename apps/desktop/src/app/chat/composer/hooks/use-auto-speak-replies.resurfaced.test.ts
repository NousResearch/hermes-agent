import { describe, expect, it } from 'vitest'

import { resurfacedTurn } from './use-auto-speak-replies'

const at = (minute: number) => 1_000 + minute * 60

describe('resurfacedTurn', () => {
  it('flags an older user row copied after a newer one', () => {
    const messages = [
      { id: 'u-check', role: 'user', timestamp: at(120) },
      { id: 'a-check', role: 'assistant', timestamp: at(121) },
      { id: 'u-open-copy', role: 'user', timestamp: at(5) },
      { id: 'a-stale', role: 'assistant', timestamp: at(95) }
    ]

    expect(resurfacedTurn(messages, 'a-stale')).toBe(true)
    expect(resurfacedTurn(messages, 'a-check')).toBe(false)
  })

  it('does not flag turns in time order, or rows without timestamps', () => {
    const messages = [
      { id: 'u1', role: 'user', timestamp: at(5) },
      { id: 'a1', role: 'assistant' },
      { id: 'u2', role: 'user' },
      { id: 'a2', role: 'assistant' }
    ]

    expect(resurfacedTurn(messages, 'a1')).toBe(false)
    expect(resurfacedTurn(messages, 'a2')).toBe(false)
  })
})
