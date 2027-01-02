import { describe, expect, it } from 'vitest'

import { withUniqueMessageIds } from './stored-ids'

describe('withUniqueMessageIds', () => {
  it('leaves already-unique ids untouched (same objects)', () => {
    const messages = [{ id: 'a' }, { id: 'b' }]

    const result = withUniqueMessageIds(messages)

    expect(result[0]).toBe(messages[0])
    expect(result[1]).toBe(messages[1])
  })

  it('suffixes later repeats in order and keeps the first id', () => {
    expect(withUniqueMessageIds([{ id: 'x' }, { id: 'x' }, { id: 'x' }]).map(m => m.id)).toEqual([
      'x',
      'x-dup-1',
      'x-dup-2'
    ])
  })

  it('never collides with an id that already looks like a suffix', () => {
    const ids = withUniqueMessageIds([{ id: 'x' }, { id: 'x-dup-1' }, { id: 'x' }]).map(m => m.id)

    expect(ids).toEqual(['x', 'x-dup-1', 'x-dup-2'])
    expect(new Set(ids).size).toBe(3)
  })
})
