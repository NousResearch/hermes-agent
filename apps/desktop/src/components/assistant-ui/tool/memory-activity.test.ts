import { describe, expect, it } from 'vitest'

import { detectMemoryActivity, isMemoryTool } from './memory-activity'

describe('memory-activity', () => {
  it('identifies built-in memory tool targeting MEMORY.md and USER.md', () => {
    expect(isMemoryTool('memory')).toBe(true)

    expect(detectMemoryActivity('memory', { action: 'add', target: 'memory' })).toEqual({
      builtin: true,
      operation: 'save',
      provider: 'Built-in',
      target: 'MEMORY.md'
    })

    expect(detectMemoryActivity('memory', { action: 'replace', target: 'user' })).toEqual({
      builtin: true,
      operation: 'update',
      provider: 'Built-in',
      target: 'USER.md'
    })

    expect(detectMemoryActivity('memory', { action: 'remove' })).toEqual({
      builtin: true,
      operation: 'remove',
      provider: 'Built-in',
      target: 'MEMORY.md'
    })
  })

  it('identifies external memory providers', () => {
    expect(detectMemoryActivity('hindsight_recall')).toMatchObject({
      builtin: false,
      operation: 'recall',
      provider: 'Hindsight'
    })

    expect(detectMemoryActivity('honcho_save_observation')).toMatchObject({
      builtin: false,
      operation: 'save',
      provider: 'Honcho'
    })

    expect(detectMemoryActivity('mcp__mem0__search_memories')).toMatchObject({
      builtin: false,
      operation: 'recall',
      provider: 'Mem0'
    })

    expect(detectMemoryActivity('obsidian_reflect')).toMatchObject({
      builtin: false,
      operation: 'reflect',
      provider: 'Obsidian'
    })
  })

  it('returns null for non-memory tools', () => {
    expect(isMemoryTool('read_file')).toBe(false)
    expect(detectMemoryActivity('read_file')).toBeNull()
  })
})
