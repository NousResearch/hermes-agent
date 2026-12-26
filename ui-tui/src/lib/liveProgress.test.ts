import { describe, expect, it } from 'vitest'

import type { Msg } from '../types.js'

import { appendToolShelfMessage, canHoldToolShelf, isTodoDone } from './liveProgress.js'

describe('isTodoDone', () => {
  it('only treats non-empty all-completed/cancelled lists as done', () => {
    expect(isTodoDone([])).toBe(false)
    expect(isTodoDone([{ content: 'x', id: 'x', status: 'completed' }])).toBe(true)
    expect(isTodoDone([{ content: 'x', id: 'x', status: 'in_progress' }])).toBe(false)
    expect(
      isTodoDone([
        { content: 'x', id: 'x', status: 'completed' },
        { content: 'y', id: 'y', status: 'cancelled' }
      ])
    ).toBe(true)
  })
})

describe('tool shelf helpers', () => {
  it('recognizes contextual thinking shelves as holders', () => {
    expect(canHoldToolShelf({ kind: 'trail', role: 'system', text: '', thinking: 'plan' })).toBe(true)
    expect(canHoldToolShelf({ kind: 'trail', role: 'system', text: '', tools: ['one ✓'] })).toBe(true)
    expect(canHoldToolShelf({ role: 'assistant', text: 'done' })).toBe(false)
  })
})

describe('appendToolShelfMessage', () => {
  it('merges adjacent tool shelves into one contextual shelf', () => {
    const merged = appendToolShelfMessage([{ kind: 'trail', role: 'system', text: '', tools: ['one ✓'] }], {
      kind: 'trail',
      role: 'system',
      text: '',
      tools: ['two ✓']
    })

    expect(merged).toEqual([{ kind: 'trail', role: 'system', text: '', tools: ['one ✓', 'two ✓'] }])
  })

  it('adds tools to the nearest contextual thinking shelf', () => {
    const merged = appendToolShelfMessage(
      [{ kind: 'trail', role: 'system', text: '', thinking: 'plan', tools: ['one ✓'] }],
      { kind: 'trail', role: 'system', text: '', tools: ['two ✓'] }
    )

    expect(merged).toEqual([{ kind: 'trail', role: 'system', text: '', thinking: 'plan', tools: ['one ✓', 'two ✓'] }])
  })

  it('attaches tools to the nearest thinking block instead of jumping back past it', () => {
    const prev: Msg[] = [
      { kind: 'trail', role: 'system', text: '', thinking: 'plan', tools: ['one ✓'] },
      { kind: 'trail', role: 'system', text: '', thinking: 'more plan' }
    ]

    const merged = appendToolShelfMessage(prev, {
      kind: 'trail',
      role: 'system',
      text: '',
      tools: ['two ✓']
    })

    expect(merged).toHaveLength(2)
    expect(merged[0]).toEqual({
      kind: 'trail',
      role: 'system',
      text: '',
      thinking: 'plan',
      tools: ['one ✓']
    })
    expect(merged[1]).toEqual({
      kind: 'trail',
      role: 'system',
      text: '',
      thinking: 'more plan',
      tools: ['two ✓']
    })
  })

  it('keeps a chronological thinking/tool/thinking/tool stream in chronological order', () => {
    const events: Msg[] = [
      { kind: 'trail', role: 'system', text: '', thinking: 'plan' },
      { kind: 'trail', role: 'system', text: '', tools: ['one ✓'] },
      { kind: 'trail', role: 'system', text: '', thinking: 'more plan' },
      { kind: 'trail', role: 'system', text: '', tools: ['two ✓'] },
      { kind: 'trail', role: 'system', text: '', tools: ['three ✓'] }
    ]

    const reduced = events.reduce<Msg[]>((acc, msg) => appendToolShelfMessage(acc, msg), [])

    expect(reduced).toHaveLength(2)
    expect(reduced[0]).toEqual({
      kind: 'trail',
      role: 'system',
      text: '',
      thinking: 'plan',
      tools: ['one ✓']
    })
    expect(reduced[1]).toEqual({
      kind: 'trail',
      role: 'system',
      text: '',
      thinking: 'more plan',
      tools: ['two ✓', 'three ✓']
    })
  })

  it('starts a new shelf across assistant text boundaries', () => {
    const merged = appendToolShelfMessage(
      [
        { kind: 'trail', role: 'system', text: '', tools: ['one ✓'] },
        { role: 'assistant', text: 'done' }
      ],
      { kind: 'trail', role: 'system', text: '', tools: ['two ✓'] }
    )

    expect(merged).toHaveLength(3)
  })

  it("keeps a tool's image under its own call: the next call starts a new shelf below it", () => {
    const image: Msg = { images: ['/tmp/a.png'], kind: 'image', role: 'system', text: '' }

    const events: Msg[] = [
      { kind: 'trail', role: 'system', text: '', tools: ['read_file a.png ✓'] },
      image,
      { kind: 'trail', role: 'system', text: '', tools: ['terminal ls ✓'] }
    ]

    // The live stream (groupedSegments) and settled history both fold through appendToolShelfMessage.
    expect(events.reduce<Msg[]>((acc, msg) => appendToolShelfMessage(acc, msg), [])).toEqual(events)
  })

  it('does not reach past an image to a thinking holder above it', () => {
    const merged = appendToolShelfMessage(
      [
        { kind: 'trail', role: 'system', text: '', thinking: 'plan' },
        { images: ['/tmp/a.png'], kind: 'image', role: 'system', text: '' }
      ],
      { kind: 'trail', role: 'system', text: '', tools: ['two ✓'] }
    )

    expect(merged).toHaveLength(3)
  })
})
