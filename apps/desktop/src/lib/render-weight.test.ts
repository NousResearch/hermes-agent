import { describe, expect, it } from 'vitest'

import {
  messageHeightEntry,
  messagePaintWeight,
  messageStoreWeight,
  RENDER_WEIGHT_CHARS,
  turnHeightWeight
} from './render-weight'

const bigResult = (chars: number) => ({
  type: 'tool-call',
  toolName: 'skill_view',
  args: { name: 'hermes-agent' },
  result: { content: 'x'.repeat(chars) }
})

describe('messageStoreWeight', () => {
  it('charges large text and tool results by character cost, not only part count', () => {
    const text = [{ type: 'text', text: 'x'.repeat(RENDER_WEIGHT_CHARS * 3) }]

    expect(messageStoreWeight(text)).toBe(4)
    expect(messageStoreWeight([bigResult(RENDER_WEIGHT_CHARS * 100)])).toBeGreaterThanOrEqual(101)
  })

  it('handles circular tool payloads without recursing forever', () => {
    const result: { content: string; self?: unknown } = { content: 'ok' }
    result.self = result

    expect(messageStoreWeight([{ type: 'tool-call', result }])).toBe(2)
  })

  it('bounds a single enormous payload', () => {
    const enormous = messageStoreWeight([bigResult(RENDER_WEIGHT_CHARS * 10_000)])

    expect(enormous).toBeLessThanOrEqual(302)
  })
})

describe('messagePaintWeight', () => {
  it('prices a settled activity row as the one line it renders, not its payload', () => {
    const heavy = messagePaintWeight([bigResult(RENDER_WEIGHT_CHARS * 100)])

    // The whole point: a collapsed tool row costs the same whether it wraps
    // 200 bytes or 50KB, because the payload sits behind a closed disclosure.
    expect(heavy).toBe(messagePaintWeight([bigResult(200)]))
    expect(heavy).toBeLessThan(messageStoreWeight([bigResult(RENDER_WEIGHT_CHARS * 100)]))
  })

  it('charges a reasoning block one collapsed header', () => {
    const thought = [{ type: 'reasoning', text: 'x'.repeat(RENDER_WEIGHT_CHARS * 20) }]

    expect(messagePaintWeight(thought)).toBe(1)
  })

  it('charges rendered markdown its real character cost', () => {
    const text = [{ type: 'text', text: 'x'.repeat(RENDER_WEIGHT_CHARS * 3) }]

    expect(messagePaintWeight(text)).toBe(4)
  })

  it('charges a diff by size — FileDiffPanel really does mount a row per line', () => {
    const diff = Array.from({ length: 400 }, (_, i) => `+line ${i}`).join('\n')

    const patch = messagePaintWeight([
      { type: 'tool-call', toolName: 'patch', args: { path: 'a.ts' }, result: { inline_diff: diff } }
    ])

    expect(patch).toBeGreaterThan(5)
  })

  it('prices an image card flat, however long its data URL', () => {
    const card = (chars: number) => [
      {
        type: 'tool-call',
        toolName: 'image_generate',
        args: {},
        result: { image: `data:image/png;base64,${'A'.repeat(chars)}` }
      }
    ]

    expect(messagePaintWeight(card(10_000_000))).toBe(messagePaintWeight(card(80)))
  })

  it('charges nothing for a row that renders nothing', () => {
    const hoisted = [
      {
        type: 'tool-call',
        toolName: 'todo',
        args: { todos: Array.from({ length: 40 }, (_, i) => ({ content: `t${i}` })) }
      },
      { type: 'tool-call', toolName: 'react_to_message', args: { emoji: '❤️' } }
    ]

    // Floors at 1: a message always occupies at least a row of the transcript.
    expect(messagePaintWeight(hoisted)).toBe(1)
  })

  it('keeps a tool-heavy turn far cheaper to paint than to hold', () => {
    // The measured shape behind the bad threshold: a dozen collapsed activity
    // rows and a little prose. It paints as ~a dozen lines and used to be
    // priced as an entire DOM page.
    const parts = Array.from({ length: 12 }, () => bigResult(4_000)).concat([
      { type: 'text', text: 'x'.repeat(600) } as unknown as ReturnType<typeof bigResult>
    ])

    expect(messagePaintWeight(parts)).toBeLessThan(messageStoreWeight(parts) / 5)
  })

  it('bounds a message of many enormous parts', () => {
    const parts = Array.from({ length: 50 }, () => ({
      type: 'text',
      text: 'x'.repeat(RENDER_WEIGHT_CHARS * 500)
    }))

    // One ceiling for the whole message — not one per part.
    expect(messagePaintWeight(parts)).toBeLessThanOrEqual(350)
  })
})

describe('turnHeightWeight', () => {
  const turn = (...messages: unknown[]) => turnHeightWeight(messages.map(messageHeightEntry))
  const call = (toolName: string, result: unknown = { ok: true }) => ({ args: {}, result, toolName, type: 'tool-call' })
  const many = (count: number, part: unknown) => Array.from({ length: count }, () => part)

  it('prices folded file edits as collapsed rows without altering messagePaintWeight', () => {
    const write = [
      {
        args: { content: 'x'.repeat(89_000), path: '/tmp/big.ts' },
        result: { ok: true },
        toolCallId: 'c1',
        toolName: 'write_file',
        type: 'tool-call'
      }
    ]
    const patch = [{ args: { new_string: 'y'.repeat(89_000) }, toolName: 'patch', type: 'tool-call' }]
    const edit = [{ args: { content: 'z'.repeat(89_000) }, toolName: 'edit_file', type: 'tool-call' }]

    expect(messagePaintWeight(write)).toBeGreaterThan(100)
    expect(turn(write)).toBe(1)
    expect(turn(patch)).toBe(1)
    expect(turn(edit)).toBe(1)
  })

  it('prices image/file parts as fixed cards and ignores inline base64 data URLs while keeping prose weight', () => {
    const bigB64 = 'A'.repeat(89_000)
    const image = [{ image: `data:image/png;base64,${bigB64}`, type: 'image' }]
    const file = [{ data: `data:application/pdf;base64,${bigB64}`, type: 'file' }]
    const inlineText = [{ text: `![shot](data:image/png;base64,${bigB64})`, type: 'text' }]
    const prose = [{ text: 'word '.repeat(2000), type: 'text' }]

    expect(turn(image)).toBe(6)
    expect(turn(file)).toBe(6)
    expect(turn(inlineText)).toBe(2)
    expect(turn(prose)).toBe(messagePaintWeight(prose))
  })
  it('prices everything that folds into the work line as one row, however the turn is split into messages', () => {
    const thought = { text: 'x'.repeat(4000), type: 'reasoning' }
    const answer = { text: 'Done.', type: 'text' }

    expect(turn(many(100, call('read_file')))).toBe(1)
    expect(turn(many(20, thought))).toBe(1)
    expect(turn(many(5, call('delegate_task')))).toBe(1)
    expect(turn([call('clarify'), call('manage_connections'), thought])).toBe(1)
    // One bubble from history, or one per step while the chat was live.
    expect(turn([...many(30, call('terminal')), answer])).toBe(3)
    expect(turn(...many(30, [call('terminal')]), [answer])).toBe(3)
  })

  it('keeps the height of what the fold leaves on screen', () => {
    expect(turn([call('read_file'), call('image_generate')])).toBe(7)
    // An unanswered Connect card stays out of the fold.
    expect(turn([{ args: {}, toolName: 'manage_connections', type: 'tool-call' }])).toBe(6)
    // Text-only turns are the sum of their messages, as before.
    expect(turn([{ text: 'hi', type: 'text' }], [{ text: 'x'.repeat(1024), type: 'text' }])).toBe(5)
    expect(turn([], undefined)).toBe(2)
  })
})
