import { describe, expect, it } from 'vitest'

import { fromFramelessEvent, toFramelessWire } from './voice-live'

// The ChatGPT-subscription lane (gpt-live-1-codex) runs Codex's frameless data-channel
// dialect and rejects the public `session.*.append` events with "Invalid value".

describe('toFramelessWire', () => {
  it('sends commentary as speakable session context', () => {
    expect(toFramelessWire({ content: 'Listo.', delegation_id: null, event_id: 'say_1', type: 'session.commentary.append' })).toEqual([
      { channel: 'speakable', content: [{ text: 'Listo.', type: 'input_text' }], type: 'session.context.append' }
    ])
  })

  it('routes a delegation id to delegation context', () => {
    expect(toFramelessWire({ content: 'Corriendo tests', delegation_id: 'del_7', event_id: 'think_2', type: 'session.thinking.append' })).toEqual([
      {
        channel: 'commentary',
        content: [{ text: 'Corriendo tests', type: 'input_text' }],
        delegation_item_id: 'del_7',
        type: 'delegation.context.append'
      }
    ])
  })

  it('keeps instructions quiet', () => {
    expect(toFramelessWire({ content: 'Be brief.', delegation_id: null, event_id: 'instr_3', type: 'session.instructions.append' })[0]).toMatchObject({
      channel: 'commentary',
      type: 'session.context.append'
    })
  })

  it('maps mute and unmute to input_audio pause and resume', () => {
    expect(toFramelessWire({ event_id: 'mute_4', type: 'session.input_audio.mute' })).toEqual([{ type: 'input_audio.pause' }])
    expect(toFramelessWire({ event_id: 'unmute_5', type: 'session.input_audio.unmute' })).toEqual([{ type: 'input_audio.resume' }])
  })

  it('splits long text at 500 UTF-8 bytes without breaking characters', () => {
    const text = 'ñ'.repeat(600) // 2 bytes each: 1200 bytes
    const frames = toFramelessWire({ content: text, delegation_id: null, type: 'session.commentary.append' })

    expect(frames).toHaveLength(3)
    const parts = frames.map(frame => (frame.content as Array<{ text: string }>)[0].text)
    expect(parts.join('')).toBe(text)
    expect(parts.every(part => new TextEncoder().encode(part).length <= 500)).toBe(true)
  })

  it('passes other events through unchanged', () => {
    expect(toFramelessWire({ type: 'session.close' })).toEqual([{ type: 'session.close' }])
  })
})

describe('fromFramelessEvent', () => {
  it('reads transcripts off item.text', () => {
    expect(fromFramelessEvent({ end_ms: 900, item: { text: 'check my calendar' }, start_ms: 100, type: 'input_transcript.added' })).toEqual({
      delta: 'check my calendar',
      end_ms: 900,
      start_ms: 100,
      type: 'session.input_transcript.delta'
    })
    expect(fromFramelessEvent({ item: { end_ms: 5, start_ms: 2, text: 'Sure.' }, type: 'output_transcript.added' })).toEqual({
      delta: 'Sure.',
      end_ms: 5,
      start_ms: 2,
      type: 'session.output_transcript.delta'
    })
  })

  it('turns a frameless delegation into session.delegation.created', () => {
    const created = {
      item: { content: [{ text: 'calendar', type: 'input_text' }], handoff_id: 'h1', id: 'item_9', target: 'client', type: 'delegation' },
      type: 'delegation.created'
    }

    expect(fromFramelessEvent(created)).toEqual({
      delegation: { id: 'item_9', target: 'client', type: 'delegation' },
      type: 'session.delegation.created'
    })
  })

  it('passes other events through unchanged', () => {
    const closed = { reason: 'client', type: 'session.closed' }

    expect(fromFramelessEvent(closed)).toBe(closed)
  })
})
