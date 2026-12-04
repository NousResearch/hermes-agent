import { describe, expect, it } from 'vitest'

import { preprocessMarkdown } from './markdown-preprocess'
import { hasSpokenBlock, speakableReplyText, spokenBlockClosed, stripSpokenBlock } from './spoken-block'

const REPLY = '<spoken>Listo, te lo dejé en pantalla.</spoken>\n\n1. Uno\n2. Dos\n\nPendiente tuyo: ninguno'

describe('spoken block', () => {
  it('speaks only the block and shows only the rest', () => {
    expect(speakableReplyText(REPLY)).toBe('Listo, te lo dejé en pantalla.')
    expect(stripSpokenBlock(REPLY)).toBe('1. Uno\n2. Dos\n\nPendiente tuyo: ninguno')
    expect(hasSpokenBlock(REPLY)).toBe(true)
  })

  it('leaves a reply without the block untouched', () => {
    const plain = 'Hola. Todo bien.\n\n- a\n- b'
    expect(speakableReplyText(plain)).toBe(plain)
    expect(stripSpokenBlock(plain)).toBe(plain)
    expect(hasSpokenBlock(plain)).toBe(false)
  })

  it('only counts a block that opens the reply', () => {
    const late = 'Hecho.\n<spoken>no</spoken>'
    expect(speakableReplyText(late)).toBe(late)
    expect(stripSpokenBlock(late)).toBe(late)
    expect(speakableReplyText('<span>x</span>')).toBe('<span>x</span>')
  })

  it('grows monotonically while streaming, never leaking the tags or the written part', () => {
    let previous = ''

    for (let n = 0; n <= REPLY.length; n++) {
      const spoken = speakableReplyText(REPLY.slice(0, n))
      expect(spoken.startsWith(previous)).toBe(true)
      expect(spoken).not.toMatch(/[<>]/)
      expect(spoken).not.toContain('Uno')
      previous = spoken
    }

    expect(previous).toBe('Listo, te lo dejé en pantalla.')
  })

  it('hides a block that is still streaming from the chat', () => {
    for (let n = 0; n <= REPLY.indexOf('</spoken>') + 8; n++) {
      expect(stripSpokenBlock(REPLY.slice(0, n))).toBe('')
    }
  })

  it('accepts leading whitespace and any tag case', () => {
    const text = '\n  <SPOKEN>Hola.</Spoken> Detalle.'
    expect(speakableReplyText(text)).toBe('Hola.')
    expect(stripSpokenBlock(text)).toBe('Detalle.')
  })

  it('is stripped before markdown rendering', () => {
    const out = preprocessMarkdown(REPLY)
    expect(out).not.toContain('spoken')
    expect(out).not.toContain('Listo, te lo dejé')
    expect(out).toContain('Pendiente tuyo')
  })

  it('never leaves a settled reply blank (block only, or never closed)', () => {
    expect(stripSpokenBlock('<spoken>Listo.</spoken>')).toBe('')
    expect(stripSpokenBlock('<spoken>Listo.</spoken>', true)).toBe('Listo.')
    expect(stripSpokenBlock('<spoken>Me corté', true)).toBe('Me corté')
    expect(stripSpokenBlock('<spoken>Me corté')).toBe('')
    expect(stripSpokenBlock('<spo', true)).toBe('<spo')
    expect(preprocessMarkdown('<spoken>Listo.</spoken>', true)).toContain('Listo.')
    expect(preprocessMarkdown(REPLY, true)).not.toContain('Listo, te lo dejé')
  })

  it('strips reasoning before the spoken block', () => {
    const out = preprocessMarkdown('<think>pienso</think>\n<spoken>Hola.</spoken>\nDetalle')
    expect(out).not.toContain('spoken')
    expect(out).not.toContain('pienso')
    expect(out).not.toContain('Hola.')
    expect(out).toContain('Detalle')
  })

  it('reports when the block is complete', () => {
    expect(spokenBlockClosed('<spoken>Hola')).toBe(false)
    expect(spokenBlockClosed('<spoken>Hola.</SPOKEN>')).toBe(true)
    expect(spokenBlockClosed('Hola.</spoken>')).toBe(false)
  })

  it('keeps offsets right with characters that change length when lowercased', () => {
    const text = '<spoken>İstanbul está lejos.</spoken>\nDetalle'
    expect(speakableReplyText(text)).toBe('İstanbul está lejos.')
    expect(stripSpokenBlock(text)).toBe('Detalle')
    expect(speakableReplyText('<spoken>İ</spok')).toBe('İ')
  })
})
