import { describe, expect, it } from 'vitest'

import { toChatMessages } from './hydration'

const MEMORY_CONTEXT = [
  '<memory-context>',
  '[Runtime note: recalled memory follows]',
  '',
  'The user prefers short answers.',
  '</memory-context>'
].join('\n')

const historyText = (content: string) => {
  const [message] = toChatMessages([{ content, role: 'user', timestamp: 1 }] as never)

  return { message, text: message.parts.map(part => ('text' in part ? part.text : '')).join('') }
}

describe('toChatMessages with a screenshot followed by a memory-context block', () => {
  it('keeps the screenshot as an attachment when the memory block trails the markers', () => {
    const { message, text } = historyText(
      ['Please check this screenshot.', '', '[Image attached at: /tmp/shot.png]', '[screenshot]', MEMORY_CONTEXT].join(
        '\n'
      )
    )

    expect(text).toBe('Please check this screenshot.')
    expect(message.attachmentRefs).toEqual(['@image:/tmp/shot.png'])
  })

  it('keeps several screenshots when a blank line separates the memory block', () => {
    const { message, text } = historyText(
      [
        'Compare both.',
        '',
        '[Image attached at: /tmp/first.png]',
        '[Image attached: /tmp/second.png]',
        '[screenshot]',
        '[screenshot]',
        '',
        MEMORY_CONTEXT
      ].join('\n')
    )

    expect(text).toBe('Compare both.')
    expect(message.attachmentRefs).toEqual(['@image:/tmp/first.png', '@image:/tmp/second.png'])
  })

  it('keeps a literal memory-context mention the user typed in the caption', () => {
    const caption = 'Compare with <memory-context>example</memory-context> please.'
    const { message, text } = historyText(
      [caption, '', '[Image attached at: /tmp/shot.png]', '[screenshot]', MEMORY_CONTEXT].join('\n')
    )

    expect(text).toBe(caption)
    expect(message.attachmentRefs).toEqual(['@image:/tmp/shot.png'])
  })
})

describe('toChatMessages with a literal memory-context block in the caption', () => {
  it('keeps a caption block at line start visible alongside the screenshot', () => {
    const caption = ['<memory-context>', 'quoted from the docs', '</memory-context>', 'What does this mean?'].join('\n')
    const { message, text } = historyText(
      [caption, '', '[Image attached at: /tmp/shot.png]', '[screenshot]', MEMORY_CONTEXT].join('\n')
    )

    expect(text).toBe(caption)
    expect(message.attachmentRefs).toEqual(['@image:/tmp/shot.png'])
  })

  it('keeps an indented caption block visible alongside the screenshot', () => {
    const caption = ['  <memory-context>', '  quoted from the docs', '  </memory-context>', 'Explain it.'].join('\n')
    const { message, text } = historyText(
      [caption, '', '[Image attached at: /tmp/shot.png]', '[screenshot]', MEMORY_CONTEXT].join('\n')
    )

    expect(text).toContain('<memory-context>')
    expect(text).toContain('quoted from the docs')
    expect(text).toContain('Explain it.')
    expect(text).not.toContain('Runtime note')
    expect(message.attachmentRefs).toEqual(['@image:/tmp/shot.png'])
  })

  it('keeps a caption block when no memory block trails the screenshot', () => {
    const caption = ['<memory-context>', 'quoted from the docs', '</memory-context>', 'Look here.'].join('\n')
    const { message, text } = historyText(
      [caption, '', '[Image attached at: /tmp/shot.png]', '[screenshot]'].join('\n')
    )

    expect(text).toBe(caption)
    expect(message.attachmentRefs).toEqual(['@image:/tmp/shot.png'])
  })
})
