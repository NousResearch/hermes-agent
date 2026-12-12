import { describe, expect, it } from 'vitest'

import { toChatMessages } from './hydration'

// A voice note sent from the mobile app is stored as prose, a `MEDIA:<abs>` line, an
// `@file:<relative>` line naming the same file, then the transcript (#167008).
const ABS = '/home/me/.hermes/profiles/work/attachments/voice-message-3f2a.m4a'

describe('toChatMessages with a mobile voice note', () => {
  it('moves the voice note into the attachment row under the bubble, by its absolute path', () => {
    const content = [
      'Listen to this voice message and respond to it.',
      `MEDIA:${ABS}`,
      '@file:attachments/voice-message-3f2a.m4a',
      '',
      'Transcript:',
      'Book the table for eight.'
    ].join('\n')

    const [message] = toChatMessages([{ content, role: 'user', timestamp: 100 }] as never)
    const text = message.parts.map(part => ('text' in part ? part.text : '')).join('')

    expect(message.attachmentRefs).toEqual([`@file:${ABS}`])
    expect(text).toBe('Listen to this voice message and respond to it.\n\nTranscript:\nBook the table for eight.')
  })

  it('leaves a MEDIA line inside a code fence as text', () => {
    const content = ['Why does this fail?', '```', `MEDIA:${ABS}`, '```'].join('\n')
    const [message] = toChatMessages([{ content, role: 'user', timestamp: 100 }] as never)

    expect(message.attachmentRefs).toBeUndefined()
    expect(message.parts.map(part => ('text' in part ? part.text : '')).join('')).toContain(`MEDIA:${ABS}`)
  })
})
