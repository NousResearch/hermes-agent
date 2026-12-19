import { describe, expect, it } from 'vitest'

import { attachmentDisplayText } from './chat-runtime'
import { noteAttachmentFromExcerpt } from './foreground-note'

describe('noteAttachmentFromExcerpt', () => {
  it('sends the frozen, source-labelled excerpt and nothing else', () => {
    const attachment = noteAttachmentFromExcerpt({
      after: '\nClosing line.',
      before: 'Intro line.\n',
      selection: 'Tides follow the moon ```not a fence```.',
      source: 'Notes \u2014 Lecture 3',
      truncated: false
    })

    expect(attachment.kind).toBe('note')
    expect(attachment.label).toBe('Notes \u2014 Lecture 3')
    expect(attachmentDisplayText(attachment)).toBe(
      'Selected text from Notes \u2014 Lecture 3 (read-only excerpt; nearby text included for context):\n' +
        '````note\nIntro line.\n\n<<<selected>>>\nTides follow the moon ```not a fence```.\n<<<end selected>>>\n\nClosing line.\n````'
    )
  })
})
