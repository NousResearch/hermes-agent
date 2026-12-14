import { describe, expect, it } from 'vitest'

import { isTranscriptStatusLine, transcriptStatusLineId } from './status'

describe('transcript status lines', () => {
  it('keeps an agent rollover outcome in the open chat', () => {
    const text = 'This chat was not continued in a fresh context: x. The conversation stays as it is.'

    expect(isTranscriptStatusLine('rollover', text)).toBe(true)
    expect(transcriptStatusLineId('rollover', 7)).toBe('rollover-outcome-7')
  })

  it('ignores an empty rollover line and other status kinds', () => {
    expect(isTranscriptStatusLine('rollover', '  ')).toBe(false)
    expect(isTranscriptStatusLine('status', 'This chat was not continued')).toBe(false)
  })

  it('still keeps a provider fallback switch', () => {
    expect(isTranscriptStatusLine('warn', 'Switched to fallback model x')).toBe(true)
    expect(transcriptStatusLineId('warn', 7)).toBe('fallback-switch-7')
  })
})
