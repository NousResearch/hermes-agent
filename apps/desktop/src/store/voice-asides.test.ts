import { afterEach, describe, expect, it } from 'vitest'

import { clearVoiceAsides, isVoiceAside, recordVoiceAside } from './voice-asides'

describe('voice asides', () => {
  afterEach(clearVoiceAsides)

  it('sends the words as said and knows their row until the next voice turn', () => {
    expect(recordVoiceAside('  Actually,  swap Paris\nfor Rome. ')).toBe('Actually, swap Paris for Rome.')
    expect(isVoiceAside('Actually, swap Paris for Rome.')).toBe(true)
    expect(isVoiceAside('And one under $1,000?')).toBe(false)

    clearVoiceAsides()

    expect(isVoiceAside('Actually, swap Paris for Rome.')).toBe(false)
  })
})
