import { describe, expect, it } from 'vitest'

import { removedPersonalityEntries, validatePersonalityDraft, withoutPersonality } from './personalities'

describe('removedPersonalityEntries', () => {
  it('names a deleted entry even when it is called like an Object.prototype member', () => {
    // The form accepts `constructor`; a dotted-path reader that guards prototype keys threw on its
    // removal and wedged every later save of the page.
    const base = { personalities: { constructor: 'Build things.', bard: 'Sing.' } }
    expect(validatePersonalityDraft({}, { name: 'constructor', description: '', systemPrompt: 'x' })).toEqual({})

    const { config } = withoutPersonality(base, 'constructor')

    expect(config.personalities).toEqual({ bard: 'Sing.' })
    expect(removedPersonalityEntries(base, config)).toEqual([['personalities', 'constructor']])
  })
})
