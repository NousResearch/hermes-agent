import { describe, expect, it } from 'vitest'

import { validatePersonalityDraft, withoutPersonality } from './personalities'

describe('withoutPersonality', () => {
  it('removes an entry called like an Object.prototype member, and names its path', () => {
    // The form accepts `constructor`; a dotted-path reader that guards prototype keys threw on its
    // removal and wedged every later save of the page.
    const base = { personalities: { constructor: 'Build things.', bard: 'Sing.' } }
    expect(validatePersonalityDraft({}, { name: 'constructor', description: '', systemPrompt: 'x' })).toEqual({})

    const { config, unset } = withoutPersonality(base, 'constructor')

    expect(config.personalities).toEqual({ bard: 'Sing.' })
    expect(unset).toEqual([['personalities', 'constructor']])
  })
})
