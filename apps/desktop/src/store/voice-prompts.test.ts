import { describe, expect, it } from 'vitest'

import { spokenApproval, spokenChoice } from './voice-prompts'

const choices = ['Book the 7 pm table', 'Book the 8 pm table', 'Keep looking']

describe('voice answers to a card', () => {
  it('names a clarify choice by ordinal, number or label', () => {
    expect(spokenChoice('The second one.', choices)).toBe('Book the 8 pm table')
    expect(spokenChoice('option 3', choices)).toBe('Keep looking')
    expect(spokenChoice('Number one please', choices)).toBe('Book the 7 pm table')
    expect(spokenChoice('the last', choices)).toBe('Keep looking')
    expect(spokenChoice('keep looking I guess', choices)).toBe('Keep looking')
    expect(spokenChoice('somewhere quieter', choices)).toBeNull()
  })

  it('hears yes and no for an approval, and nothing else', () => {
    expect(spokenApproval('Yes, go ahead.')).toBe('once')
    expect(spokenApproval('go ahead')).toBe('once')
    expect(spokenApproval("No, don't do that.")).toBe('deny')
    expect(spokenApproval('what does it do?')).toBeNull()
  })
})
