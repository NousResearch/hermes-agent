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

  it.each([
    "Okay, don't run it.",
    'Sure... no, wait.',
    'Yeah no.',
    'Yes, actually no.',
    'Go ahead, never mind.',
    'Okay wait, cancel that.',
    'I don’t think so',
    'run it? no'
  ])('a refusal anywhere denies, even after a yes word: %j', said => {
    expect(spokenApproval(said)).toBe('deny')
  })

  it.each(['Okay, run it.', 'Yeah, go ahead and do it.', 'Sure, please.', 'Hermes, approve it.', 'Yes please'])(
    'a clearly affirmative answer approves: %j',
    said => {
      expect(spokenApproval(said)).toBe('once')
    }
  )

  it.each([
    'Yes, but delete the other folder first',
    'okay so what does it touch',
    'sure wait',
    'maybe',
    'Okay and',
    'yes but',
    'You sure?',
    'Okay?',
    'yes you can'
  ])('anything else stays pending: %j', said => {
    expect(spokenApproval(said)).toBeNull()
  })

  it('a yes followed by any other word is never an approval', () => {
    const yeses = ['yes', 'okay', 'sure', 'go ahead', 'run it', 'yeah go ahead and do it']
    const extras = ['wait', 'and', 'then', 'you', 'can', 'first', 'what', 'maybe', 'later', 'but', 'it', 'that']

    for (const yes of yeses) {
      for (const extra of extras) {
        expect(spokenApproval(`${yes} ${extra}`)).not.toBe('once')
        expect(spokenApproval(`${extra} ${yes}`)).not.toBe('once')
      }
    }
  })

  it('prefers the whole label over a shorter one it contains', () => {
    const cities = ['Paris', 'Paris, Texas']

    expect(spokenChoice('Paris, Texas.', cities)).toBe('Paris, Texas')
    expect(spokenChoice('Paris', cities)).toBe('Paris')
    expect(spokenChoice('the one in Paris Texas please', cities)).toBe('Paris, Texas')
  })
})
