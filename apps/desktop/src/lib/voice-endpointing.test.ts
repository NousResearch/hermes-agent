import { describe, expect, it } from 'vitest'

import { endpointHoldMs, utteranceShape } from './voice-endpointing'

const prefs = { endpointMaxMs: 1_400, endpointMs: 600, fixedMs: null }
const isStop = (text: string) => /^\W*stop\W*$/i.test(text)

describe('utteranceShape', () => {
  it.each([
    "What's 17 times 23?",
    'Tell me the weather in Paris',
    'set a timer for five minutes',
    "I think that's fine.",
    'Can you open the logs',
    'Thanks!'
  ])('reads %j as a finished turn', text => {
    expect(utteranceShape(text, isStop)).toBe('complete')
  })

  it.each([
    '',
    '   ',
    'I was thinking about the',
    'Check the logs and',
    'So um',
    'uh',
    'Let me think,',
    'What I want is to',
    'my favourite colour is',
    'Stop.'
  ])('reads %j as trailing off', text => {
    expect(utteranceShape(text, isStop)).toBe('incomplete')
  })
})

describe('endpointHoldMs', () => {
  it('ends a finished turn after the short hold and waits the long one otherwise', () => {
    expect(endpointHoldMs('What time is it in Tokyo?', prefs)).toBe(600)
    expect(endpointHoldMs('What time is it in Tokyo and', prefs)).toBe(1_400)
    expect(endpointHoldMs('', prefs)).toBe(1_400)
  })

  it('lets a user-set silence_duration win as a fixed hold', () => {
    expect(endpointHoldMs('What time is it in Tokyo?', { ...prefs, fixedMs: 3_000 })).toBe(3_000)
    expect(endpointHoldMs('and', { ...prefs, fixedMs: 3_000 })).toBe(3_000)
  })
})
