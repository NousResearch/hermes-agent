import { describe, expect, it } from 'vitest'

import {
  acceptsPromptSuggestion,
  dismissPromptSuggestion,
  EMPTY_PROMPT_SUGGESTION,
  offeredPromptSuggestion,
  type PromptSuggestionTrack,
  trackPromptSuggestion
} from './prompt-suggestion'

const start = (turnId?: string) => ({ payload: turnId === undefined ? {} : { turn_id: turnId }, type: 'message.start' })
const complete = { payload: { text: 'done' }, type: 'message.complete' }
const suggestion = (text: string, turnId: string) => ({ payload: { text, turn_id: turnId }, type: 'prompt.suggestion' })

const feed = (...frames: { payload?: unknown; type: string }[]): PromptSuggestionTrack =>
  frames.reduce(trackPromptSuggestion, EMPTY_PROMPT_SUGGESTION)

const idle = { hasDraft: false }

describe('prompt suggestion track', () => {
  it('offers the suggestion for the newest finished turn', () => {
    expect(offeredPromptSuggestion(feed(start('t1'), complete, suggestion('run the tests', 't1')), idle)).toBe('run the tests')
  })

  it('drops a suggestion for an older turn, even one arriving late', () => {
    const track = feed(start('t1'), complete, start('t2'), complete, suggestion('stale', 't1'))

    expect(offeredPromptSuggestion(track, idle)).toBeNull()
  })

  it('drops a suggestion that arrives before its turn finished', () => {
    expect(offeredPromptSuggestion(feed(start('t1'), suggestion('early', 't1'), complete), idle)).toBeNull()
  })

  it('clears on the next turn start', () => {
    const track = feed(start('t1'), complete, suggestion('run it', 't1'), start('t2'))

    expect(offeredPromptSuggestion(track, idle)).toBeNull()
  })

  it('never accepts a suggestion when the turn carried no id', () => {
    expect(offeredPromptSuggestion(feed(start(), complete, suggestion('x', '')), idle)).toBeNull()
  })

  it('hides while there is a draft, the agent works or a prompt blocks, and comes back after', () => {
    const track = feed(start('t1'), complete, suggestion('ship it', 't1'))

    expect(offeredPromptSuggestion(track, { hasDraft: true })).toBeNull()
    expect(offeredPromptSuggestion(track, { busy: true, hasDraft: false })).toBeNull()
    expect(offeredPromptSuggestion(track, { blocked: true, hasDraft: false })).toBeNull()
    expect(offeredPromptSuggestion(track, idle)).toBe('ship it')
  })

  it('stays dismissed until the next turn brings a new one', () => {
    const dismissed = dismissPromptSuggestion(feed(start('t1'), complete, suggestion('a', 't1')))

    expect(offeredPromptSuggestion(dismissed, idle)).toBeNull()
    const next = [start('t2'), complete, suggestion('b', 't2')].reduce(trackPromptSuggestion, dismissed)

    expect(offeredPromptSuggestion(next, idle)).toBe('b')
  })

  it('ignores frames of other types and malformed payloads', () => {
    const track = feed(start('t1'), complete, { payload: {}, type: 'session.info' }, { payload: { text: 3, turn_id: 't1' }, type: 'prompt.suggestion' })

    expect(offeredPromptSuggestion(track, idle)).toBeNull()
  })

  it('offers the remaining suffix when the typed draft matches the prefix', () => {
    const track = feed(start('t1'), complete, suggestion('Run the tests', 't1'))

    expect(offeredPromptSuggestion(track, { draft: '', hasDraft: false })).toBe('Run the tests')
    expect(offeredPromptSuggestion(track, { draft: 'run ', hasDraft: false })).toBe('the tests')
    expect(offeredPromptSuggestion(track, { draft: 'RUN THE T', hasDraft: false })).toBe('ests')
    expect(offeredPromptSuggestion(track, { draft: 'run the tests', hasDraft: false })).toBeNull()
    expect(offeredPromptSuggestion(track, { draft: 'fix', hasDraft: false })).toBeNull()
    expect(offeredPromptSuggestion(track, { draft: 'run\n', hasDraft: false })).toBeNull()
    expect(offeredPromptSuggestion(track, { draft: 'run ', hasDraft: true })).toBeNull()
  })
})

describe('accept keys', () => {
  it('accepts plain Tab and Right arrow (Right arrow only at end of draft)', () => {
    expect(acceptsPromptSuggestion({ key: 'Tab' })).toBe(true)
    expect(acceptsPromptSuggestion({ key: 'ArrowRight' })).toBe(true)
    expect(acceptsPromptSuggestion({ key: 'ArrowRight' }, { cursorAtEnd: false })).toBe(false)
    expect(acceptsPromptSuggestion({ key: 'Tab' }, { cursorAtEnd: false })).toBe(true)
  })

  it('leaves modified keys, IME composition and open menus alone', () => {
    expect(acceptsPromptSuggestion({ key: 'Tab', shiftKey: true })).toBe(false)
    expect(acceptsPromptSuggestion({ ctrlKey: true, key: 'ArrowRight' })).toBe(false)
    expect(acceptsPromptSuggestion({ isComposing: true, key: 'Tab' })).toBe(false)
    expect(acceptsPromptSuggestion({ key: 'Tab' }, { menuOpen: true })).toBe(false)
    expect(acceptsPromptSuggestion({ key: 'Enter' })).toBe(false)
  })
})
