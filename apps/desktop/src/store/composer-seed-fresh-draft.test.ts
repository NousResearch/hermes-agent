// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { clearSessionDraft, onComposerDraftSyncRequest, seedFreshChatDraft, stashSessionDraft, takeSessionDraft } from './composer'

beforeEach(() => {
  vi.useFakeTimers()
  clearSessionDraft(null)
})

afterEach(() => {
  vi.useRealTimers()
  clearSessionDraft(null)
})

it('puts the sentence where the new chat composer reads its text, and repaints it', () => {
  const modes: string[] = []
  const stop = onComposerDraftSyncRequest(({ mode }) => modes.push(mode))

  seedFreshChatDraft('Make a short acoustic song')
  vi.advanceTimersByTime(300)
  stop()

  expect(takeSessionDraft(null).text).toBe('Make a short acoustic song')
  expect(modes).toEqual(['flush', 'reload'])
})

it('never replaces words the user already typed in the new chat', () => {
  stashSessionDraft(null, 'my own words', [])

  seedFreshChatDraft('Make a short acoustic song')
  vi.advanceTimersByTime(300)

  expect(takeSessionDraft(null).text).toBe('my own words')
})
