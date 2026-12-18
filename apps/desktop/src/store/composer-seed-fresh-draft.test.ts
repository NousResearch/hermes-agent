// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import {
  $freshDraftKey,
  clearSessionDraft,
  onComposerDraftSyncRequest,
  rotateFreshDraftKey,
  stashSessionDraft,
  takeSessionDraft
} from './composer'
import { $starterDraftNotices, seedFreshChatDraft } from './composer-seed'

beforeEach(() => {
  vi.useFakeTimers()
})

afterEach(() => {
  vi.useRealTimers()
})

it('puts the sentence where the requested new chat reads its text, and repaints it', () => {
  const modes: string[] = []
  const stop = onComposerDraftSyncRequest(({ mode }) => modes.push(mode))

  seedFreshChatDraft('Make a short acoustic song')
  const opened = rotateFreshDraftKey()
  vi.advanceTimersByTime(300)
  stop()

  expect(takeSessionDraft(opened).text).toBe('Make a short acoustic song')
  expect(modes).toEqual(['flush', 'reload'])
  clearSessionDraft(opened)
})

it('never replaces words the user already typed in the new chat', () => {
  seedFreshChatDraft('Make a short acoustic song')
  const opened = rotateFreshDraftKey()
  stashSessionDraft(opened, 'my own words', [])
  vi.advanceTimersByTime(300)

  expect(takeSessionDraft(opened).text).toBe('my own words')
  clearSessionDraft(opened)
})

it('keeps the starter in its own chat when another New Chat opens before it lands', () => {
  const modes: string[] = []
  const stop = onComposerDraftSyncRequest(({ mode }) => modes.push(mode))

  seedFreshChatDraft('Make a short acoustic song')
  const first = rotateFreshDraftKey()
  const second = rotateFreshDraftKey()
  vi.advanceTimersByTime(300)
  stop()

  expect($freshDraftKey.get()).toBe(second)
  expect(takeSessionDraft(second).text).toBe('')
  expect(takeSessionDraft(first).text).toBe('Make a short acoustic song')
  // The second chat is on screen, so its composer is left alone.
  expect(modes).toEqual([])
  clearSessionDraft(first)
})

it('records a turned-off notice beside the seeded chat without touching the words', () => {
  seedFreshChatDraft('Summarize my issues', { name: 'GitHub' })
  const opened = rotateFreshDraftKey()
  vi.advanceTimersByTime(300)

  expect(takeSessionDraft(opened).text).toBe('Summarize my issues')
  expect($starterDraftNotices.get()[opened]).toEqual({ name: 'GitHub' })
  clearSessionDraft(opened)
})
