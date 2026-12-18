import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { claimReviewEntrance, resetReviewEntrancesForTests } from '@/lib/review-entrance'
import { $chatReviews, markChatReviewPending, resetChatReviewsForTests } from '@/store/chat-review'

import { type MessageStreamHarness, renderMessageStream } from './test-harness'

const SID = 'session-1'

let stream: MessageStreamHarness

function emit(
  type: GatewayEvent['type'],
  payload: GatewayEvent['payload'] = {},
  sessionId = SID,
  extra: Partial<GatewayEvent> = {}
) {
  act(() => stream.handleEvent({ payload, session_id: sessionId, type, ...extra }))
}

describe('review.summary event', () => {
  beforeEach(() => {
    resetReviewEntrancesForTests()
    stream = renderMessageStream(SID)
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
  })

  it("records a /refine outcome for its own chat only, so no changes, failure and approval stay distinct", () => {
    resetChatReviewsForTests()
    markChatReviewPending(SID, 'Deploy notes')
    markChatReviewPending('other-chat', 'Other')

    emit('review.summary', { refine: { messages: 3, outcome: 'unchanged', saved: 0, staged: 0 }, text: 'x' })
    expect($chatReviews.get()[SID]).toMatchObject({ messages: 3, state: 'unchanged', title: 'Deploy notes' })
    expect($chatReviews.get()['other-chat']?.state).toBe('pending')

    emit('review.summary', { refine: { error: 'HTTP 400', messages: 3, outcome: 'failed' }, text: 'y' })
    expect($chatReviews.get()[SID]).toMatchObject({ error: 'HTTP 400', state: 'failed' })

    emit('review.summary', { refine: { messages: 3, outcome: 'staged', saved: 0, staged: 2 }, text: 'z' })
    expect($chatReviews.get()[SID]).toMatchObject({ staged: 2, state: 'staged' })

    // The automatic post-turn review carries no outcome and leaves the chat's review alone.
    emit('review.summary', { text: '💾 Self-improvement review: Memory updated' })
    expect($chatReviews.get()[SID]?.state).toBe('staged')
  })

  it('appends a review row and marks it as newly arriving, so it plays its entrance once', () => {
    emit('review.summary', { text: "💾 Self-improvement review: Skill 'linear' created" })

    const message = stream.state(SID).messages.at(-1)

    expect(message?.role).toBe('system')
    expect(stream.text()).toBe("review:Self-improvement review: Skill 'linear' created")
    expect(claimReviewEntrance(message!.id)).toBe(0)
  })

  it('appends a replayed review row without marking it for entrance playback', () => {
    emit('review.summary', { text: "💾 Self-improvement review: Skill 'linear' created" }, SID, { replayed: true })

    const message = stream.state(SID).messages.at(-1)

    expect(message?.role).toBe('system')
    expect(stream.text()).toBe("review:Self-improvement review: Skill 'linear' created")
    expect(claimReviewEntrance(message!.id)).toBeNull()
  })

  it('draws one row per review event, however many copies of that frame arrive (HADESK-801)', () => {
    const saved = { text: '💾 Self-improvement review: Memory updated' }
    const frame = { replay_epoch: 'epoch-a', seq: 41 }

    emit('review.summary', saved, SID, frame)
    // Another socket's late replay of the same frame, then a reconnect replay of it.
    emit('review.summary', saved, SID, frame)
    emit('review.summary', saved, SID, { ...frame, replayed: true })
    expect(stream.state(SID).messages).toHaveLength(1)
    // The thread's row signature splits on `:`; an id carrying one never renders.
    expect(stream.state(SID).messages[0].id).not.toContain(':')

    // A later review that saved the same thing is its own event and keeps its own row.
    emit('review.summary', saved, SID, { replay_epoch: 'epoch-a', seq: 57 })
    expect(stream.state(SID).messages.map(m => m.role)).toEqual(['system', 'system'])
  })

  it('keeps a reused frame id with new text to one row across its own copies', () => {
    // A seq restart: frame 41 of a new epoch-less stream carries a different review, then a copy of it.
    emit('review.summary', { text: 'Memory updated' }, SID, { seq: 41 })
    let clock = 1_000
    const now = vi.spyOn(Date, 'now').mockImplementation(() => (clock += 7))
    emit('review.summary', { text: 'Skill created' }, SID, { seq: 41 })
    emit('review.summary', { text: 'Skill created' }, SID, { seq: 41 })
    now.mockRestore()

    const ids = stream.state(SID).messages.map(m => m.id)
    expect(ids).toHaveLength(2)
    expect(new Set(ids).size).toBe(2)
  })

  it('draws side answers, background results and model-switch notices once per event', () => {
    const frame = { replay_epoch: 'epoch-a', seq: 7 }

    for (let copy = 0; copy < 2; copy++) {
      emit('btw.complete', { question: 'side?', task_id: 'btw_1', text: 'SIDE ANSWER' }, SID, frame)
      emit('background.complete', { text: 'BG RESULT' }, SID, { ...frame, seq: 8 })
      emit('status.update', { kind: 'fallback', text: 'Switched to fallback model fake-2' }, SID, { ...frame, seq: 9 })
    }

    expect(stream.state(SID).messages.map(m => m.id)).toEqual([
      'btw-complete-btw_1',
      'background-complete-epoch-a-8',
      'fallback-switch-epoch-a-9'
    ])
  })

  it('marks nothing for an empty summary', () => {
    emit('review.summary', { text: '  ' })

    expect(stream.state(SID).messages).toHaveLength(0)
  })
})
