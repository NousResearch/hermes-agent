import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { claimReviewEntrance, resetReviewEntrancesForTests } from '@/lib/review-entrance'

import { type MessageStreamHarness, renderMessageStream } from './test-harness'

const SID = 'session-1'

let stream: MessageStreamHarness

function emit(type: GatewayEvent['type'], payload: GatewayEvent['payload'] = {}, sessionId = SID) {
  act(() => stream.handleEvent({ payload, session_id: sessionId, type }))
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

  it('appends a review row and marks it as newly arriving, so it plays its entrance once', () => {
    emit('review.summary', { text: "💾 Self-improvement review: Skill 'linear' created" })

    const message = stream.state(SID).messages.at(-1)

    expect(message?.role).toBe('system')
    expect(stream.text()).toBe("review:Self-improvement review: Skill 'linear' created")
    expect(claimReviewEntrance(message!.id)).toBe(0)
  })

  it('marks nothing for an empty summary', () => {
    emit('review.summary', { text: '  ' })

    expect(stream.state(SID).messages).toHaveLength(0)
  })
})
