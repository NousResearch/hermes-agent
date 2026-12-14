// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $freshDraftKey, freshDraftScope, rotateFreshDraftKey, takeSessionDraft } from '@/store/composer'

import { openRoutineChat } from './routine-chat'

// The real new-chat path rotates the fresh draft key from a React effect after the agent's chat is
// requested; the stand-in does the same, later, the way the chat controller serves it.
vi.mock('../chat/sidebar/simplified-new-session-model', () => ({
  startSimplifiedAgentSession: vi.fn(() => window.setTimeout(() => rotateFreshDraftKey(), 50))
}))

const source = { connectionId: null } as never

describe('a routine chat starter', () => {
  afterEach(() => vi.useRealTimers())

  it("is the new chat's own saved draft, so its composer opens on it unsent", async () => {
    vi.useFakeTimers()
    const before = freshDraftScope()

    openRoutineChat(source, 'default', 'Add a script gate to "Inbox check".')
    expect(takeSessionDraft(before).text).toBe('')

    await vi.advanceTimersByTimeAsync(60)
    const opened = $freshDraftKey.get()

    expect(opened).not.toBe(before)
    expect(takeSessionDraft(opened).text).toBe('Add a script gate to "Inbox check".')
    // The chat the user left keeps its own draft; a later new chat starts empty.
    expect(takeSessionDraft(before).text).toBe('')
    rotateFreshDraftKey()
    expect(takeSessionDraft(freshDraftScope()).text).toBe('')
  })
})
