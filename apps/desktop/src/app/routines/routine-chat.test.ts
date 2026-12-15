// @vitest-environment jsdom
import { describe, expect, it } from 'vitest'

import { freshDraftScope, rotateFreshDraftKey, takeSessionDraft } from '@/store/composer'
import { $freshSessionRequestOptions } from '@/store/profile'

import { seedFreshDraftStarter } from '../session/hooks/use-session-actions/fresh-draft-options'

import { openRoutineChat } from './routine-chat'

const source = { connectionId: null } as never

/** What the chat controller does when it serves the fresh-chat request: open the new chat's draft
 *  key, then start that draft from the request's own options. */
function serveFreshChatRequest() {
  rotateFreshDraftKey()
  seedFreshDraftStarter($freshSessionRequestOptions.get())
}

describe('a routine chat starter', () => {
  it("rides the new-chat request into that chat's own draft, and no other chat's", () => {
    const before = freshDraftScope()

    openRoutineChat(source, 'default', 'Add a script gate to "Inbox check".')
    expect($freshSessionRequestOptions.get().starter).toBe('Add a script gate to "Inbox check".')

    // Another chat action that opens a draft first is not the chat the routine asked for.
    rotateFreshDraftKey()
    const unrelated = freshDraftScope()
    expect(takeSessionDraft(unrelated).text).toBe('')

    serveFreshChatRequest()
    const opened = freshDraftScope()

    expect(takeSessionDraft(opened).text).toBe('Add a script gate to "Inbox check".')
    expect(takeSessionDraft(before).text).toBe('')
    expect(takeSessionDraft(unrelated).text).toBe('')
  })

  it('never replaces words already saved in the new chat', () => {
    openRoutineChat(source, 'default', 'starter')
    rotateFreshDraftKey()
    const key = freshDraftScope()
    seedFreshDraftStarter({ starter: 'my own words' })
    seedFreshDraftStarter($freshSessionRequestOptions.get())

    expect(takeSessionDraft(key).text).toBe('my own words')
  })
})
