// #166440 review: an undeliverable transcript parks in the draft of the session that OWNS
// the call. When that session is still on screen the words append to the live draft (and
// focus it); after a chat switch the editor shows another session, so the words must merge
// into the owner's stash instead of landing in the wrong chat's draft.
import { describe, expect, it, vi } from 'vitest'

import type { SessionDraft } from '@/store/composer'

import { parkTranscriptInOwningScope } from './voice-conversation-listener'

function target(isLiveScope: boolean, stashed: SessionDraft) {
  return {
    focusLive: vi.fn(),
    insertLive: vi.fn(),
    isLiveScope,
    readStash: vi.fn(() => stashed),
    writeStash: vi.fn()
  }
}

describe('parkTranscriptInOwningScope', () => {
  it('appends to the live draft and focuses it when the owning session is on screen', () => {
    const park = target(true, { attachments: [], text: 'stale stash text' })

    parkTranscriptInOwningScope('words from the call', park)

    expect(park.insertLive).toHaveBeenCalledWith('words from the call')
    expect(park.focusLive).toHaveBeenCalledTimes(1)
    expect(park.readStash).not.toHaveBeenCalled()
    expect(park.writeStash).not.toHaveBeenCalled()
  })

  it('merges into the owning session stash after a chat switch, without touching the live draft', () => {
    const attachments = [{ id: 'att-1' }] as SessionDraft['attachments']
    const park = target(false, { attachments, text: 'typed before the call' })

    parkTranscriptInOwningScope('words from session a', park)

    expect(park.insertLive).not.toHaveBeenCalled()
    expect(park.focusLive).not.toHaveBeenCalled()
    expect(park.writeStash).toHaveBeenCalledWith('typed before the call\nwords from session a', attachments)
  })

  it('parks with no separator into an empty stash', () => {
    const park = target(false, { attachments: [], text: '' })

    parkTranscriptInOwningScope('only words', park)

    expect(park.writeStash).toHaveBeenCalledWith('only words', [])
  })
})
