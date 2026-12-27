import { describe, expect, it, vi } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'

import type { ClientSessionState } from '../../../types'

import { createPersistedDisplayTranscriptProvenance } from './transcript-provenance'
import { applyWarmEntryMessages, resolveWarmPaintMessages } from './warm-resume'

const msg = (id: string): ChatMessage => ({ id, role: 'assistant' }) as unknown as ChatMessage

describe('warm-resume helpers', () => {
  it('returns cached messages only for unbound targets with matching persisted-display provenance', () => {
    const provenance = createPersistedDisplayTranscriptProvenance({
      lineageRootId: null,
      scope: 'default',
      storedSessionId: 's-1'
    })
    const state = { messages: [msg('m1')], transcriptProvenance: provenance } as unknown as ClientSessionState

    expect(resolveWarmPaintMessages({ state }, false, { _lineage_root_id: null }, 'default', 's-1')).toBe(
      state.messages
    )
    expect(resolveWarmPaintMessages({ state }, true, { _lineage_root_id: null }, 'default', 's-1')).toBeNull()
    expect(resolveWarmPaintMessages({ state }, false, undefined, 'default', 's-1')).toBeNull()
    expect(resolveWarmPaintMessages({ state }, false, { _lineage_root_id: null }, 'other', 's-1')).toBeNull()
    expect(resolveWarmPaintMessages(null, false, { _lineage_root_id: null }, 'default', 's-1')).toBeNull()
  })

  it('writes warm messages directly, clears only when not keeping painted transcript', () => {
    const setMessages = vi.fn()
    const warm = [msg('m1')]

    applyWarmEntryMessages(warm, false, setMessages)
    expect(setMessages).toHaveBeenCalledTimes(1)
    expect(setMessages).toHaveBeenLastCalledWith(warm)

    applyWarmEntryMessages(null, true, setMessages)
    expect(setMessages).toHaveBeenCalledTimes(1)

    applyWarmEntryMessages(null, false, setMessages)
    expect(setMessages).toHaveBeenCalledTimes(2)
    expect(setMessages).toHaveBeenLastCalledWith([])
  })
})
