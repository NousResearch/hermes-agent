import { describe, expect, it } from 'vitest'

import { toChatMessages } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'

import {
  createPersistedDisplayTranscriptProvenance,
  hasPersistedDisplayTranscriptProvenance,
  invalidatePersistedDisplayTranscriptAuthority,
  suppressTranscriptForView,
  transcriptRowContentKey,
  withoutTranscriptProvenance
} from './transcript-provenance'

const expected = createPersistedDisplayTranscriptProvenance({
  lineageRootId: 'root-1',
  scope: { connectionId: 'conn-1', profile: 'coder' },
  storedSessionId: 'stored-1'
})

describe('transcript provenance', () => {
  it('holds a moved preview when the next command reuses the same tool call id', () => {
    const page = (id: number, callId: string) =>
      toChatMessages([
        {
          id,
          role: 'tool',
          tool_name: 'terminal',
          tool_call_id: 'c',
          content: 'saved preview',
          content_truncated: true,
          timestamp: 1
        },
        {
          id: id + 1,
          role: 'assistant',
          timestamp: 2,
          content: '',
          tool_calls: [{ id: callId, type: 'function', function: { name: 'terminal', arguments: '{"command":"pwd"}' } }]
        },
        { id: id + 2, role: 'tool', tool_name: 'terminal', tool_call_id: callId, content: 'folder', timestamp: 3 },
        { id: id + 3, role: 'assistant', content: 'ok', timestamp: 4 }
      ])
    const [cached] = page(4, 'c')
    const [moved] = page(74, 'c')
    const calls = moved.parts.filter(part => part.type === 'tool-call')
    expect(calls).toHaveLength(2)
    const generatedId = calls[1].toolCallId
    if (!generatedId) {
      throw new Error('Missing renderer id for the repeated call')
    }
    expect(generatedId).not.toBe(calls[0].toolCallId)

    // A provider can send the same string the renderer generated for a repeat.
    const [distinct] = page(74, generatedId)
    const cutoff = { cutoffIds: new Set([cached.id]), cutoffKeys: new Set([transcriptRowContentKey(cached)]) }
    const state = createClientSessionState('stored-1')
    state.messages = [moved]
    expect(suppressTranscriptForView(state, cutoff).messages).toEqual([])
    state.messages = [distinct]
    expect(suppressTranscriptForView(state, cutoff).messages).toEqual([distinct])
  })

  it('matches only the same connection, profile, stored id, and lineage', () => {
    const state = createClientSessionState('stored-1')
    state.transcriptProvenance = expected

    expect(hasPersistedDisplayTranscriptProvenance(state, expected)).toBe(true)
    expect(
      hasPersistedDisplayTranscriptProvenance(state, {
        ...expected,
        lineageRootId: 'root-2'
      })
    ).toBe(false)
    expect(
      hasPersistedDisplayTranscriptProvenance(state, {
        ...expected,
        profile: 'default'
      })
    ).toBe(false)
  })

  it('strips proof and bumps the authority epoch on invalidation', () => {
    const state = createClientSessionState('stored-1')
    state.transcriptProvenance = expected
    state.transcriptAuthorityEpoch = 3

    const next = invalidatePersistedDisplayTranscriptAuthority(state)

    expect(next.transcriptProvenance).toBeUndefined()
    expect(next.transcriptAuthorityEpoch).toBe(4)
    expect(withoutTranscriptProvenance(state).transcriptProvenance).toBeUndefined()
  })

  it('fail-closed still hides history but keeps an answerable clarify row', () => {
    const state = createClientSessionState('stored-1')
    const history = { id: 'cached-1', role: 'user' as const, parts: [{ type: 'text' as const, text: 'old' }] }

    const clarify = {
      id: 'live-clarify',
      pending: true,
      role: 'assistant' as const,
      parts: [
        {
          args: { choices: ['safe', 'fast'], question: 'Which path?' },
          toolCallId: 'req-1',
          toolName: 'clarify',
          type: 'tool-call' as const
        }
      ]
    }

    state.messages = [history, clarify]

    expect(suppressTranscriptForView(state, { cutoffIds: new Set() }).messages).toEqual([clarify])
  })

  it('does not let a content fingerprint hide an answerable clarify row', () => {
    const clarifyPart = {
      args: { question: 'Which path?' },
      toolCallId: 'req-1',
      toolName: 'clarify',
      type: 'tool-call' as const
    }

    const cached = { id: 'cached-clarify', role: 'assistant' as const, parts: [clarifyPart] }
    const live = { id: 'live-clarify', pending: true, role: 'assistant' as const, parts: [clarifyPart] }
    const state = createClientSessionState('stored-1')
    state.messages = [cached, live]

    const suppressed = suppressTranscriptForView(state, {
      cutoffIds: new Set(['cached-clarify']),
      cutoffKeys: new Set([transcriptRowContentKey(cached)])
    })

    expect(suppressed.messages.map(message => message.id)).toEqual(['live-clarify'])
  })
})
