// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import type { ClientSessionState } from '@/app/types'

import { $activeGatewayProfile } from './profile'
import {
  $sessionStates,
  clearAllSessionStates,
  recordSessionEventScope,
  releaseSessionTranscript
} from './session-states'
import { clearTranscriptTails, loadTranscriptTail } from './transcript-tail-cache'

const STORED = 'stored-flush'

function settledState(overrides: Record<string, unknown> = {}): ClientSessionState {
  return {
    awaitingResponse: false,
    busy: false,
    messages: [{ id: 'm1', parts: [{ text: 'hello', type: 'text' }], role: 'user' }],
    storedSessionId: STORED,
    ...overrides
  } as unknown as ClientSessionState
}

beforeEach(() => {
  clearAllSessionStates()
  clearTranscriptTails()
  $activeGatewayProfile.set('default')
})

afterEach(() => {
  clearAllSessionStates()
  clearTranscriptTails()
})

describe('releaseSessionTranscript durable tail flush (HADESK-427)', () => {
  it('persists a settled scoped tail before dropping the transcript', () => {
    recordSessionEventScope({ connectionId: 'local', profile: 'default', session_id: 'rt' })
    $sessionStates.set({ rt: settledState() })

    releaseSessionTranscript('rt')

    expect(
      loadTranscriptTail(STORED, { connectionId: 'local', profile: 'default' })?.map(message => message.id)
    ).toEqual(['m1'])
    expect($sessionStates.get().rt?.messages).toEqual([])
    // Status fields survive the release.
    expect($sessionStates.get().rt).toMatchObject({ busy: false, storedSessionId: STORED })
  })

  it('uses the exact runtime owner scope and never the ambient one', () => {
    recordSessionEventScope({ connectionId: 'remote-a', profile: 'work', session_id: 'rt' })
    $sessionStates.set({ rt: settledState() })

    releaseSessionTranscript('rt')

    expect(loadTranscriptTail(STORED, { connectionId: 'remote-a', profile: 'work' })?.length).toBe(1)
    expect(loadTranscriptTail(STORED, { profile: 'default' })).toBeNull()
  })

  it('uses the explicit state passed by the cache eviction path', () => {
    recordSessionEventScope({ connectionId: 'local', profile: 'default', session_id: 'rt' })
    const evicted = settledState({ messages: [{ id: 'evicted', parts: [], role: 'assistant' }] })
    // The store still holds a lightweight placeholder; only the evicted state
    // carries the transcript, exactly like SessionStateCache.onEvict.
    $sessionStates.set({ rt: settledState({ messages: [] }) })

    releaseSessionTranscript('rt', evicted)

    expect(
      loadTranscriptTail(STORED, { connectionId: 'local', profile: 'default' })?.map(message => message.id)
    ).toEqual(['evicted'])
  })

  it.each([
    ['busy', { busy: true }],
    ['awaiting a response', { awaitingResponse: true }],
    ['waiting on the user', { needsInput: true }],
    ['holding a pending row', { messages: [{ id: 'm1', parts: [], pending: true, role: 'user' }] }]
  ])('never caches an unfinished transcript (%s)', (_label, overrides) => {
    recordSessionEventScope({ connectionId: 'local', profile: 'default', session_id: 'rt' })
    $sessionStates.set({ rt: settledState(overrides) })

    releaseSessionTranscript('rt')

    expect(loadTranscriptTail(STORED, { connectionId: 'local', profile: 'default' })).toBeNull()
    expect($sessionStates.get().rt?.messages).toEqual([])
  })

  it('skips a runtime with no proven owner even when the active profile changed', () => {
    $activeGatewayProfile.set('other-machine')
    $sessionStates.set({ rt: settledState() })

    releaseSessionTranscript('rt')

    expect(loadTranscriptTail(STORED, { profile: 'other-machine' })).toBeNull()
    expect(loadTranscriptTail(STORED, { profile: 'default' })).toBeNull()
    expect(loadTranscriptTail(STORED, { connectionId: 'local', profile: 'default' })).toBeNull()
  })

  it('skips an unscoped runtime with no stored id', () => {
    $sessionStates.set({
      rt: settledState({ storedSessionId: null, messages: [{ id: 'orphan', parts: [], role: 'user' }] })
    })

    releaseSessionTranscript('rt')

    expect(loadTranscriptTail('', { profile: 'default' })).toBeNull()
  })
})
