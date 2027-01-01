import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { applyRuntimeInfo } from '@/app/session/hooks/use-session-actions/utils'
import { $backgroundSummaries, clearBackgroundSummaries } from '@/store/background-summary'
import { $compactingSessions } from '@/store/compaction'
import { dropSessionState } from '@/store/session-states'

import { type MessageStreamHarness, renderMessageStream } from './test-harness'

const SID = 'session-1'
const OTHER_SID = 'session-2'
const STARTED_AT = 1_700_000_000
let stream: MessageStreamHarness

function emit(type: GatewayEvent['type'], payload: GatewayEvent['payload'] = {}, sessionId = SID, envelope = {}) {
  act(() => stream.handleEvent({ ...envelope, payload, session_id: sessionId, type }))
}

describe('a summary that runs on beside the chat (session.info background_summary_started_at)', () => {
  beforeEach(() => {
    clearBackgroundSummaries()
    $compactingSessions.set({})
    stream = renderMessageStream(SID)
  })

  afterEach(() => {
    cleanup()
    clearBackgroundSummaries()
    $compactingSessions.set({})
  })

  it('follows the gateway per chat, in milliseconds', () => {
    emit('session.info', { background_summary_started_at: STARTED_AT })
    emit('session.info', { background_summary_started_at: STARTED_AT + 5 }, OTHER_SID)
    expect($backgroundSummaries.get()).toEqual({ [OTHER_SID]: (STARTED_AT + 5) * 1000, [SID]: STARTED_AT * 1000 })

    emit('session.info', { background_summary_started_at: null })
    expect($backgroundSummaries.get()).toEqual({ [OTHER_SID]: (STARTED_AT + 5) * 1000 })
  })

  it('is independent of the live turn, and ends while the chat is idle', () => {
    // As `SessionEvents.publish` stamps a turn's frames; an idle chat's `_publish_pending` names them in its payload.
    const turn = { authority_epoch: 1, execution_generation: 9 }

    emit('message.start', {}, SID, turn)
    emit('session.info', { ...turn, background_summary_started_at: STARTED_AT, running: true }, SID, turn)
    emit('status.update', { kind: 'compacting' }, SID, turn)
    expect($compactingSessions.get()).toEqual({ [SID]: true })
    emit('status.update', { kind: 'compacted', text: 'ready' }, SID, turn)
    emit('message.delta', { text: 'answer' }, SID, turn)
    emit('message.complete', { text: 'answer' }, SID, turn)
    emit('session.info', { running: false }, SID, turn)
    expect($compactingSessions.get()).toEqual({})
    expect($backgroundSummaries.get()).toEqual({ [SID]: STARTED_AT * 1000 })

    emit('session.info', { ...turn, background_summary_started_at: null, running: false })
    expect($backgroundSummaries.get()).toEqual({})
  })

  it('is restored by the snapshot of a reopened chat and cleared by one that names none', () => {
    applyRuntimeInfo({ background_summary_started_at: STARTED_AT }, { foreground: false, sessionId: SID })
    expect($backgroundSummaries.get()).toEqual({ [SID]: STARTED_AT * 1000 })

    // A restarted gateway has no summary running; an older one sends no field.
    applyRuntimeInfo({}, { foreground: false, sessionId: SID })
    expect($backgroundSummaries.get()).toEqual({})
  })

  it('keeps what an event said over an older snapshot, whichever arrives first', () => {
    const snapshot = (last_sequence: number, background_summary_started_at: null | number, replay_epoch = 'r1') =>
      applyRuntimeInfo(
        { background_summary_started_at, last_sequence, replay_epoch },
        { foreground: false, sessionId: SID }
      )

    // The summary ended while the chat was opening: the snapshot was read before that.
    emit('session.info', { background_summary_started_at: null }, SID, { replay_epoch: 'r1', seq: 7 })
    snapshot(6, STARTED_AT)
    expect($backgroundSummaries.get()).toEqual({})

    snapshot(8, STARTED_AT)
    expect($backgroundSummaries.get()).toEqual({ [SID]: STARTED_AT * 1000 })

    // A restarted gateway counts from the start again.
    snapshot(1, null, 'r2')
    expect($backgroundSummaries.get()).toEqual({})
  })

  it('ends when the gateway no longer covers the chat: a restarted one sends no end for it', () => {
    emit('session.info', { background_summary_started_at: STARTED_AT }, SID, { replay_epoch: 'r1', seq: 7 })
    emit('session.replay_gap', { latest_seq: 1, replay_epoch: 'r2' })
    expect($backgroundSummaries.get()).toEqual({})
  })

  it('outlives the cached state of a closed tab, whose reopening reads no snapshot', () => {
    emit('session.info', { background_summary_started_at: STARTED_AT })
    dropSessionState(SID)
    expect($backgroundSummaries.get()).toEqual({ [SID]: STARTED_AT * 1000 })
  })
})
