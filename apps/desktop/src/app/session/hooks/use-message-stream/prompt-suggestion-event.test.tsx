import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $promptSuggestionTracks } from '@/store/prompt-suggestion'

import { type MessageStreamHarness, renderMessageStream } from './test-harness'

const SID = 'session-1'

// The owner's stamp as `SessionEvents.publish` spreads it onto a claimed turn's frames. The
// suggestion is published after the turn settled, so it carries no execution stamp.
const STAMP = { admission_id: 'adm-1', authority_epoch: 1, execution_generation: 1 }

let stream: MessageStreamHarness

function emit(event: Omit<GatewayEvent, 'session_id'>, sessionId = SID) {
  act(() => stream.handleEvent({ ...event, session_id: sessionId } as GatewayEvent))
}

const track = (sessionId = SID) => $promptSuggestionTracks.get()[sessionId]

describe('prompt.suggestion through the gateway dispatcher', () => {
  beforeEach(() => {
    $promptSuggestionTracks.set({})
    stream = renderMessageStream(SID)
  })

  afterEach(() => {
    cleanup()
    $promptSuggestionTracks.set({})
  })

  it('anchors the suggestion on the stamped turn it follows', () => {
    emit({ ...STAMP, payload: { turn_id: 'turn-1' }, type: 'message.start' })
    emit({ ...STAMP, payload: { text: 'done' }, type: 'message.complete' })
    emit({ payload: { text: 'run the tests', turn_id: 'turn-1' }, type: 'prompt.suggestion' })

    expect(track()).toMatchObject({ text: 'run the tests', turnDone: true, turnId: 'turn-1' })
  })

  it('drops a suggestion for an older turn and keeps it off other sessions', () => {
    emit({ ...STAMP, payload: { turn_id: 'turn-1' }, type: 'message.start' })
    emit({ ...STAMP, payload: {}, type: 'message.complete' })
    emit({ ...STAMP, execution_generation: 2, payload: { turn_id: 'turn-2' }, type: 'message.start' })
    emit({ payload: { text: 'stale', turn_id: 'turn-1' }, type: 'prompt.suggestion' })

    expect(track()).toMatchObject({ text: null, turnId: 'turn-2' })

    emit({ payload: { text: 'elsewhere', turn_id: 'turn-2' }, type: 'prompt.suggestion' }, 'session-2')
    expect(track('session-2')).toBeUndefined()
  })
})
