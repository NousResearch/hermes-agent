import { describe, expect, it } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import type { ChatMessage } from '@/lib/chat-messages'
import { $sessionStates } from '@/store/session-states'

import {
  admissionTurn,
  inTurnWindow,
  neededFrom,
  pruneTurnStarts,
  type TurnStart,
  voiceReplyReaders,
  watchTurnStarts
} from './live-voice-admissions'

const state = (
  turnAnchorAdmissionId: null | string,
  turnAnchorId: null | string,
  turnAdmissionId = turnAnchorAdmissionId
) => ({ messages: [], turnAdmissionId, turnAnchorAdmissionId, turnAnchorId }) as unknown as ClientSessionState

// `message.start` sets `turnAnchorId` and the admission stamped on it in one update
// (use-message-stream/gateway-event/message-stream.ts). Another stamped frame of the next admission
// before its start (`turnAdmissionId` alone) begins no turn.
describe('watchTurnStarts', () => {
  it('records each admission turn start with its anchor, and bounds the turn before it', () => {
    $sessionStates.set({ s1: state(null, null) })
    const starts: TurnStart[] = []
    const stop = watchTurnStarts('s1', starts)

    $sessionStates.set({ s1: state('adm-a', 'u-a') })
    $sessionStates.set({ s1: state('adm-a', 'u-a') })
    $sessionStates.set({ s1: state('adm-a', 'u-a', 'adm-b') })
    $sessionStates.set({ s1: state('adm-b', 'a-1') })
    stop()
    $sessionStates.set({ s1: state('adm-c', 'b-1') })

    expect(starts).toEqual([
      { admissionId: 'adm-a', anchor: { id: 'u-a' } },
      { admissionId: 'adm-b', anchor: { id: 'a-1' } }
    ])
    expect(admissionTurn(starts, 'adm-a')).toEqual({
      over: true,
      started: true,
      window: { after: { id: 'u-a' }, through: { id: 'a-1' } }
    })
    expect(admissionTurn(starts, 'adm-c')).toEqual({ over: false, started: false })
  })

  // A fresh draft's chat gets its runtime id after its first send: that turn's start may already be
  // stamped when the watch attaches.
  it('records the start already stamped when it attaches', () => {
    $sessionStates.set({ s2: state('adm-a', 'u-a') })
    const starts: TurnStart[] = []
    const stop = watchTurnStarts('s2', starts)
    $sessionStates.set({ s2: state('adm-b', 'a-1') })
    stop()

    expect(starts).toEqual([
      { admissionId: 'adm-a', anchor: { id: 'u-a' } },
      { admissionId: 'adm-b', anchor: { id: 'a-1' } }
    ])
  })

  // A boundary re-found by its durable row after the chat was re-read; one found neither way bounds
  // nothing rather than everything.
  it('re-finds an anchor by its row, and a lost one yields nothing', () => {
    const row = (id: string, role: 'assistant' | 'user', rowId?: number) =>
      ({ id, parts: [], role, ...(rowId !== undefined && { rowId }) }) as unknown as ChatMessage
    const window = { after: { id: 'u-a' }, through: { id: 'u-b' } }
    const live = [row('u-a', 'user', 1), row('a-1', 'assistant', 2), row('u-b', 'user', 3), row('b-1', 'assistant', 4)]

    expect(inTurnWindow(live, window).map(m => m.id)).toEqual(['a-1'])

    const reread = [row('m1', 'user', 1), row('m2', 'assistant', 2), row('m3', 'user', 3), row('m4', 'assistant', 4)]
    expect(inTurnWindow(reread, window).map(m => m.id)).toEqual(['m2'])
    expect(inTurnWindow(reread, { after: { id: 'gone' }, through: null })).toEqual([])
  })

  // A request's own start (and every later one) is kept; one not started yet keeps every start
  // after the newest it was sent behind; nothing outstanding keeps only the newest.
  it('prunes only starts no outstanding request needs', () => {
    const start = (admissionId: string): TurnStart => ({ admissionId, anchor: { id: admissionId } })
    const [a, b, c, d] = ['adm-a', 'adm-b', 'adm-c', 'adm-d'].map(start)
    const starts = [a, b, c, d]
    pruneTurnStarts(starts, [neededFrom(starts, 'adm-c', a), neededFrom(starts, undefined, b)])

    expect(starts).toEqual([c, d])

    pruneTurnStarts(starts, [])

    expect(starts).toEqual([d])
  })
})

// A closed window (a later admission's turn began) is judged by its own admission's completion,
// never the chat's busy flag: A's one-sentence answer is read whole while queued B runs.
describe('voiceReplyReaders', () => {
  it("reads a closed window's answer whole while the next turn runs", () => {
    const row = (id: string, role: 'assistant' | 'user', text: string) =>
      ({ id, parts: [{ text, type: 'text' }], role }) as unknown as ChatMessage
    const messages = [
      row('u-a', 'user', 'Run the slow build'),
      row('a-1', 'assistant', 'The build passed.'),
      row('u-b', 'user', 'And also run the linter')
    ]
    const { pendingLiveAnswer } = voiceReplyReaders(
      () => messages,
      null,
      () => true
    )

    expect(pendingLiveAnswer({ after: { id: 'u-a' }, through: { id: 'u-b' } })?.text).toBe('The build passed.')
  })
})
