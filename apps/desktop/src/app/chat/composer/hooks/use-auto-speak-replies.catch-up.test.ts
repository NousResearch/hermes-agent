import { describe, expect, it } from 'vitest'

import { createDeliveryCore } from '@/lib/speech-delivery/core'
import type { SpokenReplyMessage } from '@/lib/spoken-reply'

import { createSpeechLedger } from '../../../../../electron/speech-ledger'

import { catchUpTurns, startedTurn } from './use-auto-speak-replies'

const heardSet = (heard: string[]) => async (turn: string) => heard.includes(turn)

describe('catchUpTurns', () => {
  it('returns every turn after the newest heard one, oldest first', async () => {
    expect(await catchUpTurns(['t1', 't2', 't3', 't4'], heardSet(['t1', 't2']))).toEqual(['t3', 't4'])
  })

  it('returns nothing when the newest turn was heard', async () => {
    expect(await catchUpTurns(['t1', 't2'], heardSet(['t2']))).toEqual([])
  })

  it('returns nothing when no turn within the lookback was heard (an old chat never read)', async () => {
    expect(await catchUpTurns(['t1', 't2', 't3'], heardSet(['t1']), 2)).toEqual([])
  })
})

describe('startedTurn', () => {
  it('returns the newest turn only when reading it had started', async () => {
    expect(await startedTurn(['t1', 't2'], heardSet(['t2']))).toEqual(['t2'])
    expect(await startedTurn(['t1', 't2'], heardSet(['t1']))).toEqual([])
    expect(await startedTurn([], heardSet([]))).toEqual([])
  })
})

describe('core.heard', () => {
  it('is false before a turn plays and true after', async () => {
    let file = ''

    const ledger = createSpeechLedger({
      readText: () => file,
      appendLine: line => void (file += line),
      writeText: next => void (file = next),
      pruneDays: 0
    })

    const core = createDeliveryCore({
      ledger,
      sink: { playSpan: async () => ({ outcome: 'ended', started: true }) }
    })

    const messages: SpokenReplyMessage[] = [
      { id: 'u', role: 'user', rowId: 900 },
      { id: 'a', role: 'assistant' }
    ]

    const input = { sessionId: 's', messages, assistantId: 'a', currentText: 'Done and verified.', pending: false }

    expect(await core.heard(input)).toBe(false)
    await core.sync(input)
    expect(await core.heard(input)).toBe(true)
  })
})
