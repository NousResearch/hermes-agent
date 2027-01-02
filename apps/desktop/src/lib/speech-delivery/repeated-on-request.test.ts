/**
 * "Say that again": a new turn that repeats a reply still shown under an earlier turn is a new
 * reply and is read. Only text that LEFT the turn it was read under is moved text.
 */
import { describe, expect, it } from 'vitest'

import { createSpeechLedger } from '../../../electron/speech-ledger'

import { createDeliveryCore } from './core'
import type { SinkSpan } from './types'

const REPLY = [
  'The backup finished at nine and copied every one of the changed files.',
  'Two of the older archives were removed because they were past the limit.',
  'The next run is planned for tomorrow evening at the usual time.'
].join('\n\n')

describe('a reply repeated on request', () => {
  it('is read in full although the same sentences were read a minute ago', async () => {
    let file = ''
    let clock = 1_000_000_000_000
    const plays: SinkSpan[] = []

    const core = createDeliveryCore({
      ledger: createSpeechLedger({
        readText: () => file,
        appendLine: line => void (file += line),
        writeText: next => void (file = next),
        now: () => clock,
        pruneDays: 0
      }),
      now: () => clock,
      sink: {
        playSpan: async span => {
          plays.push(span)

          return { outcome: 'ended', started: true }
        }
      }
    })

    const first = [
      { id: 'u1', role: 'user', rowId: 500 },
      { id: 'a1', role: 'assistant' }
    ]

    await core.sync({ sessionId: 's', messages: first, assistantId: 'a1', currentText: REPLY, pending: false })
    const once = plays.map(span => span.text).join(' ')

    clock += 60_000
    plays.length = 0

    await core.sync({
      sessionId: 's',
      messages: [...first, { id: 'u2', role: 'user', rowId: 510 }, { id: 'a2', role: 'assistant' }],
      assistantId: 'a2',
      currentText: REPLY,
      pending: false,
      previous: { userId: 'u1', currentText: REPLY }
    })

    expect(plays.map(span => span.text).join(' ')).toBe(once)
  })
})
