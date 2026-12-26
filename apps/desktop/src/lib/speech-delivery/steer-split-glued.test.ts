import { describe, expect, it } from 'vitest'

import { createSpeechLedger } from '../../../electron/speech-ledger'

import { createDeliveryCore } from './core'
import type { SinkSpan } from './types'

const BEFORE = 'Adding the filter to both adapters and writing regression tests for every status string.'
const X = 'Let me verify my filter actually works.'
const Y = 'All 12 pass. Now the existing test suite, to confirm nothing regressed.'
const NEW = 'Say the word and I will restart the gateway as the last action of a turn.'

describe('a steer that splits a reply does not re-read a section glued across the split', () => {
  it('reads only the text that was never played', async () => {
    let file = ''

    const ledger = createSpeechLedger({
      readText: () => file,
      appendLine: line => void (file += line),
      writeText: next => void (file = next),
      pruneDays: 0
    })

    const plays: SinkSpan[] = []

    const core = createDeliveryCore({
      ledger,
      sink: {
        playSpan: async (span: SinkSpan) => {
          plays.push(span)

          return { outcome: 'ended' as const, started: true }
        }
      }
    })

    await core.sync({
      sessionId: 's',
      messages: [{ id: 'u1', role: 'user', rowId: 560 }, { id: 'a1', role: 'assistant' }],
      assistantId: 'a1',
      currentText: [BEFORE, X, Y].join('\n\n'),
      pending: false
    })
    expect(plays.length).toBeGreaterThan(0)
    plays.length = 0

    // Saved: the steer's row now owns the tail, and the save glued X onto Y.
    await core.sync({
      sessionId: 's',
      messages: [
        { id: 'u1', role: 'user', rowId: 560 },
        { id: 'a1', role: 'assistant' },
        { id: 'u2', role: 'user', rowId: 578 },
        { id: 'a2', role: 'assistant' }
      ],
      assistantId: 'a2',
      currentText: `${X}${Y}\n\n${NEW}`,
      pending: false
    })

    expect(plays.map(span => span.text).join(' ')).toBe(NEW)
  })
})
