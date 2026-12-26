import { describe, expect, it } from 'vitest'

import { createSpeechLedger } from '../../../electron/speech-ledger'

import { createDeliveryCore } from './core'
import type { SinkSpan } from './types'

const A = 'Recalling first whether we have seen this bug before in any earlier session notes.'
const B = 'No prior record of this exact upload failure turns up in the notes or the history.'
const C = 'Gathering evidence about where uploaded files land and what the desktop log says.'
const NEW = 'The upload handler drops the image when text is typed before the file finishes attaching.'

describe('text read in an earlier turn is not read again after it moved and was glued', () => {
  it('a fresh pane reads only what was never played', async () => {
    let file = ''

    const ledger = () =>
      createSpeechLedger({ readText: () => file, appendLine: line => void (file += line), writeText: next => void (file = next), pruneDays: 0 })

    const sink = (plays: SinkSpan[]) => ({
      playSpan: async (span: SinkSpan) => {
        plays.push(span)

        return { outcome: 'ended' as const, started: true }
      }
    })

    const first: SinkSpan[] = []

    await createDeliveryCore({ ledger: ledger(), sink: sink(first) }).sync({
      sessionId: 's',
      messages: [{ id: 'u1', role: 'user', rowId: 63 }, { id: 'a1', role: 'assistant' }],
      assistantId: 'a1',
      currentText: [A, B, C].join('\n\n'),
      pending: false
    })
    expect(first.length).toBeGreaterThan(0)

    // Another pane, after the save: the same reply now belongs to a turn three user rows on, glued.
    const again: SinkSpan[] = []

    await createDeliveryCore({ ledger: ledger(), sink: sink(again) }).sync({
      sessionId: 's',
      messages: [
        { id: 'u1', role: 'user', rowId: 63 },
        { id: 'u2', role: 'user', rowId: 65 },
        { id: 'u3', role: 'user', rowId: 96 },
        { id: 'u4', role: 'user', rowId: 98 },
        { id: 'a1', role: 'assistant' }
      ],
      assistantId: 'a1',
      currentText: `${A.slice(0, -1)}:${B} ${C}\n\n${NEW}`,
      pending: false
    })

    expect(again.map(span => span.text).join(' ')).toBe(NEW)
  })

  it('a fresh turn minutes later does not read the moved reply again', async () => {
    let file = ''
    let clock = 1_000_000_000_000

    const ledger = () =>
      createSpeechLedger({
        readText: () => file,
        appendLine: line => void (file += line),
        writeText: next => void (file = next),
        now: () => clock,
        pruneDays: 0
      })

    const plays: SinkSpan[] = []

    const sink = {
      playSpan: async (span: SinkSpan) => {
        plays.push(span)

        return { outcome: 'ended' as const, started: true }
      }
    }

    await createDeliveryCore({ ledger: ledger(), sink, now: () => clock }).sync({
      sessionId: 's',
      messages: [{ id: 'u1', role: 'user', rowId: 300 }, { id: 'a1', role: 'assistant' }],
      assistantId: 'a1',
      currentText: [A, B, C].join('\n\n'),
      pending: false
    })

    clock += 23 * 60_000
    plays.length = 0

    await createDeliveryCore({ ledger: ledger(), sink, now: () => clock }).sync({
      sessionId: 's',
      messages: [
        { id: 'u1', role: 'user', rowId: 300 },
        { id: 'u2', role: 'user', rowId: 310 },
        { id: 'a1', role: 'assistant' }
      ],
      assistantId: 'a1',
      currentText: [A, B, C, NEW].join('\n\n'),
      pending: false
    })

    expect(plays.map(span => span.text).join(' ')).toBe(NEW)
  })

  it('a fresh turn hours later does not read the moved reply again', async () => {
    let file = ''
    let clock = 1_000_000_000_000

    const ledger = () =>
      createSpeechLedger({
        readText: () => file,
        appendLine: line => void (file += line),
        writeText: next => void (file = next),
        now: () => clock,
        pruneDays: 0
      })

    const plays: SinkSpan[] = []

    const sink = {
      playSpan: async (span: SinkSpan) => {
        plays.push(span)

        return { outcome: 'ended' as const, started: true }
      }
    }

    await createDeliveryCore({ ledger: ledger(), sink, now: () => clock }).sync({
      sessionId: 's',
      messages: [{ id: 'u1', role: 'user', rowId: 300 }, { id: 'a1', role: 'assistant' }],
      assistantId: 'a1',
      currentText: [A, B, C].join('\n\n'),
      pending: false
    })

    clock += 8.5 * 60 * 60_000
    plays.length = 0

    await createDeliveryCore({ ledger: ledger(), sink, now: () => clock }).sync({
      sessionId: 's',
      messages: [
        { id: 'u1', role: 'user', rowId: 300 },
        { id: 'u2', role: 'user', rowId: 310 },
        { id: 'a1', role: 'assistant' }
      ],
      assistantId: 'a1',
      currentText: [A, B, C, NEW].join('\n\n'),
      pending: false
    })

    expect(plays.map(span => span.text).join(' ')).toBe(NEW)
  })
})
