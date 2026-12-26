import { describe, expect, it } from 'vitest'

import type { SpokenReplyMessage } from '@/lib/spoken-reply'

import { createSpeechLedger } from '../../../electron/speech-ledger'

import { sentenceChunker } from './chunk'
import { createDeliveryCore } from './core'
import type { SinkSpan, SpeechLedger } from './types'

function memoryLedger(): SpeechLedger {
  let text = ''

  return createSpeechLedger({
    readText: () => text,
    appendLine: line => {
      text += line
    },
    writeText: next => {
      text = next
    },
    pruneDays: 0
  })
}

const progress = 'Checking the gateway logs for the restart now.'
const tool = 'Patching the read aloud hook and running the tests.'
const final = 'Done: the read aloud fix is in and every test passes.'
const text = `${progress}\n\n${tool}\n\n${final}`
const starts = [0, progress.length + 2, progress.length + tool.length + 4]

const messages: SpokenReplyMessage[] = [
  { id: 'u1', role: 'user', rowId: 800 },
  { id: 'a1', role: 'assistant' }
]

function harness() {
  const plays: SinkSpan[] = []
  const ledger = memoryLedger()

  const core = createDeliveryCore({
    ledger,
    sink: {
      playSpan: async span => {
        plays.push(span)

        return { outcome: 'ended', started: true }
      }
    },
    chunk: sentenceChunker
  })

  return { core, ledger, voiced: () => plays.map(play => play.text) }
}

describe('final-only read-aloud', () => {
  it('reads only the final reply of a finished turn', async () => {
    const h = harness()

    await h.core.sync({
      sessionId: 's1',
      messages,
      assistantId: 'a1',
      currentText: text,
      pending: false,
      segmentStarts: starts,
      readFrom: starts[2]
    })

    expect(h.voiced()).toEqual([final])
  })

  it('commits the skipped progress notes, so the mode switched off later does not read them', async () => {
    const h = harness()

    await h.core.sync({
      sessionId: 's1',
      messages,
      assistantId: 'a1',
      currentText: text,
      pending: false,
      segmentStarts: starts,
      readFrom: starts[2]
    })
    await h.core.sync({ sessionId: 's1', messages, assistantId: 'a1', currentText: text, pending: false, segmentStarts: starts })

    expect(h.voiced()).toEqual([final])

    const cursor = await h.ledger.cursor('turn:800')
    expect(cursor.heardText).toContain(progress)
    expect(cursor.heardText).toContain(tool)
  })

  it('reads every message when the mode is off', async () => {
    const h = harness()

    await h.core.sync({ sessionId: 's1', messages, assistantId: 'a1', currentText: text, pending: false, segmentStarts: starts })

    expect(h.voiced()).toEqual([progress, tool, final])
  })
})
