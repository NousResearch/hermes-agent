/** A Stop pressed while the turn still wears its provisional id holds once the turn's row lands. */
import { describe, expect, it } from 'vitest'

import type { SpokenReplyMessage } from '@/lib/spoken-reply'

import { createSpeechLedger } from '../../../electron/speech-ledger'

import { sentenceChunker } from './chunk'
import { createDeliveryCore, type StopMode } from './core'
import type { SinkSpan, SpanAttempt, SpeechSinkPort } from './types'

const LIVE: SpokenReplyMessage[] = [
  { id: 'user-abc', role: 'user' },
  { id: 'a1', role: 'assistant' }
]

const LANDED: SpokenReplyMessage[] = [
  { id: 'r1', role: 'user', rowId: 900, messageUid: 'u9' },
  { id: 'a1', role: 'assistant' }
]

const A = 'Looking at the log from your test run now. The second hop never reached the relay.'
const A_MORE = ' Checking the relay timeout next.'
const B = 'The fix is deployed and the gate passed.'

function harness(stopMode: StopMode) {
  let text = ''

  const ledger = createSpeechLedger({
    readText: () => text,
    appendLine: line => {
      text += line
    },
    writeText: next => {
      text = next
    },
    pruneDays: 0
  })

  let halt = 0
  let pressStopOnNextPlay = false
  const plays: string[] = []

  const sink: SpeechSinkPort = {
    playSpan: async (span: SinkSpan): Promise<SpanAttempt> => {
      plays.push(span.text)

      if (pressStopOnNextPlay) {
        pressStopOnNextPlay = false
        halt += 1

        return { outcome: 'interrupted', started: true }
      }

      return { outcome: 'ended', started: true }
    }
  }

  const core = createDeliveryCore({
    ledger,
    sink,
    chunk: sentenceChunker,
    haltToken: () => halt,
    stopMode: () => stopMode
  })

  return {
    plays,
    stopDuringNextClip: () => {
      pressStopOnNextPlay = true
    },
    sync: (messages: SpokenReplyMessage[], currentText: string, segmentStarts: number[], pending: boolean) =>
      core.sync({ sessionId: 's1', messages, assistantId: 'a1', currentText, pending, segmentStarts })
  }
}

describe('a Stop survives the turn row landing', () => {
  it("'turn' mode: the retired turn is not read again under its durable id", async () => {
    const h = harness('turn')

    h.stopDuringNextClip()
    await h.sync(LIVE, A, [0], true)
    expect(h.plays).toHaveLength(1)

    await h.sync(LANDED, A + A_MORE, [0], false)
    expect(h.plays).toHaveLength(1)
  })

  it("'current' mode: the stopped message stays silent while it streams on, a later one reads", async () => {
    const h = harness('current')

    h.stopDuringNextClip()
    await h.sync(LIVE, A, [0], true)
    expect(h.plays).toHaveLength(1)

    await h.sync(LANDED, A + A_MORE, [0], true)
    expect(h.plays).toHaveLength(1)

    await h.sync(LANDED, `${A}${A_MORE}\n\n${B}`, [0, A.length + A_MORE.length + 2], false)
    expect(h.plays).toEqual(['Looking at the log from your test run now.', B])
  })
})
