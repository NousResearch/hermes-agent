import { describe, expect, it } from 'vitest'

import type { SpokenReplyMessage } from '@/lib/spoken-reply'

import { createSpeechLedger } from '../../../electron/speech-ledger'

import { createDeliveryCore, type TurnSyncInput } from './core'
import type { SinkSpan } from './types'

describe('a Stop dismisses replies waiting to be read', () => {
  const setup = () => {
    let file = ''
    const plays: SinkSpan[] = []

    const ledger = createSpeechLedger({
      readText: () => file,
      appendLine: line => void (file += line),
      writeText: next => void (file = next),
      pruneDays: 0
    })

    const core = createDeliveryCore({
      ledger,
      sink: {
        playSpan: async span => {
          plays.push(span)

          return { outcome: 'ended', started: true }
        }
      }
    })

    return { core, plays }
  }

  const messages: SpokenReplyMessage[] = [
    { id: 'u', role: 'user', rowId: 901 },
    { id: 'a', role: 'assistant' }
  ]

  const input = (currentText: string, pending = false): TurnSyncInput => ({
    sessionId: 's',
    messages,
    assistantId: 'a',
    currentText,
    pending
  })

  const WAITING = 'The queued reply finished while another one was being read aloud.'
  const LATER = 'A new message arrived after the Stop and should still be read.'

  it('a dismissed reply is never read', async () => {
    const { core, plays } = setup()

    await core.dismiss(input(WAITING))
    await core.sync(input(WAITING))

    expect(plays).toEqual([])
  })

  it('text that reaches a dismissed reply after the Stop still reads', async () => {
    const { core, plays } = setup()

    await core.dismiss(input(WAITING, true))
    await core.sync(input(`${WAITING}\n\n${LATER}`))

    expect(plays.map(span => span.text.trim())).toEqual([LATER])
  })
})
