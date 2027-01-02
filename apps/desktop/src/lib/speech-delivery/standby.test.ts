import { describe, expect, it } from 'vitest'

import type { SpokenReplyMessage } from '@/lib/spoken-reply'

import { createSpeechLedger } from '../../../electron/speech-ledger'

import { createDeliveryCore, type TurnSyncInput } from './core'
import type { SinkSpan } from './types'

describe('a background tab stands by', () => {
  const LINES = [
    'The first paragraph of the reply is read while the tab is on screen.',
    'The second paragraph waits because the tab went into the background.',
    'The third paragraph is read once the tab is shown again.'
  ]

  const messages: SpokenReplyMessage[] = [
    { id: 'u', role: 'user', rowId: 902 },
    { id: 'a', role: 'assistant' }
  ]

  const input: TurnSyncInput = {
    sessionId: 's',
    messages,
    assistantId: 'a',
    currentText: LINES.join('\n\n'),
    pending: false
  }

  it('stops before the next clip while hidden and resumes where it stopped', async () => {
    let file = ''
    let hidden = false
    const plays: SinkSpan[] = []

    const core = createDeliveryCore({
      ledger: createSpeechLedger({
        readText: () => file,
        appendLine: line => void (file += line),
        writeText: next => void (file = next),
        pruneDays: 0
      }),
      sink: {
        playSpan: async span => {
          plays.push(span)
          hidden = true // the tab is switched away while the first clip plays

          return { outcome: 'ended', started: true }
        }
      },
      standBy: () => hidden
    })

    await core.sync(input)
    expect(plays).toHaveLength(1)

    hidden = false
    plays.length = 0
    const resumed: SinkSpan[] = []

    const core2 = createDeliveryCore({
      ledger: createSpeechLedger({
        readText: () => file,
        appendLine: line => void (file += line),
        writeText: next => void (file = next),
        pruneDays: 0
      }),
      sink: {
        playSpan: async span => {
          resumed.push(span)

          return { outcome: 'ended', started: true }
        }
      },
      standBy: () => false
    })

    await core2.sync(input)

    const read = resumed.map(span => span.text).join(' ')
    expect(read).not.toContain(LINES[0])
    expect(read).toContain(LINES[2])
  })

  it('stands by when the turn is no longer the chat on screen', async () => {
    let file = ''
    let onScreen = 's'
    const plays: SinkSpan[] = []

    const core = createDeliveryCore({
      ledger: createSpeechLedger({
        readText: () => file,
        appendLine: line => void (file += line),
        writeText: next => void (file = next),
        pruneDays: 0
      }),
      sink: {
        playSpan: async span => {
          plays.push(span)
          onScreen = 'other' // the user opens another chat while the first clip plays

          return { outcome: 'ended', started: true }
        }
      },
      standBy: turnSession => turnSession !== onScreen
    })

    await core.sync(input)
    expect(plays).toHaveLength(1)
  })
})
