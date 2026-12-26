/** One sentence heard in another chat is not text that moved: the reply that says it is read in full. */
import { describe, expect, it } from 'vitest'

import { createSpeechLedger } from '../../../electron/speech-ledger'

import { createDeliveryCore, type TurnSyncInput } from './core'

const SAID = 'All twelve tests pass and the build is clean.'

const reply = (sessionId: string, rowId: number, currentText: string, pending = false): TurnSyncInput => ({
  sessionId,
  messages: [
    { id: `u${rowId}`, role: 'user', rowId },
    { id: `a${rowId}`, role: 'assistant' }
  ],
  assistantId: `a${rowId}`,
  currentText,
  pending
})

const rig = () => {
  const plays: string[] = []
  const ledger = createSpeechLedger({ readText: () => '', appendLine: () => {}, writeText: () => {}, pruneDays: 0 })

  const pane = () =>
    createDeliveryCore({
      ledger,
      sink: {
        playSpan: async span => {
          plays.push(span.text)

          return { outcome: 'ended', started: true }
        }
      }
    })

  return { pane, plays }
}

describe('a sentence another chat already said', () => {
  it.each(['two panes', 'one pane'])('is read once this turn has spoken (%s)', async panes => {
    const { pane, plays } = rig()
    const a = pane()
    const b = panes === 'one pane' ? a : pane()

    await a.sync(reply('s1', 100, SAID))
    await b.sync(reply('s2', 200, 'Starting the check now.\n\n', true))
    await b.sync(reply('s2', 200, `Starting the check now.\n\n${SAID}`))

    expect(plays).toEqual([SAID, 'Starting the check now.', SAID])
  })
})
