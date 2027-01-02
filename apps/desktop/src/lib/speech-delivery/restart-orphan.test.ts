import { describe, expect, it } from 'vitest'

import type { SpokenReplyMessage } from '@/lib/spoken-reply'

import { createSpeechLedger, type SpeechLedgerIo } from '../../../electron/speech-ledger'

import { createDeliveryCore, type TurnSyncInput } from './core'
import type { SinkSpan, SpanAttempt, SpeechSinkPort } from './types'

describe('restart-orphan', () => {
  function memoryLedgerIo(): SpeechLedgerIo {
    let text = ''

    return {
      readText: () => {
        if (!text) {
          throw new Error('ENOENT')
        }

        return text
      },
      appendLine: line => {
        text += line
      },
      writeText: next => {
        text = next
      },
      now: () => Date.now(),
      pruneDays: 7
    }
  }

  class RecordingSink implements SpeechSinkPort {
    plays: SinkSpan[] = []

    async playSpan(span: SinkSpan): Promise<SpanAttempt> {
      this.plays.push(span)

      return { outcome: 'ended', started: true }
    }
  }

  const ASSISTANT = 'a-1'

  const LINES = [
    'Memory says one thing and the box says another so let me read the record first.',
    'The record is split between the history search and the profile by profile config check.',
    'Both copies now agree and the upgrade landed on every profile without a warning.'
  ]

  const input = (owner: SpokenReplyMessage, text: string): TurnSyncInput => ({
    sessionId: 'sess-1',
    messages: [owner, { id: ASSISTANT, role: 'assistant' }],
    assistantId: ASSISTANT,
    currentText: text,
    pending: false
  })

  const liveOwner: SpokenReplyMessage = { id: 'user-abc', role: 'user' }

  const durableOwner: SpokenReplyMessage = {
    id: '1792998691.1-7-user',
    role: 'user',
    rowId: 495177,
    messageUid: 'u9'
  }

  it('a reply read under its live id is not re-read under its uid after a restart', async () => {
    const disk = memoryLedgerIo()
    const sink1 = new RecordingSink()

    await createDeliveryCore({ ledger: createSpeechLedger(disk), sink: sink1 }).sync(
      input(liveOwner, LINES.slice(0, 2).join('\n'))
    )
    expect(sink1.plays.map(span => span.turnId)).toEqual(['turn:live-abc', 'turn:live-abc'])

    // The restart: a fresh ledger over the same bytes and a fresh core. The reply has grown.
    const sink2 = new RecordingSink()

    await createDeliveryCore({ ledger: createSpeechLedger(disk), sink: sink2 }).sync(
      input(durableOwner, LINES.join('\n'))
    )

    expect(sink2.plays.map(span => span.text)).toEqual([LINES[2]])
    expect(sink2.plays[0].turnId).toBe('turn:uid-u9')
  })

  it('counts a reply read under its live id as started after a restart', async () => {
    const disk = memoryLedgerIo()
    const text = LINES.join('\n')
    const restarted = () => createDeliveryCore({ ledger: createSpeechLedger(disk), sink: new RecordingSink() })

    expect(await restarted().heard(input(durableOwner, text))).toBe(false)
    await restarted().sync(input(liveOwner, LINES[0]))
    expect(await restarted().heard(input(durableOwner, text))).toBe(true)
  })

  it('a short first clip still lets the saved copy take over what was heard', async () => {
    const disk = memoryLedgerIo()
    const opener = 'Reading the page from the open browser directly:'
    const body = [opener, LINES[1]].join('\n')

    await createDeliveryCore({ ledger: createSpeechLedger(disk), sink: new RecordingSink() }).sync(
      input(liveOwner, body)
    )

    const sink2 = new RecordingSink()

    await createDeliveryCore({ ledger: createSpeechLedger(disk), sink: sink2 }).sync(
      input(durableOwner, [opener, LINES[1], LINES[2]].join('\n'))
    )

    expect(sink2.plays.map(span => span.text)).toEqual([LINES[2]])
  })

  it('a new reply that does not open with the orphaned text is still read in full', async () => {
    const disk = memoryLedgerIo()

    await createDeliveryCore({ ledger: createSpeechLedger(disk), sink: new RecordingSink() }).sync(
      input(liveOwner, LINES[0])
    )

    const sink2 = new RecordingSink()
    const other = 'A different reply about something else entirely, long enough to count as a real sentence.'

    await createDeliveryCore({ ledger: createSpeechLedger(disk), sink: sink2 }).sync(input(durableOwner, other))

    expect(sink2.plays.map(span => span.text)).toEqual([other])
  })
})

describe('row-lands-mid-turn', () => {
  const PARAGRAPHS = [
    'The first paragraph explains what the record says about the memory provider and its configs.',
    'The second paragraph walks through the update and the backups that were taken before it.',
    'So which app is the target and is it a binary a web app or a game that you own outright?'
  ]

  it('the playing provisional turn picks up the finished text and reads the tail itself', async () => {
    let core: ReturnType<typeof createDeliveryCore> | null = null
    const played: SinkSpan[] = []
    const warmed: string[] = []

    const finished: TurnSyncInput = {
      sessionId: 'sess-1',
      messages: [
        { id: '1792998691.1-7-user', role: 'user', rowId: 495177, messageUid: 'u9' },
        { id: 'a-1', role: 'assistant' }
      ],
      assistantId: 'a-1',
      currentText: PARAGRAPHS.join('\n\n'),
      pending: false
    }

    const sink: SpeechSinkPort = {
      async playSpan(span) {
        played.push(span)

        // The row lands while the first clip plays: the hook feeds the finished text by lookahead.
        if (played.length === 1) {
          core!.lookahead(finished)
        }

        return { outcome: 'ended', started: true }
      },
      prefetchSpan(span) {
        warmed.push(span.text)
      }
    }

    core = createDeliveryCore({
      ledger: createSpeechLedger({
        readText: () => {
          throw new Error('ENOENT')
        },
        appendLine: () => undefined,
        writeText: () => undefined,
        now: () => Date.now(),
        pruneDays: 0
      }),
      sink
    })

    await core.sync({
      sessionId: 'sess-1',
      messages: [
        { id: 'user-abc', role: 'user' },
        { id: 'a-1', role: 'assistant' }
      ],
      assistantId: 'a-1',
      currentText: PARAGRAPHS.join('\n\n'),
      pending: true
    })

    expect(warmed).toContain(PARAGRAPHS[2])
    expect(played.map(span => span.text).join(' ')).toContain(PARAGRAPHS[2])
    expect(played.every(span => span.turnId === 'turn:live-abc')).toBe(true)
  })
})
