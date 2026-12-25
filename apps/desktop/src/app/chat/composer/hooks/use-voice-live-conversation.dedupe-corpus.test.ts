// @vitest-environment jsdom
import { act, cleanup } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'

import type { LiveAdmission } from './live-voice-admissions'
import { admissionChat, useAdmissionChatSetup } from './use-voice-live-conversation.busy-mode.fixture'

// #142410's repeated-request check under busy_input_mode, over a generated corpus with main's hook
// as the oracle (split from use-voice-live-conversation.busy-mode.test.ts, sharing its harness).

vi.mock('@/lib/gemini-live', async () =>
  (await import('./use-voice-live-conversation.busy-mode.fixture')).geminiLiveMock()
)

describe('Live voice: each queued request is its own owner admission', () => {
  useAdmissionChatSetup()

  // The duplicate-request check is main's (`joinRunningTurn`): an engine-named request already
  // waiting, or the running request while a delegation holds the call, is the same request. This
  // PR changes none of its inputs: a Stop ends the request as on main, so every ordering sends
  // what main sends.
  describe('a repeated request, over a generated corpus of hand-off orderings', () => {
    type Step = 'dup' | 'end' | 'respeak' | 'stop' | 'stopRefused'

    interface Ordering {
      engine: 'gemini' | 'gpt-live'
      late: boolean
      mode: 'queue' | 'steer'
      steps: Step[]
    }

    type Fragment = { endMs: number; speaker: 'assistant' | 'user'; startMs: number; text: string }

    const REQUEST = 'Run the slow build'
    const STEPS: Step[] = ['dup', 'respeak', 'stop', 'stopRefused', 'end']

    /** A duplicate is Gemini's second copy of the hand-off just made (~1 s after it, a Stop may land
     *  between them): never of a hand-off from an earlier call or seconds before. */
    const dupAllowed = (prefix: Step[]) => {
      const before = prefix.at(-1)
      const hand = (step: Step | undefined) => step === undefined || step === 'respeak'

      return hand(before) || ((before === 'stop' || before === 'stopRefused') && hand(prefix.at(-2)))
    }

    /** Every ordering of up to three steps after the first hand-off, no step twice in a row. */
    const sequences = (length: number): Step[][] =>
      length === 0
        ? [[]]
        : sequences(length - 1).flatMap(prefix =>
            STEPS.filter(step => step !== prefix.at(-1) && (step !== 'dup' || dupAllowed(prefix))).map(step => [
              ...prefix,
              step
            ])
          )

    const corpus: Ordering[] = (['gemini', 'gpt-live'] as const).flatMap(engine =>
      [false, true].flatMap(late =>
        (['queue', 'steer'] as const).flatMap(mode =>
          [1, 2, 3].flatMap(length => sequences(length)).map(steps => ({ engine, late, mode, steps }))
        )
      )
    )

    const label = ({ engine, late, mode, steps }: Ordering) =>
      `${engine} ${mode}${late ? ' late-transcript' : ''}: handoff ${steps.join(' ')}`

    /** Plays one ordering; returns the requests sent (submits and steers) after each step, the
     *  first hand-off included. Each request sent starts its own owner turn at once. */
    async function play({ engine, late, mode, steps }: Ordering): Promise<number[]> {
      const onSteer = vi.fn(async (_text: string, _mode?: 'interrupt' | 'steer') => true)
      const chat = await admissionChat({ busyInputMode: mode, numbered: true, onSteer })
      const sent = () => chat.onSubmit.mock.calls.length + onSteer.mock.calls.length
      let clock = 0
      let context: Fragment[] = []
      let pendingLate: Fragment | null = null
      let n = 0
      const trace: number[] = []

      const words = (): Fragment => ({
        endMs: (clock += 1_000),
        speaker: 'user',
        startMs: clock - 1_000,
        text: REQUEST
      })

      const arrive = () => {
        if (pendingLate) {
          context = [...context, pendingLate]
          pendingLate = null
        }
      }

      const handOff = async () => {
        const submits = chat.onSubmit.mock.calls.length
        n += 1
        await act(async () => {
          void chat
            .handlersNow()
            .onDelegation(
              `del-${n}`,
              [...context],
              engine === 'gemini' ? { action: 'ask', request: REQUEST } : undefined
            )
          await Promise.resolve()
          await Promise.resolve()
        })

        if (chat.onSubmit.mock.calls.length > submits) {
          const admitted = (await chat.onSubmit.mock.results.at(-1)?.value) as LiveAdmission

          if (admitted && admitted.admissionId) {
            chat.start(admitted.admissionId, `u-${n}`, REQUEST)
          }
        }
      }

      const interrupted = (id: string) =>
        chat.chat.messages.push({
          id,
          interrupted: true,
          parts: [{ text: 'Building', type: 'text' }],
          role: 'assistant'
        } as ChatMessage)

      if (late) {
        pendingLate = words()
      } else {
        context = [words()]
      }

      await handOff()
      trace.push(sent())

      for (const [i, step] of steps.entries()) {
        if (step === 'dup') {
          await chat.wait(600)
          arrive()
          await handOff()
        } else if (step === 'respeak') {
          await chat.wait(3_000)
          arrive()
          context = [
            ...context,
            { endMs: (clock += 500), speaker: 'assistant', startMs: clock - 500, text: 'On it.' },
            words()
          ]
          await handOff()
        } else if (step === 'end') {
          await chat.wait(500)
          await act(async () => {
            await chat.hook.result.current.end()
          })
          await act(async () => {
            await chat.hook.result.current.start()
          })
          context = []
          pendingLate = null
        } else {
          await chat.wait(300)
          interrupted(`stopped-${i}`)
          chat.idle()
          await chat.wait(step === 'stop' ? 200 : 300)

          if (step === 'stopRefused') {
            const restored = chat.chat.messages.find(message => message.id === `stopped-${i}`)!
            restored.interrupted = false
            chat.hook.rerender({ busy: true })
            await chat.wait(200)
          }
        }

        trace.push(sent())
      }

      cleanup()

      return trace
    }

    // Requests sent per ordering (final count, one digit each, corpus order), frozen from main's
    // hook (`git show origin/main:` copies) on the same corpus: VOICE_DEDUPE_RECORD=<file> writes them.
    const MAIN_SENT =
      '111111111111112111111211111121111121111111211111121121112222111211111111112112112222211211111111111111112111111211111121111121111111211111121121112222111211111111112112112222211211111111111111112111111211111121111121111111211111121121112222111211111111112112112222211211111111111111112111111211111121111121111111211111121121112222111211111111112112112222211211121112111222212111211211222221121121132222322232232221112222211211211122222112112222211211121112111222212111211211222221121121132222322232232221112222211211211122222112112222211211110002111111111001100100222221121121121111211121121121111111100100211111111001001111100100110002111111111001100100222221121121121111211121121121111111100100211111111001001111100100'

    it(`sends what main sends on every ordering; after a Stop a repeat with no new speech never submits and the same words said again do (${corpus.length} orderings)`, async () => {
      const finals: number[] = []
      const failures: string[] = []

      for (const [index, ordering] of corpus.entries()) {
        const trace = await play(ordering)
        finals.push(trace.at(-1)!)

        if (process.env.VOICE_DEDUPE_RECORD) {
          continue
        }

        if (String(trace.at(-1)) !== MAIN_SENT[index]) {
          failures.push(`${label(ordering)}: sent ${trace.at(-1)}, main ${MAIN_SENT[index]}`)
        }

        // A Stop: per step, a duplicate (no new speech) of a request already sent adds nothing; the
        // same words said again after a confirmed Stop of the request that was sent add one (unless
        // a refused Stop since restored the running turn: then it is that turn's request again).
        let stoppedSinceSend = false

        for (const [i, step] of ordering.steps.includes('stop') ? ordering.steps.entries() : []) {
          const added = trace[i + 1] - trace[i]

          if (step === 'dup' && trace[i] > 0 && added !== 0) {
            failures.push(`${label(ordering)}: duplicate #${i + 1} submitted`)
          }

          if (step === 'respeak' && stoppedSinceSend && added !== 1) {
            failures.push(`${label(ordering)}: re-said after Stop, sent ${added}`)
          }

          stoppedSinceSend = added > 0 || step === 'stopRefused' ? false : stoppedSinceSend || step === 'stop'
        }
      }

      if (process.env.VOICE_DEDUPE_RECORD) {
        const { writeFileSync } = await import('node:fs')
        writeFileSync(process.env.VOICE_DEDUPE_RECORD, finals.join(''))

        return
      }

      expect(MAIN_SENT).toHaveLength(corpus.length)
      expect(failures).toEqual([])
    }, 600_000)

    // The four orderings earlier rounds of this check got wrong, as explicit rows.
    it.each([
      // Greptile 4998153521: Stop between Gemini's two identical hand-offs restarted the cancelled task.
      ['Stop between two identical hand-offs never restarts the task', ['stop', 'dup'], false, 1],
      // Review P2: Stop, then the same request genuinely said again, was swallowed.
      ['the same words said again after a Stop are sent', ['stop', 'respeak'], false, 2],
      // Review P2: Gemini's late transcript made one request submit twice.
      ['a late transcript never sends one request twice', ['dup'], true, 1],
      // Greptile 4999650322: a dropped duplicate made a later genuine repeat read as its missing words.
      [
        'a transcribed request, its duplicate, Stop, then the same words again: sent again',
        ['dup', 'stop', 'respeak'],
        false,
        2
      ]
    ] as [string, Step[], boolean, number][])('%s', async (_name, steps, late, expected) => {
      const trace = await play({ engine: 'gemini', late, mode: 'queue', steps })

      expect(trace.at(-1)).toBe(expected)
    })
  })
})
