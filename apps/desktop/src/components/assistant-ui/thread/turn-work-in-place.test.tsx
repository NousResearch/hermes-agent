import type { ThreadMessage } from '@assistant-ui/react'
import { cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $activeSessionId } from '@/store/session'
import { $toolDisclosureStates, setToolViewMode } from '@/store/tool-view'

import { stubThreadEnvironment, stubThreadViewportSize, ThreadRuntime, userMessage } from '../test-utils'
import { Thread } from '../thread'

stubThreadEnvironment()
stubThreadViewportSize()

type Step = 'call' | 'card' | 'note' | 'thought'
type Part = Record<string, unknown>

/** Step `n` ran from 100 + 10n to 104 + 10n. */
const part = (step: Step, n: number, timed = true): Part => {
  const times = timed ? { timestamp: 100 + n * 10, completedAt: 104 + n * 10 } : {}

  if (step === 'note') {
    return { type: 'text', text: `Note ${n}.`, ...times }
  }

  if (step === 'thought') {
    return { type: 'reasoning', text: `Thinking about ${n}.`, ...times }
  }

  const args = step === 'card' ? { prompt: 'a chart' } : { command: `build ${n}` }

  return {
    type: 'tool-call',
    toolCallId: `t-${n}`,
    toolName: step === 'card' ? 'image_generate' : 'terminal',
    args,
    argsText: JSON.stringify(args),
    result: step === 'card' ? { success: true, image: `https://example.org/${n}.png` } : { exit_code: 0, stdout: 'ok' },
    ...times
  }
}

const bubble = (id: string, content: Part[], custom: Part = {}): ThreadMessage =>
  ({
    id,
    role: 'assistant',
    content,
    status: { type: 'complete', reason: 'stop' },
    createdAt: new Date('2026-12-01T00:00:00.000Z'),
    metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom }
  }) as unknown as ThreadMessage

const stored = (parts: Part[]) => [bubble('stored', parts)]
const bubblePerStep = (parts: Part[]) => parts.map((item, index) => bubble(`live-${index}`, [item]))

/** As the stream seals bubbles: a note opens one, and the work after it joins. */
const bubblePerNote = (parts: Part[]) =>
  parts
    .reduce<Part[][]>((bubbles, item) => {
      if (item.type === 'text' || !bubbles.length) {
        bubbles.push([])
      }

      bubbles.at(-1)!.push(item)

      return bubbles
    }, [])
    .map((content, index) => bubble(`live-${index}`, content))

const tree = (messages: ThreadMessage[]) => (
  <ThreadRuntime messages={[userMessage(), ...messages]}>
    <Thread />
  </ThreadRuntime>
)

const LINE = '[data-slot="aui_turn-work-summary"]'
const CARD = '[data-slot="aui_generated-image"]'

const lines = (container: HTMLElement) => [...container.querySelectorAll<HTMLElement>(LINE)]

/** What a reader sees of the reply, top to bottom. */
const seen = (container: HTMLElement) =>
  [
    ...container.querySelectorAll<HTMLElement>(
      `[data-reply-content], ${LINE}, ${CARD}, [data-slot="aui_thinking-disclosure"]`
    )
  ]
    .filter(el => !el.closest('[data-message-id]')?.querySelector('[data-slot="aui_work-folded-message"]'))
    .map(el =>
      el.matches(LINE)
        ? 'work'
        : el.matches(CARD)
          ? 'card'
          : el.matches('[data-reply-content]')
            ? el.textContent!
            : 'thought'
    )

/** The steps in the order they happened, each run of steps that made a call as one line. */
function happened(steps: readonly Step[]): string[] {
  const order: string[] = []
  let run: Step[] = []

  const close = () => {
    order.push(...(run.includes('call') ? ['work'] : run.length ? ['thought'] : []))
    run = []
  }

  steps.forEach((step, n) => {
    if (step === 'call' || step === 'thought') {
      run.push(step)
    } else {
      close()
      order.push(step === 'note' ? `Note ${n}.` : 'card')
    }
  })
  close()

  return order
}

const KINDS: readonly Step[] = ['call', 'card', 'note', 'thought']

/** Every turn of up to three steps that made a call, plus longer ones: work resumed twice, a late call. */
const ALL_TURNS: Step[][] = [
  ...KINDS.map(a => [a]),
  ...KINDS.flatMap(a => KINDS.map(b => [a, b])),
  ...KINDS.flatMap(a => KINDS.flatMap(b => KINDS.map(c => [a, b, c]))),
  ['note', 'call', 'note', 'call', 'note'],
  ['thought', 'note', 'thought', 'call', 'call', 'thought', 'note', 'call'],
  ['call', 'call', 'card', 'call', 'note']
]

// Back-to-back thoughts read as one row in one bubble and two in two: not what is asked here.
const TURNS = ALL_TURNS.filter(steps => steps.includes('call') && !/thought,thought/.test(steps.join()))

beforeEach(() => {
  $activeSessionId.set('sess-in-place')
  $toolDisclosureStates.set({})
  setToolViewMode('product')
})

afterEach(() => {
  cleanup()
  $activeSessionId.set(null)
})

describe('a finished turn keeps the order it happened in', () => {
  it.each([
    ['one stored bubble', stored],
    ['a bubble per note', bubblePerNote],
    ['a bubble per step', bubblePerStep]
  ])('folds each run of work where it happened (%s)', async (_shape, split) => {
    for (const steps of TURNS) {
      const { container, unmount } = render(tree(split(steps.map((step, n) => part(step, n)))))

      await waitFor(() => expect(lines(container).length).toBeGreaterThan(0))
      expect(seen(container), steps.join(' > ')).toEqual(happened(steps))
      unmount()
    }
  })

  it('gives each line its own rows and length, and keeps an opened one open when the turn is re-read', async () => {
    const steps: Step[] = ['note', 'call', 'call', 'note', 'call', 'call', 'call', 'note']
    const parts = (timed: boolean) => steps.map((step, n) => part(step, n, timed))
    // The turn took 90s; its two runs took 14s and 24s.
    const live = bubblePerNote(parts(true)).map((message, index, all) =>
      index === all.length - 1
        ? bubble(message.id, message.content as unknown as Part[], { durationS: 90, rowId: 7 })
        : message
    )
    const { container, rerender } = render(tree(live))
    const rows = () =>
      [...container.querySelectorAll('[data-tool-row]')].map(row => row.textContent?.match(/build \d/)?.[0])

    await waitFor(() =>
      expect(lines(container).map(line => line.textContent)).toEqual(['Worked for 14s', 'Worked for 24s'])
    )
    fireEvent.click(lines(container)[1]!.querySelector('button')!)
    expect(rows()).toEqual(['build 4', 'build 5', 'build 6'])

    // Read back as one bubble whose rows carry no times: no length is better than a wrong one.
    rerender(tree([bubble('stored', parts(false), { durationS: 90, rowId: 7 })]))
    await waitFor(() => expect(lines(container).map(line => line.textContent)).toEqual(['Worked', 'Worked']))
    expect(rows()).toEqual(['build 4', 'build 5', 'build 6'])
    expect(seen(container)).toEqual(happened(steps))
  })
})
