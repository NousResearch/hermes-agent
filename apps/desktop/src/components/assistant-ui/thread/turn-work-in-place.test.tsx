import type { ThreadMessage } from '@assistant-ui/react'
import { cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import * as gateway from '@/store/gateway'
import { $activeSessionId, _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'
import { $showToolActivity } from '@/store/tool-activity'
import { $toolDisclosureStates, setToolViewMode } from '@/store/tool-view'

import { stubThreadEnvironment, stubThreadViewportSize, ThreadRuntime, userMessage } from '../test-utils'
import { Thread } from '../thread'

stubThreadEnvironment()
stubThreadViewportSize()

type Step = 'call' | 'card' | 'file' | 'note' | 'thought'
type Part = Record<string, unknown>

/** Step `n` ran from 100 + 10n to 104 + 10n. */
const part = (step: Step, n: number, timed = true): Part => {
  const times = timed ? { timestamp: 100 + n * 10, completedAt: 104 + n * 10 } : {}

  if (step === 'note' || step === 'file') {
    const file = step === 'file' ? '\n\n[build.log](#media:%2Ftmp%2Fbuild.log)' : ''

    return { type: 'text', text: `Note ${n}.${file}`, ...times }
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
    .map(el => (el.matches(LINE) ? 'work' : el.matches(CARD) ? 'card' : el.matches('[data-reply-content]') ? el.textContent!.match(/Note \d+\./)![0] : 'thought'))

/**
 * The steps in the order they happened, each run of steps that made a call as one line. A note folds with
 * its run when a later call follows it; the turn's last text, a file handed over and a card never do.
 */
function happened(steps: readonly Step[]): string[] {
  const order: string[] = []
  const lastText = steps.findLastIndex(step => step === 'note' || step === 'file')
  const lastCall = steps.findLastIndex(step => step === 'call' || step === 'card')
  let run: { shown: string; step: Step }[] = []

  const close = () => {
    order.push(...(run.some(({ step }) => step === 'call') ? ['work'] : run.map(({ shown }) => shown)))
    run = []
  }

  steps.forEach((step, n) => {
    const shown = step === 'note' || step === 'file' ? `Note ${n}.` : step

    if (step === 'card' || step === 'file' || (step === 'note' && (n === lastText || n > lastCall))) {
      close()
      order.push(shown)
    } else {
      run.push({ shown, step })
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
  ['call', 'call', 'card', 'call', 'note'],
  ['note', 'call', 'file', 'note', 'call', 'note'],
  ['card', 'note', 'call', 'note', 'call']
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
  $showToolActivity.set(true)
  _resetSessionOwnerHintsForTests()
  vi.restoreAllMocks()
})

describe('a finished turn keeps the order it happened in', () => {
  it.each([
    { prompt: 'Show the board', activity: true },
    { prompt: 'Message from 🤖 Hermes (@hermes): Show the board', activity: false }
  ])('keeps the same MCP App frame when the reply settles (tool activity: $activity)', async ({ prompt, activity }) => {
    $showToolActivity.set(activity)
    setSessionOwnerHint('sess-in-place', { connectionId: 'local', profile: 'default' })
    const request = vi.spyOn(gateway, 'requestGatewayForAgent').mockResolvedValue({ status: 'result', html: '<p>Board</p>' })
    const app = {
      ...part('call', 1),
      toolName: 'mcp__demo__show',
      args: {},
      argsText: '{}',
      result: 'Board',
      toolResultMetadata: { mcp_app: { view_token: 'board', resource_uri: 'ui://demo/board' } }
    }
    const work = [part('call', 0), app]
    const reply = (message: ThreadMessage) => (
      <ThreadRuntime messages={[userMessage('u', prompt), message]}>
        <Thread />
      </ThreadRuntime>
    )
    const { container, findByText, rerender } = render(reply({ ...bubble('a', work), status: { type: 'running' } }))
    const frame = () => container.querySelector('[data-slot="mcp-app-frame"]')

    await waitFor(() => expect(frame()).toBeTruthy())
    const original = frame()
    const stored = { ...app, args: { hermes_tool_labels: [{ app: 'Demo', text: 'Board' }] } }
    rerender(reply(bubble('a', [work[0], stored, part('note', 2)])))
    await findByText('Note 2.')
    expect(frame()).toBe(original)
    expect(original?.closest('details:not([open])')).toBeNull()
    expect(request.mock.calls.filter(([, , method]) => method === 'mcp.app.view')).toHaveLength(1)
  })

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

  it('folds notes and calls into one line of the turn’s length, and keeps it open when the turn is re-read', async () => {
    const steps: Step[] = ['note', 'call', 'call', 'note', 'call', 'call', 'call', 'note']
    const parts = (timed: boolean) => steps.map((step, n) => part(step, n, timed))
    const live = bubblePerNote(parts(true)).map((message, index, all) =>
      index === all.length - 1 ? bubble(message.id, message.content as unknown as Part[], { durationS: 90, rowId: 7 }) : message
    )
    const { container, rerender } = render(tree(live))

    const opened = () =>
      [...container.querySelectorAll('[data-reply-content], [data-tool-row]')].map(
        el => el.textContent?.match(/build \d|Note \d/)?.[0]
      )

    const inOrder = ['Note 0', 'build 1', 'build 2', 'Note 3', 'build 4', 'build 5', 'build 6', 'Note 7']

    await waitFor(() => expect(lines(container).map(line => line.textContent)).toEqual(['Worked for 1m 30s']))
    expect(seen(container)).toEqual(['work', 'Note 7.'])
    fireEvent.click(lines(container)[0]!.querySelector('button')!)
    expect(opened()).toEqual(inOrder)

    rerender(tree([bubble('stored', parts(false), { durationS: 90, rowId: 7 })]))
    await waitFor(() => expect(container.querySelectorAll('[data-message-id="stored"]')).toHaveLength(1))
    expect(lines(container).map(line => line.textContent)).toEqual(['Worked for 1m 30s'])
    expect(opened()).toEqual(inOrder)
  })
})
