import type { PersistedTurn } from '@hermes/shared'
import { describe, expect, it } from 'vitest'

import { graftRefreshedTailOntoBackfill } from '@/app/chat/transcript-backfill'
import { type ChatMessage, chatMessageText, toChatMessages } from '@/lib/chat-messages'
import type { SessionMessage } from '@/types/hermes'

/**
 * A 90-step turn stores 183 rows, more than the newest 120-row page. When it
 * settles, the page starts inside the turn (step 32) and the window still holds
 * the whole turn as live bubbles. Every step must render once, in order, with
 * the prompt still on screen.
 */

const STEPS = 90
const PROMPT = 'Run the long build check number 1'
const NOTICE = "You've reached the maximum number of tool-calling iterations allowed."
const FINAL = 'I ran out of steps for this turn (90 tool calls).'
const SUBMISSION = 'sub-long-turn'
const PAGE_LIMIT = 120

const at = (id: number) => 1_000 + id
const step = (n: number) => `## Step ${n}: checking the build`

/** Rows 1..183: prompt, 90 narrated tool rounds, the iteration-limit notice, the reply. */
function storedTurn(): SessionMessage[] {
  const rows: SessionMessage[] = [{ id: 1, role: 'user', content: PROMPT, timestamp: at(1) } as SessionMessage]

  for (let n = 1; n <= STEPS; n += 1) {
    const call = `call_${n - 1}`
    rows.push(
      {
        id: 2 * n,
        role: 'assistant',
        content: step(n),
        timestamp: at(2 * n),
        tool_calls: [{ id: call, type: 'function', function: { name: 'terminal', arguments: '{"command":"ls"}' } }]
      } as SessionMessage,
      {
        id: 2 * n + 1,
        role: 'tool',
        content: 'ok',
        tool_call_id: call,
        tool_name: 'terminal',
        timestamp: at(2 * n + 1)
      } as SessionMessage
    )
  }

  rows.push(
    { id: 182, role: 'user', content: NOTICE, timestamp: at(182) } as SessionMessage,
    { id: 183, role: 'assistant', content: FINAL, timestamp: at(183) } as SessionMessage
  )

  return rows
}

const receipt: PersistedTurn = {
  row_ids: Array.from({ length: 183 }, (_, index) => index + 1),
  complete: false,
  user_row_id: 1,
  user_row_ids: [1, 182],
  final_assistant_row_id: 183,
  submission_id: SUBMISSION
}

const liveTool = (index: number) => ({
  type: 'tool-call' as const,
  toolCallId: `call_${index}`,
  toolName: 'terminal',
  args: { command: 'ls' } as never,
  argsText: '{"command":"ls"}',
  result: 'ok'
})

/**
 * The window as the stream drew it: the bound prompt, one unbound bubble per
 * step (each opening with the previous step's tool card, as the stream seals
 * narration before each tool), and the bound reply carrying the last tool.
 */
function liveWindow(turn = receipt, reply = FINAL): ChatMessage[] {
  const bubbles: ChatMessage[] = Array.from({ length: STEPS }, (_, index) => ({
    id: `assistant-stream-${index + 1}`,
    role: 'assistant',
    parts: [...(index ? [liveTool(index - 1)] : []), { type: 'text', text: `\n\n${step(index + 1)}` }]
  }))

  return [
    { id: `user-${SUBMISSION}`, role: 'user', rowId: 1, parts: [{ type: 'text', text: PROMPT }] },
    ...bubbles,
    {
      id: `assistant-stream-${STEPS + 1}`,
      role: 'assistant',
      rowId: turn.final_assistant_row_id ?? undefined,
      persistedTurn: turn,
      parts: [liveTool(STEPS - 1), { type: 'text', text: reply, sourceRowId: turn.final_assistant_row_id ?? undefined }]
    }
  ]
}

const newestPage = (rows: SessionMessage[]) => toChatMessages(rows.slice(-PAGE_LIMIT))

/** How often each step's heading renders, in render order. */
function stepRuns(messages: ChatMessage[]): number[] {
  return messages.flatMap(message =>
    [...chatMessageText(message).matchAll(/## Step (\d+):/g)].map(match => Number(match[1]))
  )
}

const textIndex = (messages: ChatMessage[], needle: string) =>
  messages.findIndex(message => chatMessageText(message).includes(needle))

const toolRuns = (messages: ChatMessage[]) =>
  messages.flatMap(message => message.parts.flatMap(part => (part.type === 'tool-call' ? [part.toolCallId] : [])))

function expectTurnOnce(messages: ChatMessage[], reply = FINAL) {
  expect(stepRuns(messages)).toEqual(Array.from({ length: STEPS }, (_, index) => index + 1))
  expect(toolRuns(messages)).toEqual(Array.from({ length: STEPS }, (_, index) => `call_${index}`))
  expect(messages.filter(message => message.role === 'user' && chatMessageText(message).includes(PROMPT))).toHaveLength(
    1
  )
  expect(textIndex(messages, PROMPT)).toBe(0)
  if (reply === FINAL) {
    expect(textIndex(messages, NOTICE)).toBeGreaterThan(textIndex(messages, step(STEPS)))
  }

  expect(messages.filter(message => chatMessageText(message).includes(reply))).toEqual([messages.at(-1)])
}

describe('a turn longer than the newest page settling over its live bubbles', () => {
  it('draws every step once, in order, with the prompt kept', () => {
    const stored = storedTurn()
    const page = newestPage(stored)

    // The page really starts inside the turn: no prompt, steps from 32 on.
    expect(textIndex(page, PROMPT)).toBe(-1)
    expect(stepRuns(page)[0]).toBe(32)

    expectTurnOnce(graftRefreshedTailOntoBackfill(page, liveWindow()))
  })

  it.each([1, 3])('keeps narration and reasoning across missed interim frames (steps: %i)', count => {
    const live = liveWindow(receipt, 'Stale preview')
    // Missed interim frames leave narration and tool calls in the reply bubble.
    const steps = live.splice(-1 - count, count)
    const reply = live[live.length - 1]
    const reasoning = { type: 'reasoning' as const, text: 'Checking the last result' }
    reply.parts.unshift(...steps.flatMap(message => message.parts), reasoning)
    const page = newestPage(storedTurn())
    const settled = graftRefreshedTailOntoBackfill(page, live)

    for (const window of [settled, graftRefreshedTailOntoBackfill(page, settled)]) {
      expectTurnOnce(window)
      expect(textIndex(window, 'Stale preview')).toBe(-1)
      expect(window.flatMap(message => message.parts.filter(part => part.type === 'reasoning'))).toEqual([reasoning])
    }
  })

  it.each([false, true])('draws a normal finish once with a folded reply (next turn: %s)', withNext => {
    const reply = 'The build passed.'
    const stored = storedTurn().slice(0, -2)
    stored.push({ id: 182, role: 'assistant', content: reply, timestamp: at(182) } as SessionMessage)
    const normal = {
      ...receipt,
      row_ids: receipt.row_ids.slice(0, -1),
      complete: true,
      user_row_ids: [1],
      final_assistant_row_id: 182
    }
    const next = withNext ? [{ id: 183, role: 'user', content: 'continue', timestamp: at(183) } as SessionMessage] : []
    const page = newestPage([...stored, ...next])
    expect(textIndex(page, reply)).toBeGreaterThanOrEqual(0)
    expect(textIndex(page, reply)).toBe(textIndex(page, step(STEPS)))

    const live = [...liveWindow(normal, reply), ...toChatMessages(next)]
    const settled = graftRefreshedTailOntoBackfill(page, live)
    const turn = withNext ? settled.slice(0, -1) : settled
    expectTurnOnce(turn, reply)
    expect(turn.at(-1)?.persistedTurn).toEqual(normal)
  })

  it.each([50, 10])('keeps a bound steer after step %i with each tool on its own side', n => {
    const reply = 'The build passed.'
    const id = 2 * n + 2
    const steer = { id, role: 'user', content: 'please continue', timestamp: at(id) } as SessionMessage
    const stored = storedTurn()
      .slice(0, -2)
      .map((row, index) => (index < id - 1 ? row : { ...row, id: index + 2, timestamp: at(index + 2) }))
    stored.splice(id - 1, 0, steer)
    stored.push({ id: 183, role: 'assistant', content: reply, timestamp: at(183) } as SessionMessage)

    const live = liveWindow({ ...receipt, user_row_ids: [1, id] }, reply)
    // The steer seals the preceding tool before the next narration opens.
    live[n].parts.push(...live[n + 1].parts.splice(0, 1))
    live.splice(n + 1, 0, ...toChatMessages([steer]))

    const settled = graftRefreshedTailOntoBackfill(newestPage(stored), live)
    expectTurnOnce(settled, reply)
    expect(textIndex(settled, 'please continue')).toBe(n + 1)
    expect(toolRuns(settled.slice(0, n + 1))).toHaveLength(n)
  })

  it('still draws it once when a later refresh brings the next turn', () => {
    const stored = storedTurn()
    const settled = graftRefreshedTailOntoBackfill(newestPage(stored), liveWindow())

    const next: SessionMessage[] = [
      ...stored,
      { id: 184, role: 'user', content: 'continue', timestamp: at(184) } as SessionMessage,
      { id: 185, role: 'assistant', content: 'Picking it back up.', timestamp: at(185) } as SessionMessage
    ]

    const window = [...settled, ...toChatMessages(next.slice(-2))]
    const refreshed = graftRefreshedTailOntoBackfill(newestPage(next), window)

    expectTurnOnce(refreshed.slice(0, -2))
    expect(refreshed.slice(-2).map(chatMessageText)).toEqual(['continue', 'Picking it back up.'])
  })
})
