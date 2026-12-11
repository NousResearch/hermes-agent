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
function liveWindow(): ChatMessage[] {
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
      rowId: 183,
      persistedTurn: receipt,
      parts: [liveTool(STEPS - 1), { type: 'text', text: FINAL }]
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

function expectTurnOnce(messages: ChatMessage[]) {
  expect(stepRuns(messages)).toEqual(Array.from({ length: STEPS }, (_, index) => index + 1))
  expect(toolRuns(messages)).toEqual(Array.from({ length: STEPS }, (_, index) => `call_${index}`))
  expect(messages.filter(message => message.role === 'user' && chatMessageText(message).includes(PROMPT))).toHaveLength(
    1
  )
  expect(textIndex(messages, PROMPT)).toBe(0)
  expect(textIndex(messages, NOTICE)).toBeGreaterThan(textIndex(messages, step(STEPS)))
  expect(textIndex(messages, FINAL)).toBe(messages.length - 1)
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
