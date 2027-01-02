import { expect, it } from 'vitest'

import { graftRefreshedTailOntoBackfill } from '@/app/chat/transcript-backfill'
import { extendRefreshPageToOverlap } from '@/app/chat/transcript-backfill-overlap'
import { sealAcceptedCorrection } from '@/app/session/hooks/use-prompt-actions/rewind'
import { type ChatMessage, toChatMessages, upsertToolPart } from '@/lib/chat-messages'
import { isRedeliveredToolEvent, toolEventOwnerMessageId } from '@/lib/chat-messages/tool-parts'
import type { SessionMessage } from '@/types/hermes'

import { chatPartsEquivalent } from './message-equivalence'
import { reconcileAuthoritativeChatMessages } from './resume-reconcile'
import { withoutStoredLiveSteps } from './stored-live-steps'
import { overlayConcurrentMessageChanges } from './utils'

const prompt: SessionMessage = { id: 1, role: 'user', content: 'check the build', timestamp: 1 }

// Saved rows: an assistant step that makes one call, and that call's result.
const step = (id: number, callId: string, command: string): SessionMessage => ({
  id,
  role: 'assistant',
  content: '',
  timestamp: id,
  tool_calls: [{ id: callId, type: 'function', function: { name: 'terminal', arguments: JSON.stringify({ command }) } }]
})

const saved = (id: number, callId: string): SessionMessage => ({
  id,
  role: 'tool',
  content: 'lint ok',
  tool_call_id: callId,
  timestamp: id
})

// Live events, applied to the running reply.
const call = (tool_id: string, command: string) => ({ tool_id, name: 'terminal', args: { command } })

const start = (parts: ChatMessage['parts'], id: string, command: string) =>
  upsertToolPart(parts, call(id, command), 'running')

const finish = (parts: ChatMessage['parts'], id: string, command: string) =>
  upsertToolPart(parts, { ...call(id, command), result: 'ok' }, 'complete')

const reply = (parts: ChatMessage['parts']): ChatMessage => ({
  id: 'assistant-stream-1',
  role: 'assistant',
  pending: true,
  parts
})

// Switch back. `cached` is the chat as it was left, `rows` the newest saved page, `older` the rows before
// it, `current` the chat after tool.complete arrived while the page was being read.
async function switchBack(cached: ChatMessage[], current: ChatMessage[], rows: SessionMessage[], older = [prompt]) {
  const tail = await extendRefreshPageToOverlap(toChatMessages(rows), cached, async () => toChatMessages(older))
  const page = graftRefreshedTailOntoBackfill(tail, cached)
  const activation = { session_id: 'rt-1', messages: [], message_count: 0, running: true } as never
  const merged = reconcileAuthoritativeChatMessages(page, cached, activation)

  return overlayConcurrentMessageChanges(merged, cached, current)
}

// In every case `make test` finished during the read, so its result must still show.
const expectResult = (shown: ChatMessage[]) => {
  const calls = shown.flatMap(message => message.parts).filter(part => part.type === 'tool-call')

  expect(calls.filter(part => part.args?.command === 'make test').map(part => part.result)).toEqual(['ok'])
  expect(calls.filter(part => part.args?.command === 'make lint').map(part => part.result)).toEqual(
    calls.some(part => part.args?.command === 'make lint') ? ['lint ok'] : []
  )
}

it.each([
  ['interrupt', false],
  ['steer', true]
])('A. a correction sits below the running reply (%s)', async (_mode, keepRunningTools) => {
  const correction: ChatMessage = { id: 'user-2', role: 'user', parts: [{ type: 'text', text: 'also the docs' }] }
  const running = reply(start([], 't1', 'make test'))
  const messages = [...toChatMessages([prompt]), running, correction]
  const state = { interimBoundaryPending: false, streamId: running.id, messages }
  const cached = sealAcceptedCorrection(state, correction.id, { keepRunningTools }).messages
  const current = cached.map(m => (m.id === running.id ? { ...m, parts: finish(m.parts, 't1', 'make test') } : m))

  expectResult(await switchBack(cached, current, [prompt, step(2, 't1', 'make test')]))
})

it('B. a long first turn: the prompt is no longer on the newest page', async () => {
  // Sent from this window, so the prompt has no saved row id yet. The page starts after it.
  const sent: ChatMessage = { id: 'user-send-1', role: 'user', parts: [{ type: 'text', text: 'check the build' }] }
  const running = reply(start(finish(start([], 't1', 'make lint'), 't1', 'make lint'), 't2', 'make test'))
  const done = reply(finish(running.parts, 't2', 'make test'))
  const rows = [step(2, 't1', 'make lint'), saved(3, 't1'), step(4, 't2', 'make test')]

  const storedPrompt = { ...prompt, display_metadata: JSON.stringify({ submission_id: 'send-1' }) }
  expectResult(await switchBack([sent, running], [sent, done], rows, [storedPrompt]))

  // An older backend with no matching send or row cannot prove these are the same calls.
  const ambiguous = await switchBack([sent, running], [sent, done], rows)
  const testResults = ambiguous.flatMap(message => message.parts)
    .flatMap(part => part.type === 'tool-call' && part.args?.command === 'make test' ? [part.result] : [])
  expect(testResults).toEqual([undefined, 'ok'])
})

it.each([
  ['starts and ends while the page is read', false],
  ['was already running and ends then', true]
])('C. one call id used twice in a turn: the second call %s', async (_case, onPage) => {
  const first = finish(start([], 'call_0', 'make lint'), 'call_0', 'make lint')
  const running = reply(start(first, 'call_0', 'make test'))
  const done = reply(finish(running.parts, 'call_0', 'make test'))
  const asked = toChatMessages([prompt])
  const rows = [prompt, step(2, 'call_0', 'make lint'), saved(3, 'call_0')]
  // A call's row is saved before tool.start, so only a call that was already running is on the page.
  const cached = [...asked, onPage ? running : reply(first)]
  const page = onPage ? [...rows, step(4, 'call_0', 'make test')] : rows

  expectResult(await switchBack(cached, [...asked, done], page))
})

it('never gives a newer turn’s live result to an older incomplete call with identical prompt, id and args', () => {
  const old = toChatMessages([prompt, step(2, 'call_0', 'make test')])
  const newer = toChatMessages([{ ...prompt, id: 3, timestamp: 3 }])
  const live = reply(finish(start([], 'call_0', 'make test'), 'call_0', 'make test'))
  const previous = [old[0], ...newer, live]

  const shown = withoutStoredLiveSteps([...old, ...newer, live], previous)

  expect(shown[1].parts.find(part => part.type === 'tool-call')?.result).toBeUndefined()
  expect(shown.at(-1)).toBe(live)
})

it('keeps the full live result when the same stored call only has a preview', () => {
  const page = toChatMessages([
    prompt,
    step(2, 't1', 'make test'),
    { ...saved(3, 't1'), content: 'preview', content_truncated: true, content_bytes: 4096, content_chars: 4096 }
  ])
  const live = reply(finish(start([], 't1', 'make test'), 't1', 'make test'))

  const shown = withoutStoredLiveSteps([...page, live], [page[0], live])

  expect(shown).toHaveLength(page.length)
  const result = shown[1].parts.find(part => part.type === 'tool-call')
  expect(result?.result).toBe('ok')
  expect(result?.resultTruncated).toBeUndefined()
  expect(result?.resultRowId).toBeUndefined()
  expect(result?.storedResultRowId).toBe(3)
  const refreshed = withoutStoredLiveSteps(page, shown)
  expect(refreshed[1].parts.find(part => part.type === 'tool-call')?.result).toBe('ok')
})

it('does not drop a result added to the same live part since the previous snapshot', () => {
  const page = toChatMessages([prompt, step(2, 't1', 'make test')])
  const before = reply(start([], 't1', 'make test'))
  const after = reply(finish(before.parts, 't1', 'make test'))
  const shown = withoutStoredLiveSteps([...page, after], [page[0], before])

  expect(shown.flatMap(message => message.parts.flatMap(part => (part.type === 'tool-call' ? [part.result] : []))))
    .toEqual(['ok'])
})

it('matches reused ids across live bubbles when the earlier occurrence has a saved source', () => {
  const page = toChatMessages([prompt, step(2, 't1', 'make test'), saved(3, 't1'), step(4, 't1', 'make test')])
  const first = { ...reply(page[1].parts.slice(0, 1)), interim: true }
  const second = { ...reply(start([], 't1', 'make test')), id: 'assistant-stream-2' }
  const complete = { ...second, parts: finish(second.parts, 't1', 'make test') }

  const results = withoutStoredLiveSteps([...page, first, complete], [page[0], first, complete]).flatMap(message =>
    message.parts.flatMap(part => (part.type === 'tool-call' ? [part.result] : []))
  )
  expect(results).toEqual(['lint ok', 'ok'])
})

it('does not replace a different call when the live tail omits an earlier occurrence of the same id', () => {
  const page = toChatMessages([prompt, step(2, 't1', 'make lint'), step(4, 't1', 'make test')])
  const live = reply(finish(start([], 't1', 'make test'), 't1', 'make test'))
  const shown = withoutStoredLiveSteps([...page, live], [page[0], live])
  const calls = shown.flatMap(message => message.parts).filter(part => part.type === 'tool-call')

  expect(calls.find(part => part.args?.command === 'make lint')?.result).toBeUndefined()
  expect(calls.find(part => part.args?.command === 'make test' && part.result === 'ok')).toBeDefined()
})

it('keeps an ambiguous result live when two stored calls have the same id and arguments', () => {
  const page = toChatMessages([prompt, step(2, 't1', 'make test'), step(4, 't1', 'make test')])
  const live = reply(finish(start([], 't1', 'make test'), 't1', 'make test'))
  const shown = withoutStoredLiveSteps([...page, live], [page[0], live])
  const results = shown.flatMap(message => message.parts.flatMap(part => part.type === 'tool-call' ? [part.result] : []))

  expect(results).toEqual([undefined, undefined, 'ok'])
})

it('keeps a later result separate when the page only has an older occurrence of the same call', () => {
  const older = { ...step(2, 't1', 'make test'), tool_call_uids: JSON.stringify({ t1: 'first-call' }) }
  const later = { ...step(4, 't1', 'make test'), tool_call_uids: JSON.stringify({ t1: 'second-call' }) }
  const completion = { ...call('t1', 'make test'), tool_call_uid: 'second-call', result: 'ok' }
  const stale = toChatMessages([prompt, older])
  expect(toolEventOwnerMessageId(stale, completion, 'complete', true)).toBeNull()
  const completedFirst = [...stale, reply(upsertToolPart([], { ...completion, tool_call_uid: 'first-call' }, 'complete'))]
  expect(isRedeliveredToolEvent(completedFirst, completion, 'complete')).toBe(false)
  expect(isRedeliveredToolEvent(completedFirst, { ...completion, tool_call_uid: 'first-call' }, 'complete')).toBe(true)

  const live = reply(upsertToolPart([], completion, 'complete'))
  const shown = withoutStoredLiveSteps([...stale, live], [stale[0], live])

  expect(shown[1].parts.find(part => part.type === 'tool-call')?.result).toBeUndefined()
  expect(shown.at(-1)).toBe(live)

  const refreshed = toChatMessages([prompt, older, later])
  const reconciled = withoutStoredLiveSteps([...refreshed, live], [refreshed[0], live])
  expect(reconciled.flatMap(message => message.parts.flatMap(part => part.type === 'tool-call' ? [part.result] : [])))
    .toEqual([undefined, 'ok'])
})

it('hydrates a stored result onto the call with the same occurrence UID', () => {
  const args = 'make test'
  const first = { ...step(2, 't1', args), tool_call_uids: JSON.stringify({ t1: 'first-call' }) }
  const second = { ...step(4, 't1', args), tool_call_uids: JSON.stringify({ t1: 'second-call' }) }
  const result = { ...saved(5, 't1'), tool_call_uid: 'second-call' }
  const calls = toChatMessages([prompt, first, second, result]).flatMap(message => message.parts)
    .filter(part => part.type === 'tool-call')

  expect(calls.map(part => [part.toolCallUid, part.result])).toEqual([
    ['first-call', undefined], ['second-call', 'lint ok']
  ])
})

it('repaints a full tool result that replaces a preview at the same timestamp', () => {
  const preview = {
    type: 'tool-call' as const,
    toolCallId: 'tc-1',
    toolName: 'read_file',
    args: {} as never,
    argsText: '{}',
    completedAt: 11,
    result: 'preview',
    resultTruncated: true,
    resultRowId: 3
  }
  const full = { ...preview, result: 'full result', resultTruncated: undefined, resultRowId: undefined }

  expect(chatPartsEquivalent(preview, full)).toBe(false)
})

it('uses a tool’s durable source occurrence when a page omits both prompts', () => {
  const page = toChatMessages([step(2, 't1', 'make test'), step(4, 't1', 'make test')])
  const parts = finish(start([], 't1', 'make test'), 't1', 'make test')
  const live = reply(parts.map(part => ({ ...part, sourceRowId: 4 })))
  const shown = withoutStoredLiveSteps([...page, live], [live])

  expect(shown.flatMap(message => message.parts.flatMap(part => (part.type === 'tool-call' ? [part.result] : []))))
    .toEqual([undefined, 'ok'])
})
