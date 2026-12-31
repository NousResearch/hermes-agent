import { act, cleanup, renderHook } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { bindReceiptUserRows } from '@/app/session/hooks/use-message-stream/receipt-user-rows'
import { applyReloadOptimistic, planReload } from '@/app/session/hooks/use-prompt-actions/rewind'
import { preserveLocalPendingTurnMessages } from '@/app/session/hooks/use-session-actions/utils'
import type { ClientSessionState } from '@/app/types'
import { assistantTextPart, type ChatMessage, toChatMessages } from '@/lib/chat-messages'
import { clearHeldTurnForTests } from '@/lib/speech-delivery/sink'
import type * as VoicePlayback from '@/lib/voice-playback'
import { setReadAloudUnheard } from '@/store/read-aloud-unheard'
import { $autoSpeakReplies } from '@/store/voice-prefs'
import type { SessionMessage } from '@/types/hermes'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'

import { useAutoSpeakReplies } from './use-auto-speak-replies'

const CLIP_MS = 1_000
const playback = vi.hoisted(() => ({ calls: [] as string[] }))

vi.mock('@/lib/voice-playback', async importOriginal => ({
  ...(await importOriginal<typeof VoicePlayback>()),
  playSpeechText: vi.fn(async (text: string) => {
    playback.calls.push(text)
    await new Promise(resolve => setTimeout(resolve, CLIP_MS))

    return true
  }),
  prefetchSpeechSpan: vi.fn()
}))

let $messages = atom<ChatMessage[]>([])
const now = () => Date.now() / 1000
const wait = (ms: number) => act(async () => void (await vi.advanceTimersByTimeAsync(ms)))
const spoken = () => playback.calls.map(text => text.trim())

const show = async (messages: ChatMessage[], settleMs = 10_000) => {
  act(() => $messages.set(messages))
  await wait(settleMs)
}

// Each test has its own session and its own words: the in-memory ledger is shared, as it is in one app run.
const openWindow = (sessionId: string, messages: ChatMessage[] = []) => {
  cleanup()
  $messages = atom<ChatMessage[]>(messages)
  const scope = { ...MAIN_COMPOSER_SCOPE, $messages }

  renderHook(() => useAutoSpeakReplies({ conversationActive: false, sessionId }), {
    wrapper: ({ children }: { children: ReactNode }) => (
      <ComposerScopeProvider value={scope}>{children}</ComposerScopeProvider>
    )
  })
}

beforeEach(() => {
  vi.useFakeTimers()
  $autoSpeakReplies.set(true)
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  clearHeldTurnForTests()
  $autoSpeakReplies.set(false)
  setReadAloudUnheard(false)
  playback.calls.length = 0
})

const storedTurn = (id: number, send: string, answer: string, at: number): SessionMessage[] => [
  { id, role: 'user', content: send, timestamp: at - 1, display_metadata: JSON.stringify({ submission_id: send }) },
  { id: id + 1, role: 'assistant', content: answer, message_uid: `reply-${send}`, timestamp: at }
]

const prompt = (send: string): ChatMessage => ({
  id: `user-${send}`,
  parts: [assistantTextPart(send)],
  role: 'user',
  submissionId: send
})

// #171909: the restored chat's rows land after the view armed.
it('never reads what a chat first loads, and reads the next reply once', async () => {
  openWindow('launch')
  const stored = toChatMessages(storedTurn(101, 'a1', 'The harbour wall was painted white last spring.', now() - 600))

  await show(stored)
  expect(spoken()).toEqual([])

  const answer = 'Seven lanterns hang above the narrow bakery door.'
  await show([...stored, prompt('a2'), { id: 'assistant-stream-2', parts: [assistantTextPart(answer, now())], role: 'assistant' }])
  await show([...stored, ...toChatMessages(storedTurn(103, 'a2', answer, now()))])
  expect(spoken()).toEqual([answer])
})

// The stream dropped after the send, so the reply arrives only with the stored transcript. The
// remote computer's clock says nothing about whether it is new.
it.each([
  [5, 'Copper kettles whistle in the old station cafe.'],
  [180, 'A grey heron waits beside the frozen mill pond.']
])('reads a reply recovered after a reconnect to a computer %i s behind', async (behind, answer) => {
  openWindow(`reconnect-${behind}`)
  const old = storedTurn(200 + behind, `b1-${behind}`, `Old answer number ${behind} about garden fences.`, now() - 600)
  await show(toChatMessages(old))
  playback.calls.length = 0
  await show([...toChatMessages(old), prompt(`b2-${behind}`)])
  await show(toChatMessages([...old, ...storedTurn(202 + behind, `b2-${behind}`, answer, now() + 2 - behind)]))
  expect(spoken()).toEqual([answer])
})

it('reads a regenerated answer once across the refresh that stores it', async () => {
  openWindow('regenerate')
  const answer = 'Violet ink dries slowly on handmade paper.'
  const messages = toChatMessages(storedTurn(501, 'original', 'Rusty hinges squeal behind the greenhouse.', now() - 600))
  await show(messages)
  playback.calls.length = 0
  const plan = planReload(messages, messages[1].id)!
  const optimistic = applyReloadOptimistic({ messages } as ClientSessionState, plan).messages
  await show(optimistic)

  // The resend carries a submission of its own, the prompt on screen still the original's.
  const receipt = {
    complete: true,
    final_assistant_row_id: 504,
    row_ids: [503, 504],
    submission_id: 'resent',
    user_row_id: 503,
    user_row_ids: [503]
  }

  const reply: ChatMessage = {
    branchGroupId: plan.branchGroupId,
    durableComplete: true,
    id: 'assistant-stream-1',
    parts: [{ ...assistantTextPart(answer, now()), sourceRowId: 504 }],
    persistedTurn: receipt,
    role: 'assistant',
    rowId: 504
  }

  const live = bindReceiptUserRows([...optimistic, reply], receipt)
  await show(live)
  const [user, stored] = storedTurn(503, 'resent', answer, now())
  await show(preserveLocalPendingTurnMessages(toChatMessages([{ ...user, content: 'original' }, stored]), live))
  expect(spoken()).toEqual([answer])
})

it('reads a reply in one of two windows when an older gateway does not echo submissions', async () => {
  openWindow('two-windows')
  const answer = 'Nine wooden boats rest upside down on the shingle.'
  const old = toChatMessages(storedTurn(601, 'd1', 'The clock tower stopped at a quarter past four.', now() - 600))
  await show(old)
  playback.calls.length = 0
  await show([...old, prompt('d2'), { id: 'assistant-stream-1', parts: [assistantTextPart(answer, now())], role: 'assistant' }])

  // The other window learns of the turn from the stored transcript.
  openWindow('two-windows')
  await show(old)
  const [user, stored] = storedTurn(603, 'd2', answer, now())
  await show([...old, ...toChatMessages([{ ...user, display_metadata: undefined }, stored])])
  expect(spoken()).toEqual([answer])
})

// #169335: the chat refreshes while a tool turn's progress line still plays, folding the finished
// answer into the bubble that was just spoken.
it('reads the answer, and only the answer, when a refresh folds it into the spoken progress line', async () => {
  openWindow('folded')
  const progress = 'Checking the orchard records now.'
  const answer = 'Every apple tree was pruned before the first frost.'
  await show([prompt('e1')])
  await show(
    [prompt('e1'), { id: 'assistant-stream-1', interim: true, parts: [assistantTextPart(progress)], role: 'assistant' }],
    CLIP_MS / 2
  )
  expect(spoken()).toEqual([progress])

  const [user, stored] = storedTurn(701, 'e1', answer, now() + 1)

  const step: SessionMessage = {
    id: 702,
    role: 'assistant',
    content: progress,
    message_uid: 'progress',
    timestamp: now(),
    tool_calls: [{ id: 'tc', function: { name: 'terminal', arguments: '{}' } }]
  }

  await show(
    toChatMessages([user, step, { id: 703, role: 'tool', content: 'ok', tool_call_id: 'tc' }, { ...stored, id: 704 }])
  )
  expect(spoken()).toEqual([progress, answer])
})

it('reads the newest unheard reply of a chat it opens once that is switched on', async () => {
  setReadAloudUnheard(true)
  openWindow('catch-up')
  const answer = 'Blue tiles line the staircase of the swimming baths.'

  await show(toChatMessages(storedTurn(801, 'f1', answer, now() - 600)))
  expect(spoken()).toEqual([answer])
})

it('leaves the reply on screen alone when read-aloud is switched on', async () => {
  $autoSpeakReplies.set(false)
  openWindow('switched-on')
  await show([prompt('h1')])
  await show(toChatMessages(storedTurn(951, 'h1', 'Owls nest in the rafters of the disused tannery.', now())))
  act(() => $autoSpeakReplies.set(true))
  await wait(10_000)
  expect(spoken()).toEqual([])
})
