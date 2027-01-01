import { act, cleanup, renderHook } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { bindReceiptUserRows } from '@/app/session/hooks/use-message-stream/receipt-user-rows'
import { applyReloadOptimistic, planReload } from '@/app/session/hooks/use-prompt-actions/rewind'
import { preserveLocalPendingTurnMessages } from '@/app/session/hooks/use-session-actions/utils'
import type { ClientSessionState } from '@/app/types'
import { assistantTextPart, type ChatMessage, toChatMessages } from '@/lib/chat-messages'
import { clearSpokenRepliesForTests } from '@/lib/spoken-reply'
import { playSpeechText } from '@/lib/voice-playback'
import { setVoicePlaybackState } from '@/store/voice-playback'
import { $autoSpeakReplies } from '@/store/voice-prefs'
import type { SessionMessage } from '@/types/hermes'

import { createAmbientClaimArbiter } from '../../../../../electron/event-dedupe'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'

import { voiceReplyReaders } from './live-voice-admissions'
import { clearOwnedSpeechTurnsForTests, useAutoSpeakReplies } from './use-auto-speak-replies'

vi.mock('@/lib/voice-playback', () => ({ playSpeechText: vi.fn() }))

const idle = { audioElement: null, messageId: null, sequence: 0, source: null, status: 'idle' as const }
const speaking = { ...idle, source: 'read-aloud' as const, status: 'speaking' as const }
const now = () => Date.now() / 1000

let $messages = atom<ChatMessage[]>([])

const show = (messages: ChatMessage[]) =>
  act(async () => {
    $messages.set(messages)
  })

const spoken = () => vi.mocked(playSpeechText).mock.calls.map(([text]) => text)

/** One renderer on the chat: its own rows and its own memory of what it spoke. */
const openWindow = () => {
  cleanup()
  clearSpokenRepliesForTests()
  clearOwnedSpeechTurnsForTests()
  $messages = atom<ChatMessage[]>([])

  const { consumePendingResponse, pendingResponse } = voiceReplyReaders(
    () => $messages.get(),
    's',
    () => false
  )

  renderHook(
    () =>
      useAutoSpeakReplies({
        conversationActive: false,
        failureLabel: 'failed',
        markSpoken: consumePendingResponse,
        pendingReply: pendingResponse,
        sessionId: 's'
      }),
    {
      wrapper: ({ children }) => (
        <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, $messages }}>{children}</ComposerScopeProvider>
      )
    }
  )
}

beforeEach(() => {
  // The claims every window of the app shares.
  const owns = createAmbientClaimArbiter()
  const claimAmbientCue = async (key: string) => owns(key)
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { claimAmbientCue } })
  vi.mocked(playSpeechText).mockResolvedValue(true)
  $autoSpeakReplies.set(true)
  openWindow()
})

afterEach(() => {
  cleanup()
  Reflect.deleteProperty(window, 'hermesDesktop')
  clearSpokenRepliesForTests()
  clearOwnedSpeechTurnsForTests()
  $autoSpeakReplies.set(false)
  setVoicePlaybackState({ ...idle })
  vi.clearAllMocks()
})

const storedTurn = (id: number, send: string, answer: string, at: number): SessionMessage[] => [
  { id, role: 'user', content: send, timestamp: at - 1, display_metadata: JSON.stringify({ submission_id: send }) },
  { id: id + 1, role: 'assistant', content: answer, message_uid: `reply-${send}`, timestamp: at }
]

// #171909: the restored chat's rows land after the view armed.
it('never reads what a chat first loads, and reads the next reply once', async () => {
  const stored = toChatMessages(storedTurn(1, 'first', 'Old answer.', now() - 600))

  await show(stored)
  expect(spoken()).toEqual([])

  await show([
    ...stored,
    { id: 'user-second', parts: [assistantTextPart('second')], role: 'user', submissionId: 'second' },
    { id: 'assistant-stream-2', parts: [assistantTextPart('New answer.', now())], role: 'assistant' }
  ])
  await show([...stored, ...toChatMessages(storedTurn(3, 'second', 'New answer.', now()))])
  expect(spoken()).toEqual(['New answer.'])
})

// The stream dropped after the send, so the reply arrives only with the stored transcript. The
// remote computer's clock says nothing about whether it is new.
it.each([5, 180])('reads a reply recovered after a reconnect to a computer %i s behind', async behind => {
  const old = storedTurn(1, 'first', 'Old answer.', now() - 600)
  await show(toChatMessages(old))
  await show([
    ...toChatMessages(old),
    { id: 'user-second', parts: [assistantTextPart('second')], role: 'user', submissionId: 'second' }
  ])
  await show(toChatMessages([...old, ...storedTurn(3, 'second', 'New answer.', now() + 2 - behind)]))
  expect(spoken()).toEqual(['New answer.'])
})

it('reads a regenerated answer once across the refresh that stores it', async () => {
  const messages = toChatMessages(storedTurn(1, 'original', 'Old answer.', now() - 600))
  await show(messages)
  const plan = planReload(messages, messages[1].id)!
  const optimistic = applyReloadOptimistic({ messages } as ClientSessionState, plan).messages
  await show(optimistic)

  // The resend carries a submission of its own, the prompt on screen still the original's.
  const receipt = {
    complete: true,
    final_assistant_row_id: 4,
    row_ids: [3, 4],
    submission_id: 'resent',
    user_row_id: 3,
    user_row_ids: [3]
  }

  const reply: ChatMessage = {
    branchGroupId: plan.branchGroupId,
    durableComplete: true,
    id: 'assistant-stream-1',
    parts: [{ ...assistantTextPart('Replacement.', now()), sourceRowId: 4 }],
    persistedTurn: receipt,
    role: 'assistant',
    rowId: 4
  }

  const live = bindReceiptUserRows([...optimistic, reply], receipt)
  await show(live)
  const [prompt, answer] = storedTurn(3, 'resent', 'Replacement.', now())
  const stored = toChatMessages([{ ...prompt, content: 'original' }, answer])
  await show(preserveLocalPendingTurnMessages(stored, live))
  expect(spoken()).toEqual(['Replacement.'])
})

it('reads a reply in one of two windows when an older gateway does not echo submissions', async () => {
  const old = toChatMessages(storedTurn(1, 'first', 'Old answer.', now() - 600))
  await show(old)
  await show([
    ...old,
    { id: 'user-second', parts: [assistantTextPart('second')], role: 'user', submissionId: 'second' },
    { id: 'assistant-stream-1', parts: [assistantTextPart('New answer.', now())], role: 'assistant' }
  ])

  // The other window learns of the turn from the stored transcript.
  openWindow()
  await show(old)
  const [prompt, answer] = storedTurn(3, 'second', 'New answer.', now())
  await show([...old, ...toChatMessages([{ ...prompt, display_metadata: undefined }, answer])])
  expect(spoken()).toEqual(['New answer.'])
})

// #169335: the chat refreshes while a tool turn's progress line still plays, folding the finished
// answer into the bubble that was just spoken.
it('reads the answer, and only the answer, when a refresh folds it into the spoken progress line', async () => {
  const user: ChatMessage = { id: 'user-send', parts: [assistantTextPart('send')], role: 'user', submissionId: 'send' }

  vi.mocked(playSpeechText).mockImplementation(async () => {
    setVoicePlaybackState({ ...speaking })

    return true
  })
  await show([user])
  await show([
    user,
    { id: 'assistant-stream-1', interim: true, parts: [assistantTextPart('Checking.')], role: 'assistant' }
  ])

  const [prompt, answer] = storedTurn(1, 'send', 'All green.', now() + 1)

  const progress: SessionMessage = {
    id: 2,
    role: 'assistant',
    content: 'Checking.',
    message_uid: 'progress',
    timestamp: now(),
    tool_calls: [{ id: 'tc', function: { name: 'terminal', arguments: '{}' } }]
  }

  await show(
    toChatMessages([prompt, progress, { id: 3, role: 'tool', content: 'ok', tool_call_id: 'tc' }, { ...answer, id: 4 }])
  )
  await act(async () => setVoicePlaybackState({ ...idle }))
  await act(async () => setVoicePlaybackState({ ...idle }))
  expect(spoken()).toEqual(['Checking.', 'All green.'])
})
