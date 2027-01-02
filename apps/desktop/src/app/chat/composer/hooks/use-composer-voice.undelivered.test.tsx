// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $queuedPromptsBySession, getQueuedPrompts } from '@/store/composer-queue'

import type { ChatBarProps } from '../types'

import type { LiveAdmission, LiveUndelivered } from './live-voice-admissions'
import { useComposerQueue } from './use-composer-queue'
import { useComposerVoice } from './use-composer-voice'

// #180982: a request spoken in a live call while the connection is down was lost. It stays in its chat, and only
// the user's Send sends it.

interface LiveProps {
  onSteer: (text: string) => Promise<boolean>
  onSubmit: (text: string, voiceContext: string) => Promise<LiveAdmission | LiveUndelivered>
}

const live = vi.hoisted(() => ({ props: null as unknown }))

vi.mock('./use-mic-recorder', () => ({
  useMicRecorder: () => ({ handle: { cancel: vi.fn(), start: vi.fn(), stop: vi.fn() }, recording: false })
}))
vi.mock('./use-voice-conversation', () => ({ useVoiceConversation: () => ({ end: vi.fn(), status: 'idle' }) }))
vi.mock('./use-voice-live-conversation', () => ({
  useVoiceLiveConversation: (props: unknown) => {
    live.props = props

    return { cancelPending: vi.fn(), end: vi.fn(), status: 'idle' }
  }
}))

const wrapper = ({ children }: { children: ReactNode }) => (
  <I18nProvider configClient={null} initialLocale="en">
    {children}
  </I18nProvider>
)

const reset = () => {
  cleanup()
  window.localStorage.clear()
  $queuedPromptsBySession.set({})
}

beforeEach(reset)
afterEach(reset)

function voiceIn(chat: string, onSubmit: ChatBarProps['onSubmit'], onSteer?: ChatBarProps['onSteer']) {
  const hook = renderHook(
    ({ sessionKey }: { sessionKey: string }) =>
      useComposerVoice({
        busy: false,
        clearDraft: vi.fn(),
        disabled: false,
        focusInput: vi.fn(),
        insertText: vi.fn(),
        onSteer,
        onSubmit,
        onTranscribeAudio: vi.fn(),
        sessionId: sessionKey,
        sessionKey,
        target: 'main'
      }),
    { initialProps: { sessionKey: chat }, wrapper }
  )

  return { hook, props: () => live.props as LiveProps }
}

const held = (chat: string) => getQueuedPrompts(chat).map(entry => [entry.text, entry.undelivered])

it.each([
  ['it never left', 'not_sent'],
  ['its reply was lost', 'unconfirmed'],
  ['the send threw', 'not_sent']
] as const)('a spoken request stays in its chat when %s, whatever chat is on screen by then', async (how, state) => {
  const sending = Promise.withResolvers<void>()

  const { hook, props } = voiceIn('chat-a', async (_text, options) => {
    await sending.promise

    if (how === 'the send threw') {
      throw new Error('boom')
    }

    if (how === 'its reply was lost') {
      options?.onDeliveryUnknown?.()
    }

    return false
  })

  const sent = props().onSubmit('book a table', '')
  hook.rerender({ sessionKey: 'chat-b' })
  await act(async () => sending.resolve())
  const result = await sent
  expect(result && 'undelivered' in result).toBe(true)
  expect(held('chat-a')).toEqual([['book a table', state]])

  // A second request, in the other chat, moves nothing.
  await act(async () => void (await props().onSubmit('call mum', '')))
  expect(held('chat-a')).toEqual([['book a table', state]])
  expect(held('chat-b').map(([text]) => text)).toEqual(['call mum'])
})

it('only Send sends a held request: once, to its chat, under the id it first went out with', async () => {
  const ids: unknown[] = []
  let online = false

  const onSubmit = vi.fn<ChatBarProps['onSubmit']>(async (_text, options) => {
    ids.push(options?.submission_id)

    if (!online) {
      options?.onDeliveryUnknown?.()
    }

    return online
  })

  const { props } = voiceIn('chat-a', onSubmit)
  await act(async () => void (await props().onSubmit('book a table', '')))

  const onCancel = vi.fn()

  const queue = renderHook(
    ({ busy }: { busy: boolean }) =>
      useComposerQueue({
        activeQueueSessionKey: 'chat-a',
        attachments: [],
        busy,
        clearDraft: vi.fn(),
        draftRef: { current: '' },
        focusInput: vi.fn(),
        loadIntoComposer: vi.fn(),
        onCancel,
        onSteer: vi.fn(async () => true),
        onSubmit,
        queueEditRef: { current: null },
        queueSessionKey: 'chat-a',
        sessionId: 'runtime-a'
      }),
    { initialProps: { busy: true }, wrapper }
  )

  const row = getQueuedPrompts('chat-a')[0]!

  // The connection is back and the chat goes idle, then an empty Enter: still nothing goes.
  online = true
  await act(async () => queue.rerender({ busy: false }))
  await act(async () => void (await queue.result.current.drainNextQueued()))
  expect(onSubmit).toHaveBeenCalledTimes(1)

  // A Send that fails too keeps the words; one that arrives takes them off. Neither stops the running turn.
  await act(async () => queue.rerender({ busy: true }))
  online = false
  await act(async () => void (await queue.result.current.deliverQueuedNow(row.id)))
  expect(held('chat-a')).toEqual([['book a table', 'unconfirmed']])
  online = true
  await act(async () => void (await queue.result.current.deliverQueuedNow(row.id)))
  expect(held('chat-a')).toEqual([])
  expect(ids).toEqual([row.id, row.id, row.id])
  expect(onSubmit).toHaveBeenLastCalledWith('book a table', expect.objectContaining({ storedSessionId: 'chat-a' }))
  expect(onCancel).not.toHaveBeenCalled()
})
