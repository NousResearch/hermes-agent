// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { stashSessionDraft, takeSessionDraft } from '@/store/composer'

import { useComposerVoice } from './use-composer-voice'

interface Notice {
  action?: { label: string; onClick: () => void }
  message?: string
  persistent?: boolean
  secondaryAction?: { label: string; onClick: () => void }
}

const rig = vi.hoisted(() => ({ notices: [] as Notice[], partial: null as ((text: string) => void) | null }))
const handle = vi.hoisted(() => ({ cancel: vi.fn(), recording: false, start: vi.fn(), stop: vi.fn() }))

vi.mock('./use-mic-recorder', () => ({ useMicRecorder: () => ({ handle, recording: handle.recording }) }))
vi.mock('./use-voice-conversation', () => ({ useVoiceConversation: () => ({ end: vi.fn(), status: 'idle' }) }))
vi.mock('./use-voice-live-conversation', () => ({
  useVoiceLiveConversation: () => ({ cancelPending: vi.fn(), end: vi.fn(), status: 'idle' })
}))
vi.mock('@/lib/stt-lease', () => ({ VOICE_INPUT_LEASE: 'voice', syncSttLease: vi.fn(async () => undefined) }))

// The host's re-transcribe preview shows words while the take runs; the recorded clip is the text.
vi.mock('@/lib/voice-client-direct', async original => ({
  ...(await original<object>()),
  fetchVoiceClientConfigFor: vi.fn(async () => ({ stt: { preview: true, streaming: false } }))
}))
vi.mock('@/lib/stt-gate', () => ({ readOwnerSttGate: vi.fn(async () => 'on') }))
vi.mock('@/lib/voice-stream', () => ({
  openDictationStream: async (_owner: unknown, _rate: number, onPartial: (text: string) => void) => {
    rig.partial = onPartial

    return { cancel: () => undefined, preview: true, pushAudio: () => undefined, stop: async () => '' }
  }
}))
vi.mock('@/store/notifications', async original => ({
  ...(await original<object>()),
  notify: (notice: Notice) => void rig.notices.push(notice),
  notifyError: (_error: unknown, message: string, options: Notice = {}) =>
    void rig.notices.push({ message, ...options })
}))

function wrapper({ children }: { children: ReactNode }) {
  return (
    <I18nProvider configClient={null} initialLocale="en">
      {children}
    </I18nProvider>
  )
}

afterEach(() => {
  cleanup()
  handle.recording = false
  rig.notices = []
  rig.partial = null
  vi.clearAllMocks()
})

it.each(['opening', 'double off'])('Talk waits for the dictation mic and draft during %s', async phase => {
  const opening = Promise.withResolvers<void>()
  const stopping = Promise.withResolvers<{ audio: Blob }>()
  const transcript = Promise.withResolvers<string>()
  handle.start.mockImplementationOnce(async () => {
    await opening.promise
    handle.recording = true
  })
  handle.stop.mockReturnValueOnce(stopping.promise)
  const insertText = vi.fn()
  const { result } = renderHook(
    () =>
      useComposerVoice({
        busy: false,
        clearDraft: vi.fn(),
        disabled: false,
        focusInput: vi.fn(),
        insertText,
        onSubmit: vi.fn(async () => true),
        onTranscribeAudio: () => transcript.promise,
        sessionId: 'a',
        sessionKey: 'a',
        target: 'main'
      }),
    { wrapper }
  )

  act(() => result.current.dictate())
  if (phase === 'double off') {
    await act(async () => opening.resolve())
    expect(result.current.voiceStatus).toBe('recording')
    await act(async () => result.current.dictate())
    await act(async () => result.current.dictate())
  }

  await act(async () => result.current.startConversation())
  expect(result.current.voiceConversationActive).toBe(false)
  if (phase === 'opening') {
    expect(handle.stop).not.toHaveBeenCalled()
    await act(async () => opening.resolve())
  }

  expect(handle.stop).toHaveBeenCalledTimes(1)
  await act(async () => stopping.resolve({ audio: new Blob(['a']) }))
  expect(result.current.voiceConversationActive).toBe(false)
  await act(async () => transcript.resolve('keep this'))
  expect(insertText).toHaveBeenCalledExactlyOnceWith('keep this')
  expect(result.current.voiceConversationActive).toBe(true)
})

function dictation(transcribe: () => Promise<string>, onTranscriptAndSend?: (text: string) => void) {
  handle.start.mockImplementationOnce(async (options: { onPcmRate?: (rate: number) => void }) => {
    handle.recording = true
    options.onPcmRate?.(16_000)
  })
  handle.stop.mockImplementationOnce(async () => {
    handle.recording = false

    return { audio: new Blob(['a']) }
  })
  const insertText = vi.fn()

  const hook = renderHook(
    ({ sessionKey }: { sessionKey: string }) =>
      useComposerVoice({
        busy: true,
        clearDraft: vi.fn(),
        disabled: false,
        focusInput: vi.fn(),
        insertText,
        onSubmit: vi.fn(async () => true),
        onTranscribeAudio: transcribe,
        onTranscriptAndSend,
        sessionId: sessionKey,
        sessionKey,
        target: 'main'
      }),
    { initialProps: { sessionKey: 'chat-a' }, wrapper }
  )

  return { hook, insertText }
}

it("the chat's Stop ends a dictation and keeps its words", async () => {
  const { hook, insertText } = dictation(async () => 'book a table')
  await act(async () => hook.result.current.dictate())
  expect(hook.result.current.voiceStatus).toBe('recording')

  await act(async () => hook.result.current.cancelVoicePending())

  expect(handle.stop).toHaveBeenCalledOnce()
  expect(insertText).toHaveBeenCalledExactlyOnceWith('book a table')
  expect(hook.result.current.voiceStatus).toBe('idle')
})

// ↑ sends the take once it is written down. Stop or Esc before that takes the send back, for good.
const TAKE_BACK = {
  Esc: (hook: ReturnType<typeof dictation>['hook']) => void hook.result.current.takeBackSend(),
  Stop: (hook: ReturnType<typeof dictation>['hook']) => hook.result.current.cancelVoicePending()
}

it.each([
  ['nothing', 'arrives'],
  ['Stop', 'arrives'],
  ['Esc', 'arrives'],
  ['Stop', 'fails'],
  ['Esc', 'fails'],
  ['Esc', 'arrives after leaving the chat']
] as const)('stop-and-send, then %s, and the transcript %s', async (press, outcome) => {
  stashSessionDraft('chat-a', '', [])
  const answers = [Promise.withResolvers<string>(), Promise.withResolvers<string>()]
  const pending = answers.map(answer => answer.promise)
  const send = vi.fn()
  const { hook, insertText } = dictation(() => pending.shift()!, send)
  await act(async () => hook.result.current.dictate())
  await act(async () => hook.result.current.stopAndSend())
  expect(hook.result.current.voiceStatus).toBe('transcribing')

  if (press !== 'nothing') {
    await act(async () => TAKE_BACK[press](hook))
    await act(async () => TAKE_BACK[press](hook))
  }

  if (outcome === 'fails') {
    await act(async () => answers[0].reject(new Error('no answer')))
    await act(async () => rig.notices[0].secondaryAction!.onClick())
    await act(async () => answers[1].resolve('book a table'))
  } else {
    if (outcome !== 'arrives') {
      hook.rerender({ sessionKey: 'chat-b' })
    }

    await act(async () => answers[0].resolve('book a table'))
  }

  // Typed into the composer on screen, or into the saved draft: one of them, once.
  const typed = outcome === 'arrives' && press !== 'nothing'
  const saved = outcome === 'arrives' ? '' : 'book a table'
  await vi.waitFor(() => expect(takeSessionDraft('chat-a').text).toBe(saved))
  expect(insertText.mock.calls).toEqual(typed ? [['book a table']] : [])
  expect(send.mock.calls.map(([text]) => text)).toEqual(press === 'nothing' ? ['book a table'] : [])
  expect(handle.stop).toHaveBeenCalledOnce()
})

it.each(['another chat', 'another page'])(
  'words dictated before leaving for %s wait in the draft they were spoken in',
  async to => {
    stashSessionDraft('chat-a', 'Hello,', [])
    const transcript = Promise.withResolvers<string>()
    const { hook, insertText } = dictation(() => transcript.promise)
    await act(async () => hook.result.current.dictate())

    if (to === 'another chat') {
      hook.rerender({ sessionKey: 'chat-b' })
    } else {
      hook.unmount()
    }

    expect(handle.stop).toHaveBeenCalledOnce()
    await act(async () => transcript.resolve('book a table'))
    await vi.waitFor(() => expect(takeSessionDraft('chat-a').text).toBe('Hello,\nbook a table'))
    expect(takeSessionDraft('chat-b').text).toBe('')
    expect(insertText).not.toHaveBeenCalled()
  }
)

const SEEN = 'book a table'
const WHOLE = 'book a table for two'

/** Dictate in chat A until words show, leave it, and let the final request end in `first`; then
 *  Retry with the service back. The draft is changed by `meanwhile` in between. */
async function retryAfter(first: '' | Error, meanwhile: (draft: string) => string) {
  const answers: (Error | string)[] = [first, WHOLE]
  const scope = `chat-${Math.random()}`
  stashSessionDraft(scope, 'Hello,', [])
  const { hook, insertText } = dictation(async () => {
    const answer = answers.shift()!

    if (answer instanceof Error) {
      throw answer
    }

    return answer
  })
  hook.rerender({ sessionKey: scope })
  await act(async () => hook.result.current.dictate())
  await vi.waitFor(() => expect(rig.partial).not.toBeNull())
  act(() => rig.partial!(SEEN))
  await act(async () => hook.rerender({ sessionKey: 'chat-b' }))
  await vi.waitFor(() => expect(takeSessionDraft(scope).text).toBe(`Hello,\n${SEEN}`))
  await vi.waitFor(() => expect(rig.notices).toHaveLength(1))
  // Sending a message clears every other notice.
  expect(rig.notices[0].persistent).toBe(true)

  stashSessionDraft(scope, meanwhile(takeSessionDraft(scope).text), [])
  await act(async () => rig.notices[0].secondaryAction!.onClick())
  expect(insertText).not.toHaveBeenCalled()
  expect(takeSessionDraft('chat-b').text).toBe('')

  return () => takeSessionDraft(scope).text
}

it.each([
  ['empty', '' as const],
  ['failed', new Error('no answer')]
])('an %s final result keeps the words shown, and Retry puts the whole take in their place', async (_name, first) => {
  const draft = await retryAfter(first, text => `${text}\nThanks`)

  await vi.waitFor(() => expect(draft()).toBe(`Hello,\n${WHOLE}\nThanks`))
  expect(rig.notices).toHaveLength(1)
})

it.each([
  ['edited', (text: string) => `${text}, please`],
  ['sent', () => '']
])('Retry after the words were %s leaves the draft alone and offers the text to copy', async (_name, meanwhile) => {
  const draft = await retryAfter(new Error('no answer'), meanwhile)

  await vi.waitFor(() => expect(rig.notices[1]).toMatchObject({ action: { label: 'Copy' }, message: WHOLE }))
  expect(draft()).toBe(meanwhile(`Hello,\n${SEEN}`))
})
