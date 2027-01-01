// @vitest-environment jsdom
// Where dictated words go when their chat is covered by a page, or shows a queued message being
// edited: through the real route change, ChatBar, queue and recorder.
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, useNavigate } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { KeptChatRoutes, LayoutTreeCover } from '@/app/contrib/route-cover'
import { I18nProvider } from '@/i18n'
import { mainComposerScope, stashSessionDraft, takeSessionDraft } from '@/store/composer'
import { enqueueQueuedPrompt } from '@/store/composer-queue'
import { $dictating } from '@/store/voice-owner'

import { requestComposerDictation } from './focus'
import { forgetLandedWords, landDictation } from './land-dictation'
import { RICH_INPUT_SLOT } from './rich-editor'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

const mic = vi.hoisted(() => ({ cancel: vi.fn(), recording: false, start: vi.fn(), stop: vi.fn() }))

vi.mock('./hooks/use-mic-recorder', () => ({
  useMicRecorder: () => ({
    handle: mic,
    levelStore: { get: () => 0, listen: () => () => {}, subscribe: () => () => {} },
    recording: mic.recording
  })
}))
vi.mock('@/lib/stt-lease', () => ({ VOICE_INPUT_LEASE: 'voice', syncSttLease: vi.fn(async () => undefined) }))

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { active: false, enabled: true }
}

const submit = vi.fn(async () => true)
let transcript = Promise.withResolvers<string>()
let go: (to: string) => void = () => undefined
let chatId = ''
let chats = 0

function Navigator() {
  go = useNavigate()

  return null
}

function Chat() {
  const runtime = useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: true,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <ChatBar
        busy
        disabled={false}
        gateway={null}
        onCancel={vi.fn()}
        onSteer={vi.fn(async () => true)}
        onSubmit={submit}
        onTranscribeAudio={() => transcript.promise}
        queueSessionKey={chatId}
        sessionId={chatId}
        state={state}
      />
    </AssistantRuntimeProvider>
  )
}

/** The chat in the workspace pane under any page (`kept`), or in a tile beside that pane. */
function open(place: 'kept' | 'tile' = 'kept') {
  const view = render(
    <I18nProvider configClient={null} initialLocale="en">
      <MemoryRouter initialEntries={['/s1']}>
        <Navigator />
        <LayoutTreeCover>
          <KeptChatRoutes
            chat={<Route element={place === 'kept' ? <Chat /> : <p>Another chat</p>} path="/:sessionId" />}
            pages={<Route element={<p>A page</p>} path="*" />}
          />
          {place === 'tile' && <Chat />}
        </LayoutTreeCover>
      </MemoryRouter>
    </I18nProvider>
  )

  const box = () => view.container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

  return { box, view }
}

const micButton = (view: ReturnType<typeof render>) =>
  within(view.container).getByRole('button', { hidden: true, name: 'Stop dictation' })

async function dictate(view: ReturnType<typeof render>) {
  await act(async () => requestComposerDictation('main'))
  await waitFor(() => expect(micButton(view)).toBeTruthy())
}

beforeEach(() => {
  chatId = `chat-${++chats}`
  transcript = Promise.withResolvers<string>()
  mic.start.mockImplementation(async () => void (mic.recording = true))
  mic.stop.mockImplementation(async () => {
    mic.recording = false

    return { audio: new Blob(['a']) }
  })
})

afterEach(() => {
  cleanup()
  mainComposerScope.clear()
  mic.recording = false
  vi.clearAllMocks()
})

it.each(['/artifacts', '/settings', '/agents'])(
  'opening %s over the chat closes the microphone; the words wait in the box',
  async page => {
    const { box, view } = open()
    await dictate(view)

    expect($dictating.get()).toBe(true)
    await act(async () => go(page))
    expect(mic.stop).toHaveBeenCalledOnce()
    // Replies may be read aloud again.
    expect($dictating.get()).toBe(false)
    await act(async () => transcript.resolve('book a table'))
    // The shortcut does not open it again while the chat is out of view.
    await act(async () => requestComposerDictation('main'))
    expect(mic.start).toHaveBeenCalledOnce()

    await act(async () => go('/s1'))
    await waitFor(() => expect(box().textContent).toBe('book a table'))
    expect(submit).not.toHaveBeenCalled()
  }
)

it('a page beside a chat that stays in view does not end its dictation', async () => {
  const { view } = open('tile')
  await dictate(view)

  await act(async () => go('/artifacts'))
  act(() => void window.dispatchEvent(new Event('blur')))

  expect(mic.stop).not.toHaveBeenCalled()
  expect(mic.cancel).not.toHaveBeenCalled()
  expect($dictating.get()).toBe(true)

  view.unmount()
  expect($dictating.get()).toBe(false)
})

it('words that arrive while a queued message is edited wait in the draft under it', async () => {
  enqueueQueuedPrompt(chatId, { attachments: [], text: 'queued message' })
  const { box, view } = open()
  await dictate(view)
  fireEvent.click(micButton(view))
  await waitFor(() => expect(mic.stop).toHaveBeenCalledOnce())

  fireEvent.click(view.getByRole('button', { name: '1 Queued' }))
  await act(async () => void fireEvent.click(view.getByRole('button', { name: 'Edit' })))
  await waitFor(() => expect(box().textContent).toBe('queued message'))
  await act(async () => transcript.resolve('book a table'))
  await waitFor(() => expect(takeSessionDraft(chatId).text).toBe('book a table'))
  expect(box().textContent).toBe('queued message')

  await act(async () => void fireEvent.keyDown(box(), { key: 'Escape' }))
  await waitFor(() => expect(box().textContent).toBe('book a table'))
})

it.each([
  [
    'another take showed the same words',
    async (scope: string) => void (await landDictation(scope, 'book a table', {}))
  ],
  [
    'they were sent and typed again',
    async (scope: string) => {
      forgetLandedWords(scope) // what clearing the composer for a send does
      stashSessionDraft(scope, 'book a table', [])
    }
  ]
])('Retry replaces nothing when %s', async (_name, meanwhile) => {
  const take = {}
  await landDictation(chatId, 'book a table', take)
  await meanwhile(chatId)
  const before = takeSessionDraft(chatId).text

  expect(await landDictation(chatId, 'book a table for two', take, 'book a table')).toBe(false)
  expect(takeSessionDraft(chatId).text).toBe(before)
})
