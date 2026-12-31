// @vitest-environment jsdom
// Escape while a reply runs is the round Stop button, also with dictation on: through the real
// ChatBar, its editor handler, the window handler and the recorder.
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { createComposerAttachmentScope, mainComposerScope } from '@/store/composer'

import { getActiveComposer, markActiveComposer, requestComposerDictation } from './focus'
import { RICH_INPUT_SLOT } from './rich-editor'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from './scope'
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

function Harness({
  busy = true,
  onCancel,
  onSubmit,
  onTranscribeAudio,
  sessionId
}: {
  busy?: boolean
  onCancel: () => void
  onSubmit: () => Promise<boolean>
  onTranscribeAudio: () => Promise<string>
  sessionId: string
}) {
  const runtime = useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: busy,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <ChatBar
            busy={busy}
            disabled={false}
            gateway={null}
            onCancel={onCancel}
            onSteer={onSubmit}
            onSubmit={onSubmit}
            onTranscribeAudio={onTranscribeAudio}
            sessionId={sessionId}
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

afterEach(() => {
  cleanup()
  mainComposerScope.clear()
  markActiveComposer('main')
  mic.recording = false
  vi.clearAllMocks()
})

it.each(['message box', 'transcript', 'message box, while transcribing', 'message box, after Stop and send, while transcribing'])(
  'ends the reply and the recording once and keeps the words, from the %s',
  async from => {
    const transcript = Promise.withResolvers<string>()
    const onCancel = vi.fn()
    const sent = vi.fn(async () => true)
    mic.start.mockImplementation(async () => void (mic.recording = true))
    mic.stop.mockImplementation(async () => {
      mic.recording = false

      return { audio: new Blob(['a']) }
    })
    const { container, getByRole } = render(<Harness onCancel={onCancel} onSubmit={sent} onTranscribeAudio={() => transcript.promise} sessionId={from} />)
    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

    await act(async () => requestComposerDictation('main'))
    await waitFor(() => expect(getByRole('button', { name: /(stop|turn off) dictation/i })).toBeTruthy())

    if (from.endsWith('transcribing')) {
      const button = from.includes('Stop and send') ? 'Stop and send' : 'Stop dictation'
      fireEvent.click(getByRole('button', { name: button }))
      await waitFor(() => expect(mic.stop).toHaveBeenCalledOnce())
    }

    await act(async () => void fireEvent.keyDown(from === 'transcript' ? window : editor, { key: 'Escape' }))

    expect(onCancel).toHaveBeenCalledOnce()
    expect(mic.stop).toHaveBeenCalledOnce()
    expect(mic.cancel).not.toHaveBeenCalled()
    await act(async () => transcript.resolve('book a table'))
    await waitFor(() => expect(editor.textContent).toBe('book a table'))
    expect(sent).not.toHaveBeenCalled()
  }
)

// No reply runs, so taking the send back is all Escape can do, and only for the chat that has the key.
it.each([
  ['its own message box', 'keeps'],
  ['its own transcript', 'keeps'],
  ["the other chat's message box", 'sends'],
  ["the other chat's transcript", 'sends']
])('after Stop and send with another chat beside it, Escape in %s %s the words', async (from, outcome) => {
  const transcript = Promise.withResolvers<string>()
  const sent = vi.fn(async () => true)
  mic.start.mockImplementation(async () => void (mic.recording = true))
  mic.stop.mockImplementation(async () => {
    mic.recording = false

    return { audio: new Blob(['a']) }
  })
  const other = { ...MAIN_COMPOSER_SCOPE, attachments: createComposerAttachmentScope(), target: 'tile:other' }
  const chat = { busy: false, onCancel: vi.fn(), onSubmit: sent, onTranscribeAudio: () => transcript.promise }
  const view = render(
    <>
      <Harness {...chat} sessionId={`one ${from}`} />
      <ComposerScopeProvider value={other}>
        <Harness {...chat} onSubmit={vi.fn(async () => true)} sessionId={`other ${from}`} />
      </ComposerScopeProvider>
    </>
  )
  const [own, beside] = view.container.querySelectorAll<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)

  await act(async () => requestComposerDictation('main'))
  await waitFor(() => expect(view.getByRole('button', { name: 'Stop and send' })).toBeTruthy())
  fireEvent.click(view.getByRole('button', { name: 'Stop and send' }))
  // Dead buttons: the words are being written down.
  await waitFor(() => expect(view.getByRole('button', { name: 'Stop and send' }).hasAttribute('disabled')).toBe(true))

  const editor = from.startsWith('its own') ? own : beside

  // The chat beside it mounted last and holds the key until something is done in the first one.
  if (from !== 'its own transcript') {
    fireEvent.focus(editor)
  }

  await act(async () => void fireEvent.keyDown(from.endsWith('transcript') ? window : editor, { key: 'Escape' }))
  await act(async () => transcript.resolve('book a table'))

  if (outcome === 'keeps') {
    await waitFor(() => expect(own.textContent).toBe('book a table'))
    expect(sent).not.toHaveBeenCalled()
  } else {
    await waitFor(() => expect(sent).toHaveBeenCalledOnce())
    expect(own.textContent).toBe('')
  }

  expect(beside.textContent).toBe('')
})

// Words are written down for a while. The user may be reading the chat beside this one by then.
it.each([
  { button: 'Stop dictation', left: false, reader: 'this chat' },
  { button: 'Stop and send', left: false, reader: 'this chat' },
  { button: 'Stop dictation', left: false, reader: 'the other chat' },
  { button: 'Stop and send', left: false, reader: 'the other chat' },
  { button: 'Stop dictation', left: true, reader: 'the other chat' }
])('late words land without taking the keyboard from $reader ($button, chat left: $left)', async row => {
  const id = Object.values(row).join(' ')
  const transcript = Promise.withResolvers<string>()
  const sent = vi.fn(async () => true)
  mic.start.mockImplementation(async () => void (mic.recording = true))
  mic.stop.mockImplementation(async () => {
    mic.recording = false

    return { audio: new Blob(['a']) }
  })
  const tile = { ...MAIN_COMPOSER_SCOPE, attachments: createComposerAttachmentScope(), target: 'tile:other' }
  const chat = { busy: false, onCancel: vi.fn(), onSubmit: sent, onTranscribeAudio: () => transcript.promise }

  // With `left`, the main pane moves on to another chat and the dictated one stays in view in the tile.
  const chats = (main: string, beside: string) => (
    <>
      <Harness {...chat} sessionId={main} />
      <ComposerScopeProvider value={tile}>
        <Harness {...chat} key={beside} sessionId={beside} />
      </ComposerScopeProvider>
    </>
  )

  const view = render(chats(`one ${id}`, `two ${id}`))
  const editors = () => [...view.container.querySelectorAll<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)]

  await act(async () => requestComposerDictation('main'))
  await waitFor(() => expect(view.getByRole('button', { name: row.button })).toBeTruthy())
  fireEvent.click(view.getByRole('button', { name: row.button }))
  await waitFor(() => expect(mic.stop).toHaveBeenCalledOnce())

  if (row.left) {
    await act(async () => view.rerender(chats(`three ${id}`, `one ${id}`)))
  }

  const [main, beside] = editors()
  const reading = row.reader === 'this chat' || row.left ? main : beside
  const target = reading === main ? 'main' : 'tile:other'
  const landsIn = row.left ? beside : main

  await act(async () => {
    reading.focus()
    markActiveComposer(target)

    // Reading, not typing: nothing but the active chat says where the user is.
    if (row.reader === 'the other chat') {
      reading.blur()
    }
  })
  await act(async () => transcript.resolve('book a table'))

  if (row.button === 'Stop and send') {
    await waitFor(() => expect(sent).toHaveBeenCalledOnce())
  } else {
    await waitFor(() => expect(landsIn.textContent).toBe('book a table'))
  }

  // Past the retries of a focus request.
  await act(async () => new Promise(resolve => setTimeout(resolve, 300)))
  expect(window.document.activeElement).toBe(row.reader === 'this chat' ? main : window.document.body)
  expect(getActiveComposer('escape')).toBe(target)
})
