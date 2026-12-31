// @vitest-environment jsdom
// Escape while a reply runs is the round Stop button, also with dictation on: through the real
// ChatBar, its editor handler, the window handler and the recorder.
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { mainComposerScope } from '@/store/composer'

import { requestComposerDictation } from './focus'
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

function Harness({
  onCancel,
  onSubmit,
  onTranscribeAudio,
  sessionId
}: {
  onCancel: () => void
  onSubmit: () => Promise<boolean>
  onTranscribeAudio: () => Promise<string>
  sessionId: string
}) {
  const runtime = useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: true,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <ChatBar
            busy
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
