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
import { $shellChoice } from '@/store/shell-variant'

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
vi.mock('@/app/session/hooks/use-busy-input-mode', () => ({ useBusyInputMode: () => 'steer' }))
vi.mock('@/lib/stt-lease', () => ({ VOICE_INPUT_LEASE: 'voice', syncSttLease: vi.fn(async () => undefined) }))

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { active: false, enabled: true }
}

function Harness({
  busy,
  onCancel,
  onSteer,
  onSubmit,
  onTranscribeAudio,
  sessionId
}: {
  busy: boolean
  onCancel: () => void
  onSteer: () => Promise<boolean>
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
            onSteer={onSteer}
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
  $shellChoice.set(null)
  vi.clearAllMocks()
})

it.each(['idle, after Enter', 'message box', 'transcript', 'message box, while transcribing', 'message box, after Enter', 'Stop button'])(
  'ends the reply and the recording once and keeps the words, from the %s',
  async from => {
    const transcript = Promise.withResolvers<string>()
    // The classic Stop is the form's submit button; the redesign's is its own.
    $shellChoice.set(from !== 'Stop button')
    const onCancel = vi.fn()
    const onSteer = vi.fn(async () => true)
    const onSubmit = vi.fn(async () => true)
    mic.start.mockImplementation(async () => void (mic.recording = true))
    mic.stop.mockImplementation(async () => {
      mic.recording = false

      return { audio: new Blob(['a']) }
    })
    const { container, getByRole } = render(
      <Harness
        busy={from !== 'idle, after Enter'}
        onCancel={onCancel}
        onSteer={onSteer}
        onSubmit={onSubmit}
        onTranscribeAudio={() => transcript.promise}
        sessionId={from}
      />
    )
    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

    await act(async () => requestComposerDictation('main'))
    await waitFor(() => expect(getByRole('button', { name: /(stop|turn off) dictation/i })).toBeTruthy())

    if (from.endsWith('transcribing')) {
      fireEvent.click(getByRole('button', { name: /(stop|turn off) dictation/i }))
      await waitFor(() => expect(mic.stop).toHaveBeenCalledOnce())
    }

    if (from.endsWith('after Enter')) {
      await act(async () => void fireEvent.keyDown(editor, { key: 'Enter' }))
      await waitFor(() => expect(mic.stop).toHaveBeenCalledOnce())
    }

    if (from === 'Stop button') {
      await act(async () => void fireEvent.click(getByRole('button', { name: 'Stop' })))
    } else {
      await act(async () => void fireEvent.keyDown(from === 'transcript' ? window : editor, { key: 'Escape' }))
    }

    expect(onCancel).toHaveBeenCalledTimes(from === 'idle, after Enter' ? 0 : 1)
    expect(mic.stop).toHaveBeenCalledOnce()
    expect(mic.cancel).not.toHaveBeenCalled()
    await act(async () => transcript.resolve('book a table'))
    await waitFor(() => expect(editor.textContent).toBe('book a table'))
    // Still there once a send, a queue or a steer would have taken it.
    await act(() => new Promise(resolve => setTimeout(resolve, 100)))
    expect(editor.textContent).toBe('book a table')
    expect(onSteer).not.toHaveBeenCalled()
    expect(onSubmit).not.toHaveBeenCalled()
  }
)
