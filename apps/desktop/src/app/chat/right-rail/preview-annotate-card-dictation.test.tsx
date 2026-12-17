// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

import { annotateDraftKey, PreviewAnnotateCard, repositionDraft } from './preview-annotate-card'

const mic = vi.hoisted(() => ({ deny: false, recording: false, transcript: null as null | ((text: string) => void) }))
const composer = vi.hoisted(() => ({ insert: vi.fn() }))

vi.mock('@/app/chat/composer/hooks/use-mic-recorder', () => ({
  useMicRecorder: () => ({
    handle: {
      cancel: () => {
        mic.recording = false
      },
      start: async () => {
        if (mic.deny) {
          throw new DOMException('Permission denied', 'NotAllowedError')
        }

        mic.recording = true
      },
      stop: async () => {
        mic.recording = false

        return { audio: new Blob(['x'], { type: 'audio/webm' }) }
      }
    },
    levelStore: { get: () => 0, listen: () => () => {}, subscribe: () => () => {} },
    recording: mic.recording
  })
}))
vi.mock('@/app/chat/composer/transcribe-voice-clip', () => ({
  transcribeVoiceClip: () => new Promise<string>(resolve => (mic.transcript = resolve))
}))
vi.mock('@/app/chat/composer/focus', () => ({ requestComposerInsert: composer.insert }))
vi.mock('@/lib/stt-lease', () => ({ VOICE_INPUT_LEASE: 'voice', syncSttLease: async () => true }))
vi.mock('@/lib/voice-client-direct', () => ({ fetchVoiceClientConfigFor: async () => null }))

afterEach(() => {
  cleanup()
  mic.deny = false
  mic.recording = false
  mic.transcript = null
})

const OWNER = { connectionId: null, profile: 'work' }

/** The pane's shape: one draft object per pin, the card keyed by it, notes in the pane. */
function Pane({ onNote }: { onNote: (note: string) => void }) {
  const [draft, setDraft] = useState<null | object>(() => ({ pin: 1 }))
  const [note, setNote] = useState('')

  return (
    <I18nProvider configClient={null} initialLocale="en">
      <button onClick={() => (setNote(''), setDraft(null))} type="button">close pin</button>
      <button onClick={() => (setNote(''), setDraft({ pin: 2 }))} type="button">open pin</button>
      {draft ? (
        <PreviewAnnotateCard
          key={annotateDraftKey(draft)}
          left={0}
          note={note}
          number={1}
          onCancel={() => setDraft(null)}
          onChange={value => (onNote(value), setNote(value))}
          onSave={() => undefined}
          owner={OWNER}
          placeholder="Add a comment..."
          saveLabel="Save"
          title="Comment 1"
          top={0}
        />
      ) : null}
    </I18nProvider>
  )
}

it('keeps the same recorder when the page scrolls but not when the pin changes', () => {
  const first = { rect: { y: 12 } }
  const moved = repositionDraft(first, { y: 30 })

  expect(moved.rect.y).toBe(30)
  expect(annotateDraftKey(moved)).toBe(annotateDraftKey(first))
  expect(annotateDraftKey({ ...moved })).not.toBe(annotateDraftKey(first))
})

it.each([
  ['closes and another opens', ['close pin', 'open pin']],
  ['is replaced by a new pin', ['open pin']]
])('drops a late transcript after its pin %s', async (_case, clicks) => {
  const onNote = vi.fn()
  render(<Pane onNote={onNote} />)

  fireEvent.click(screen.getByRole('button', { name: 'Dictate' }))
  await waitFor(() => screen.getByRole('button', { name: 'Stop dictation' }))
  fireEvent.click(screen.getByRole('button', { name: 'Stop dictation' }))
  await waitFor(() => expect(mic.transcript).not.toBeNull())

  for (const name of clicks) {
    fireEvent.click(screen.getByRole('button', { name }))
  }

  await act(async () => mic.transcript?.('late words'))

  expect(onNote).not.toHaveBeenCalled()
  expect(composer.insert).not.toHaveBeenCalled()
  expect((screen.getByRole('textbox') as HTMLInputElement).value).toBe('')
})

it('puts dictated words in the open pin for review without saving it', async () => {
  const onSave = vi.fn()

  function One() {
    const [note, setNote] = useState('fix')

    return (
      <I18nProvider configClient={null} initialLocale="en">
        <PreviewAnnotateCard
          left={0}
          note={note}
          number={1}
          onCancel={() => undefined}
          onChange={setNote}
          onSave={onSave}
          owner={OWNER}
          placeholder="Add a comment..."
          saveLabel="Save"
          title="Comment 1"
          top={0}
        />
      </I18nProvider>
    )
  }

  render(<One />)
  fireEvent.click(screen.getByRole('button', { name: 'Dictate' }))
  await waitFor(() => screen.getByRole('button', { name: 'Stop dictation' }))
  fireEvent.click(screen.getByRole('button', { name: 'Stop dictation' }))
  await waitFor(() => expect(mic.transcript).not.toBeNull())
  expect(screen.getByRole('button', { name: 'Save' })).toHaveProperty('disabled', true)
  await act(async () => mic.transcript?.('the header'))

  await waitFor(() => expect((screen.getByRole('textbox') as HTMLInputElement).value).toBe('fix the header'))
  expect(onSave).not.toHaveBeenCalled()
  expect(screen.getByRole('button', { name: 'Save' })).toHaveProperty('disabled', false)
})

it('leaves typing available when the microphone is denied', async () => {
  mic.deny = true
  render(<Pane onNote={() => undefined} />)

  fireEvent.click(screen.getByRole('button', { name: 'Dictate' }))
  await waitFor(() => expect(screen.getByRole('button', { name: 'Dictate' })).toHaveProperty('disabled', false))

  const field = screen.getByRole('textbox') as HTMLInputElement
  expect(field.disabled).toBe(false)
  fireEvent.change(field, { target: { value: 'typed instead' } })
  expect(field.value).toBe('typed instead')
  expect(screen.getByRole('button', { name: 'Save' })).toHaveProperty('disabled', false)
})
