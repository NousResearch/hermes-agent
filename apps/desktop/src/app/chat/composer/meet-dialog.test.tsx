// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import {
  $meetInventory,
  $meetNotes,
  $meetNotice,
  $meetRecording,
  discardMeetRecording,
  type MeetRecorderController,
  type MeetRecorderSnapshot,
  registerMeetRecorder
} from '@/store/meet'
import { $activeProfile } from '@/store/profile'

import { MeetDialog } from './meet-dialog'

// Exercise the actual panel, mode change and mic-only confirmation. Only
// the physical level check is synthetic.
vi.mock('@/app/meet/audio-readiness', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  startMicLevelCheck: ({ onState }: { onState: (state: string, peak: number) => void }) => {
    onState('heard', 0.2)

    return { abort: vi.fn(), done: Promise.resolve() }
  }
}))

/** Synthetic in-memory recorder: no device, no network. */
function syntheticRecorder() {
  const calls: string[] = []
  let snapshot: MeetRecorderSnapshot = {
    state: 'starting',
    elapsedMs: 0,
    bytes: 0,
    mimeType: null,
    playbackUrl: null,
    error: null,
    stopReason: null
  }
  const listeners = new Set<(s: MeetRecorderSnapshot) => void>()
  const emit = (next: Partial<MeetRecorderSnapshot>) => {
    snapshot = { ...snapshot, ...next }
    listeners.forEach(listener => listener(snapshot))
  }
  const controller: MeetRecorderController = {
    start: async () => {
      calls.push('start')
      emit({ state: 'recording', mimeType: 'audio/webm' })

      return true
    },
    pause: () => {
      calls.push('pause')
      emit({ state: 'paused', elapsedMs: 4_000, bytes: 2_048 })
    },
    resume: () => {
      calls.push('resume')
      emit({ state: 'recording' })
    },
    stop: async () => {
      calls.push('stop')
      emit({ state: 'stopped', elapsedMs: 65_000, bytes: 40_960, playbackUrl: 'blob:synthetic' })
    },
    discard: () => {
      calls.push('discard')
    },
    getSnapshot: () => snapshot,
    subscribe: listener => {
      listeners.add(listener)

      return () => {
        listeners.delete(listener)
      }
    }
  }

  return { calls, controller }
}

function renderDialog() {
  const ui = (isOpen: boolean) => (
    <I18nProvider configClient={null} initialLocale="en">
      <MeetDialog onOpenChange={() => undefined} open={isOpen} />
    </I18nProvider>
  )
  const view = render(ui(true))

  return { ...view, setOpen: (isOpen: boolean) => view.rerender(ui(isOpen)) }
}

async function settleInventory() {
  // The open-time inventory fetch has no backend here and settles to null;
  // then report a private local STT + an installed bot plugin.
  await act(async () => {
    await new Promise(resolve => setTimeout(resolve, 0))
  })
  act(() =>
    $meetInventory.set({
      localTranscription: { guaranteed: true, provider: 'local' },
      plugins: [{ id: 'google-meet', name: 'Google Meet', installed: true, modes: ['joining-bot'] }]
    })
  )
}

const radio = (mode: string) => screen.getByDisplayValue(mode) as HTMLInputElement
const button = (name: string) => screen.getByRole('button', { name }) as HTMLButtonElement

beforeEach(() => {
  $activeProfile.set('work')
  $meetNotes.set(null)
})

afterEach(() => {
  cleanup()
  discardMeetRecording()
  registerMeetRecorder(null)
  $meetNotice.set(null)
  $meetNotes.set(null)
  $meetInventory.set(null)
  $activeProfile.set('default')
})

describe('MeetDialog', () => {
  it('starts typed notes only after in-room + fresh consent, and never for another profile', async () => {
    const { baseElement } = renderDialog()
    await settleInventory()
    const q = (selector: string) => baseElement.querySelector(selector)

    expect(radio('typed-notes').disabled).toBe(false)

    for (const off of ['local-mic', 'local-call', 'cloud-transcription', 'joining-bot']) {
      expect(radio(off).disabled).toBe(true)
    }

    // Private STT is not a recorder: the mic row stays off and says why.
    expect(q('[data-meet-reason="no-local-recorder"]')).not.toBeNull()
    expect(q('[data-meet-reason="bot-off-by-default"]')).not.toBeNull()
    // The mic test is offered but never opened for the user.
    expect(button('Test microphone')).toBeTruthy()
    expect(q('[aria-label="Meeting audio"]')).toBeNull()

    const start = () => button('Start notes')

    expect(start().disabled).toBe(true)

    fireEvent.click(screen.getByRole('checkbox'))
    fireEvent.click(screen.getByLabelText('Someone joins remotely'))
    expect(q('[data-meet-refusal="not-in-room"]')).not.toBeNull()
    expect(start().disabled).toBe(true)

    fireEvent.click(screen.getByLabelText('Everyone is here in the room'))
    expect(start().disabled).toBe(false)

    // A profile switch remounts setup: consent and setting are gone.
    act(() => $activeProfile.set('home'))
    expect((screen.getByRole('checkbox') as HTMLButtonElement).getAttribute('data-state')).toBe('unchecked')
    expect(start().disabled).toBe(true)

    act(() => $activeProfile.set('work'))
    fireEvent.click(screen.getByLabelText('Everyone is here in the room'))
    fireEvent.click(screen.getByRole('checkbox'))
    expect($meetNotes.get()).toBeNull()
    fireEvent.click(start())
    expect($meetNotes.get()).toEqual({ owner: { profile: 'work', gateway: '' }, text: '' })
    // Typed notes never touch a recorder.
    expect($meetRecording.get()).toBeNull()

    fireEvent.change(screen.getByRole('textbox', { name: 'Notes' }), { target: { value: 'decided: ship' } })
    expect($meetNotes.get()?.text).toBe('decided: ship')

    act(() => $activeProfile.set('home'))
    expect(screen.queryByRole('textbox', { name: 'Notes' })).toBeNull()
    expect(q('[data-meet-owner-locked]')).not.toBeNull()
  })

  it('allows a mic check before the room choice but requires fresh mic-only confirmation', async () => {
    const rig = syntheticRecorder()

    registerMeetRecorder(() => rig.controller)
    renderDialog()
    await settleInventory()
    fireEvent.click(radio('local-mic'))
    fireEvent.click(button('Test microphone'))
    fireEvent.click(button('Test microphone'))
    expect(screen.getByText(/Not ready: only your side/)).toBeTruthy()
    fireEvent.click(screen.getByLabelText('Everyone is here in the room'))
    fireEvent.click(screen.getByText(/Capture from my microphone only/))
    expect(button('Start recording and notes').disabled).toBe(true)
    fireEvent.click(screen.getByText(/Everyone present has agreed to audio recording/))
    expect(button('Start recording and notes').disabled).toBe(false)
    fireEvent.click(screen.getByLabelText('Someone joins remotely'))
    fireEvent.click(screen.getByLabelText('Everyone is here in the room'))
    expect(button('Start recording and notes').disabled).toBe(true)
    expect(rig.calls).toEqual([])
  })

  it('records in memory only after in-room, consent and a passed mic check; card controls, receipt, dismiss cleanup', async () => {
    const rig = syntheticRecorder()

    registerMeetRecorder(() => rig.controller)
    const view = renderDialog()
    await settleInventory()
    const q = (selector: string) => view.baseElement.querySelector(selector)

    // Wired recorder: the mic row is on even though STT plays no part.
    expect(radio('local-mic').disabled).toBe(false)
    fireEvent.click(radio('local-mic'))
    fireEvent.click(screen.getByLabelText('Everyone is here in the room'))
    fireEvent.click(screen.getByRole('checkbox'))
    // Consent alone is not enough: the mic check must pass first.
    expect(q('[data-meet-refusal="audio-not-ready"]')).not.toBeNull()
    expect(button('Start recording and notes').disabled).toBe(true)

    fireEvent.click(button('Test microphone'))
    fireEvent.click(button('Test microphone'))
    expect(button('Start recording and notes').disabled).toBe(true)
    fireEvent.click(screen.getByText(/Capture from my microphone only/))
    expect(button('Start recording and notes').disabled).toBe(false)
    // Nothing auto-starts on readiness: only the explicit press.
    expect(rig.calls).toEqual([])

    await act(async () => {
      fireEvent.click(button('Start recording and notes'))
    })
    expect(rig.calls).toEqual(['start'])
    expect(q('[data-meet-recording="recording"]')).not.toBeNull()
    expect(q('[data-meet-recording-destination]')?.textContent).toMatch(/memory on this device only.*not uploaded/i)
    // Typed notes run alongside and work regardless of the mic.
    fireEvent.change(screen.getByRole('textbox', { name: 'Notes' }), { target: { value: 'agenda' } })
    expect($meetNotes.get()?.text).toBe('agenda')

    act(() => button('Pause').click())
    expect(q('[data-meet-recording="paused"]')).not.toBeNull()
    act(() => button('Resume').click())
    await act(async () => {
      button('Stop').click()
    })
    expect(rig.calls).toEqual(['start', 'pause', 'resume', 'stop'])
    expect(q('audio[aria-label="Recording playback"]')).not.toBeNull()
    expect(q('[data-meet-recording-receipt]')?.textContent).toBe(
      'Recorded 1:05 of microphone audio (40.0 KB), held in memory on this device. Not transcribed. Pending uploads: 0. Stopped by you.'
    )

    // Closing the dialog discards the clip and says so on the next open.
    act(() => view.setOpen(false))
    expect(rig.calls.at(-1)).toBe('discard')
    expect($meetRecording.get()).toBeNull()
    act(() => view.setOpen(true))
    expect(q('[data-meet-notice="recording-discarded"]')?.textContent).toMatch(/discarded.*Nothing was saved or sent/)
  })
})
