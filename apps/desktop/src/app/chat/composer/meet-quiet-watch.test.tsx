// @vitest-environment jsdom
// Opt-in quiet warning + auto-stop through the real Meet dialog, panel and
// card. Only the physical mic check and the recorder are synthetic.
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $meetQuietWatch, QUIET_WATCH_OFF } from '@/app/meet/quiet-watch'
import { I18nProvider } from '@/i18n'
import {
  $meetInventory,
  $meetNotes,
  $meetNotice,
  discardMeetRecording,
  type MeetRecorderController,
  type MeetRecorderSnapshot,
  registerMeetRecorder
} from '@/store/meet'
import { $activeGatewayProfile } from '@/store/profile'

import { MeetDialog } from './meet-dialog'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from './scope'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  hermesApi: vi.fn()
}))

vi.mock('@/app/meet/audio-readiness', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  startMicLevelCheck: ({ onState }: { onState: (state: string, peak: number) => void }) => {
    onState('heard', 0.2)

    return { abort: vi.fn(), done: Promise.resolve() }
  }
}))

function quietRecorder() {
  const starts: unknown[] = []
  const calls: string[] = []
  let snapshot: MeetRecorderSnapshot = {
    state: 'starting',
    elapsedMs: 0,
    bytes: 0,
    mimeType: null,
    playbackUrl: null,
    error: null,
    stopReason: null,
    quiet: null
  }
  const listeners = new Set<(s: MeetRecorderSnapshot) => void>()
  const emit = (next: Partial<MeetRecorderSnapshot>) => {
    snapshot = { ...snapshot, ...next }
    listeners.forEach(listener => listener(snapshot))
  }
  const quietState = (patch: Partial<NonNullable<MeetRecorderSnapshot['quiet']>> = {}) => ({
    warnAfterMs: 240_000,
    stopAfterMs: 300_000,
    quietMs: 0,
    warning: false,
    stopInMs: null,
    unavailable: false,
    ...patch
  })
  const controller: MeetRecorderController = {
    start: async (_readiness, quiet) => {
      starts.push(quiet ?? null)
      emit({ state: 'recording', quiet: quiet ? quietState() : null })

      return true
    },
    pause: () => void (calls.push('pause'), emit({ state: 'paused' })),
    resume: () => void (calls.push('resume'), emit({ state: 'recording' })),
    keepRecording: () => {
      calls.push('keep')
      emit({ quiet: quietState() })
    },
    stop: async () => void emit({ state: 'stopped' }),
    discard: () => undefined,
    getSnapshot: () => snapshot,
    subscribe: listener => (listeners.add(listener), () => void listeners.delete(listener))
  }

  return { starts, calls, controller, emit, quietState }
}

function renderDialog() {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <ComposerScopeProvider value={MAIN_COMPOSER_SCOPE}>
        <MeetDialog onOpenChange={() => undefined} open />
      </ComposerScopeProvider>
    </I18nProvider>
  )
}

const button = (name: string) => screen.getByRole('button', { name }) as HTMLButtonElement

async function readyToStart() {
  await act(async () => {
    await new Promise(resolve => setTimeout(resolve, 0))
  })
  act(() => $meetInventory.set({ localTranscription: null, plugins: [] }))
  fireEvent.click(screen.getByDisplayValue('local-mic'))
  fireEvent.click(screen.getByLabelText('Everyone is here in the room'))
  fireEvent.click(screen.getByText(/Everyone present has agreed to audio recording/))
  fireEvent.click(button('Test microphone'))
  fireEvent.click(button('Test microphone'))
  fireEvent.click(screen.getByText(/Capture from my microphone only/))
}

const startRecording = () =>
  act(async () => {
    fireEvent.click(button('Start recording and notes'))
  })

beforeEach(() => {
  $activeGatewayProfile.set('work')
  $meetNotes.set(null)
})

afterEach(() => {
  cleanup()
  discardMeetRecording()
  registerMeetRecorder(null)
  $meetNotice.set(null)
  $meetNotes.set(null)
  $meetInventory.set(null)
  $meetQuietWatch.set(QUIET_WATCH_OFF)
  $activeGatewayProfile.set('default')
})

describe('Meet quiet warning + auto-stop', () => {
  it('is off by default: Start passes no quiet watch and the card shows none', async () => {
    const rig = quietRecorder()
    registerMeetRecorder(() => rig.controller)
    const view = renderDialog()
    await readyToStart()

    expect(view.baseElement.querySelector('[data-meet-quiet-controls="off"]')).not.toBeNull()
    expect(screen.getByText(/cannot tell whether anyone else is talking/)).toBeTruthy()
    await startRecording()

    expect(rig.starts).toEqual([null])
    expect(view.baseElement.querySelector('[data-meet-quiet]')).toBeNull()
    // The choice exists only before Start.
    expect(view.baseElement.querySelector('[data-meet-quiet-controls]')).toBeNull()
  })

  it('an opted-in Start carries the chosen stop time once; warning offers Keep recording; receipt names the stop', async () => {
    const rig = quietRecorder()
    registerMeetRecorder(() => rig.controller)
    const view = renderDialog()
    const q = (selector: string) => view.baseElement.querySelector(selector)
    await readyToStart()

    fireEvent.click(screen.getByText(/stop recording, if my microphone stays quiet/))
    fireEvent.click(button('5 min'))
    await startRecording()

    expect(rig.starts).toEqual([{ enabled: true, stopAfterMs: 300_000 }])
    // Consumed by this Start: the next take starts off again.
    expect($meetQuietWatch.get()).toEqual(QUIET_WATCH_OFF)
    expect(q('[data-meet-quiet="on"]')?.textContent).toBe(
      'Quiet stop on: warns after 4 min of quiet on this microphone, stops after 5 min.'
    )
    expect(q('[data-meet-quiet-warning]')).toBeNull()

    act(() => rig.emit({ quiet: rig.quietState({ quietMs: 250_000, warning: true, stopInMs: 50_000 }) }))
    expect(q('[data-meet-quiet-warning]')?.textContent).toContain('Recording stops in 0:50 unless you keep recording.')
    act(() => button('Keep recording').click())
    expect(rig.calls).toEqual(['keep'])
    expect(q('[data-meet-quiet-warning]')).toBeNull()

    // A paused take shows no countdown, and nothing resumes it.
    act(() => rig.emit({ state: 'paused', quiet: rig.quietState({ quietMs: 250_000, warning: true, stopInMs: 50_000 }) }))
    expect(q('[data-meet-quiet-warning]')).toBeNull()
    expect(rig.calls).toEqual(['keep'])

    act(() => rig.emit({ state: 'stopped', stopReason: 'silence' }))
    expect(q('[data-meet-recording-receipt]')?.textContent).toContain(
      'Stopped after 5 min of quiet on this microphone, as you chose before starting.'
    )
  })
})
