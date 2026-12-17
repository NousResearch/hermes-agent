// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ChatBarState } from '@/app/chat/composer/types'
import { I18nProvider } from '@/i18n'
import { $meetNotice, $meetRecording, discardMeetRecording } from '@/store/meet'

import { ComposerControls } from './controls'
import { MeetDialogHost } from './meet-dialog-host'

vi.mock('./model-pill', () => ({ ModelPill: () => null }))

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { active: false, enabled: true }
}

const conversation = {
  active: false,
  levelStore: atom(0),
  muted: false,
  onEnd: vi.fn(),
  onStart: vi.fn(),
  onStopTurn: vi.fn(),
  onToggleMute: vi.fn(),
  status: 'idle' as const
}

/** The composer's controls under the composer's dialog host, as ChatBar mounts them. */
function ui(foldVoice: boolean, active = false) {
  return (
    <I18nProvider configClient={null} initialLocale="en">
      <MeetDialogHost>
        <ComposerControls
          autoSpeak={false}
          busy={false}
          busyAction="stop"
          canSubmit
          conversation={{ ...conversation, active }}
          disabled={false}
          foldVoice={foldVoice}
          hasComposerPayload
          onDictate={vi.fn()}
          onQueue={vi.fn()}
          onToggleAutoSpeak={vi.fn()}
          state={state}
          voiceStatus="idle"
        />
      </MeetDialogHost>
    </I18nProvider>
  )
}

afterEach(() => {
  cleanup()
  discardMeetRecording()
  $meetNotice.set(null)
})

describe('Meeting notes dialog ownership', () => {
  it('keeps the open dialog and its recording while the composer folds, unfolds or enters a voice chat', async () => {
    const view = render(ui(false))

    fireEvent.pointerEnter(screen.getByLabelText('Voice dictation').parentElement!)
    fireEvent.click(await screen.findByLabelText('Meeting notes…'))
    expect(view.baseElement.querySelector('[data-slot="meet-dialog"]')).not.toBeNull()

    // A take in progress, as the store holds it.
    act(() =>
      $meetRecording.set({
        owner: { profile: 'default', gateway: '' },
        snapshot: {
          state: 'recording',
          elapsedMs: 1_000,
          bytes: 512,
          mimeType: 'audio/webm',
          playbackUrl: null,
          error: null,
          stopReason: null
        },
        stopCause: null,
        startedAt: 1
      })
    )

    // Crossing the folding width swaps the fan for the folded menu and back;
    // a voice chat swaps the whole row for the conversation pill.
    for (const [fold, active] of [
      [true, false],
      [false, false],
      [false, true]
    ] as const) {
      view.rerender(ui(fold, active))
      expect(view.baseElement.querySelector('[data-slot="meet-dialog"]')).not.toBeNull()
      expect($meetRecording.get()?.snapshot.state).toBe('recording')
      expect($meetNotice.get()).toBeNull()
    }
  })
})
