import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ChatBarState } from '@/app/chat/composer/types'
import { I18nProvider } from '@/i18n'
import { $hudMode } from '@/store/hud'
import { applyWakeStartResult, applyWakeStatus, resetWakeWordState } from '@/store/wake-word'

import { ComposerControls } from './controls'

vi.mock('./model-pill', () => ({ ModelPill: () => null }))

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { active: false, enabled: false }
}

function renderControls(overrides: Partial<React.ComponentProps<typeof ComposerControls>> = {}) {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <ComposerControls
        autoSpeak={false}
        busy={false}
        busyAction="stop"
        canSubmit={true}
        conversation={{
          active: false,
          levelStore: atom(0),
          muted: false,
          onEnd: vi.fn(),
          onStart: vi.fn(),
          onStopTurn: vi.fn(),
          onToggleMute: vi.fn(),
          status: 'idle'
        }}
        disabled={false}
        hasComposerPayload={true}
        onDictate={vi.fn()}
        onQueue={vi.fn()}
        onToggleAutoSpeak={vi.fn()}
        state={state}
        voiceStatus="idle"
        {...overrides}
      />
    </I18nProvider>
  )
}

async function expectShortcutTooltip(label: string, shortcut: string) {
  fireEvent.pointerMove(screen.getByLabelText(label), { pointerType: 'mouse' })

  const tooltip = await screen.findByRole('tooltip')

  expect(tooltip.textContent).toContain(label)
  expect(tooltip.textContent).toContain(shortcut)
}

afterEach(() => {
  cleanup()
  $hudMode.set(false)
})

// The HUD is a Spotlight bar a few hundred pixels wide: the voice controls
// fold into one menu there, and the way out of HUD mode joins the row instead
// of floating above the bar in a reserved strip. The docked composer keeps the
// mic inline, with the other voice toggles fanned out of it on hover, and
// shows no exit.
describe('HUD mode', () => {
  it('keeps the mic inline, fans the toggles on hover, and offers no exit in the docked composer', async () => {
    renderControls()

    const mic = screen.getByLabelText('Voice dictation')

    expect(mic).toBeTruthy()
    expect(screen.queryByLabelText('Read replies aloud')).toBeNull()

    fireEvent.pointerEnter(mic.parentElement!)

    expect(await screen.findByLabelText('Read replies aloud')).toBeTruthy()
    expect(screen.getByLabelText('Wake word "hey hermes"')).toBeTruthy()
    expect(screen.queryByLabelText('Exit HUD mode')).toBeNull()
    expect(screen.queryByLabelText('Reset HUD size and position')).toBeNull()
    // No folded menu trigger — the fan's group shares the "Voice" name.
    expect(screen.queryByRole('button', { name: 'Voice' })).toBeNull()
  })

  it('folds them into one menu and offers the way out in the HUD', () => {
    $hudMode.set(true)
    renderControls()

    expect(screen.getByLabelText('Voice')).toBeTruthy()
    expect(screen.getByLabelText('Reset HUD size and position')).toBeTruthy()
    expect(screen.getByLabelText('Exit HUD mode')).toBeTruthy()

    // Folded away, not duplicated — the whole point is the row's width back.
    expect(screen.queryByLabelText('Voice dictation')).toBeNull()
    expect(screen.queryByLabelText('Read replies aloud')).toBeNull()
  })

  // A collapsed menu that looked idle while the mic was open would be a worse
  // trade than the space it saves, so the trigger reports the live state.
  it('reports a live voice state on the collapsed trigger', () => {
    $hudMode.set(true)
    renderControls({ voiceStatus: 'recording' })

    expect(screen.getByLabelText('Stop dictation')).toBeTruthy()
    expect(screen.queryByLabelText('Voice')).toBeNull()
  })
})

// A tile can be narrower than the controls cost, and the row is inside an
// overflow-hidden surface — so anything that doesn't fold gets clipped off the
// right edge, send button first. The ladder keeps going past `stacked`: voice
// folds into the same menu the HUD uses, then the model pill drops. Send is
// the last thing standing.
describe('narrow tiles', () => {
  it('folds the voice controls into one menu without entering HUD mode', () => {
    renderControls({ foldVoice: true })

    expect(screen.getByLabelText('Voice')).toBeTruthy()
    expect(screen.queryByLabelText('Voice dictation')).toBeNull()
    expect(screen.queryByLabelText('Read replies aloud')).toBeNull()

    // Folding is a width decision, not the HUD: no exit affordance appears.
    expect(screen.queryByLabelText('Exit HUD mode')).toBeNull()
  })

  it('keeps Send at the tightest width, with everything else dropped', () => {
    renderControls({ foldVoice: true, minimal: true })

    expect(screen.getByLabelText('Send')).toBeTruthy()
    expect(screen.queryByLabelText('Voice')).toBeNull()
  })

  it('keeps Stop reachable mid-turn at the tightest width', () => {
    renderControls({ busy: true, busyAction: 'stop', foldVoice: true, hasComposerPayload: false, minimal: true })

    expect(screen.getByLabelText('Stop')).toBeTruthy()
  })
})

describe('ComposerControls Gemini screen sharing', () => {
  it('offers sharing during a call and shows a visible status with immediate stop', () => {
    const onStart = vi.fn()
    const onStop = vi.fn()
    const conversation = {
      active: true,
      levelStore: atom(0),
      muted: false,
      onEnd: vi.fn(),
      onStart: vi.fn(),
      onStopTurn: vi.fn(),
      onToggleMute: vi.fn(),
      status: 'listening' as const
    }
    const view = renderControls({
      conversation: { ...conversation, screenShare: { active: false, available: true, onStart, onStop } }
    })
    fireEvent.click(screen.getByRole('button', { name: 'Share screen with Gemini' }))
    expect(onStart).toHaveBeenCalledTimes(1)

    view.rerender(
      <I18nProvider configClient={null} initialLocale="en">
        <ComposerControls
          autoSpeak={false}
          busy={false}
          busyAction="stop"
          canSubmit={true}
          conversation={{ ...conversation, screenShare: { active: true, available: true, onStart, onStop } }}
          disabled={false}
          hasComposerPayload={true}
          onDictate={vi.fn()}
          onQueue={vi.fn()}
          onToggleAutoSpeak={vi.fn()}
          state={state}
          voiceStatus="idle"
        />
      </I18nProvider>
    )
    expect(screen.getByText('Sharing your screen with Gemini')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Stop sharing' }))
    expect(onStop).toHaveBeenCalledTimes(1)
  })
})

describe('ComposerControls shortcut tooltips', () => {
  it('labels busy Send with the effective configured action', async () => {
    renderControls({ busy: true, busyAction: 'steer' })

    await expectShortcutTooltip('Steer the current run', '↵')
  })

  // A reply paused for its continuation holds a send in the queue, even while the
  // backend restarts and the composer is otherwise disabled.
  it('keeps Send usable while disabled when a send would be held for a paused reply', () => {
    renderControls({ disabled: true, sendWhileDisabled: true })

    expect((screen.getByLabelText('Send') as HTMLButtonElement).disabled).toBe(false)
  })

  it('disables Send while disabled otherwise', () => {
    renderControls({ disabled: true })

    expect((screen.getByLabelText('Send') as HTMLButtonElement).disabled).toBe(true)
  })

  it('shows Stop only when the composer is empty mid-turn', async () => {
    renderControls({ busy: true, busyAction: 'stop', canSubmit: true, hasComposerPayload: false })

    await expectShortcutTooltip('Stop', '↵')
  })

  it('answers a waiting classic setup card with Send and offers no Queue', () => {
    renderControls({ busy: true, busyAction: 'queue', cardWaiting: true, hasComposerPayload: true })

    expect(screen.getByLabelText('Send')).toBeTruthy()
    expect(screen.queryByLabelText('Stop')).toBeNull()
    expect(screen.queryByLabelText('Queue message')).toBeNull()
  })

  it('keeps Stop enabled while a classic setup card waits and the draft is empty', () => {
    renderControls({ busy: true, busyAction: 'stop', canSubmit: true, cardWaiting: true, hasComposerPayload: false })

    expect(screen.getByLabelText('Stop').hasAttribute('disabled')).toBe(false)
  })

  it('shows Ctrl+Enter for Queue as the secondary mid-turn action', async () => {
    renderControls({ busy: true, busyAction: 'interrupt' })

    await expectShortcutTooltip('Queue message', 'Ctrl+↵')
  })

  it('hides Queue while idle even if the composer has a payload', () => {
    renderControls({ busy: false, busyAction: 'queue', hasComposerPayload: true })

    expect(screen.queryByLabelText('Queue message')).toBeNull()
    expect(screen.getByLabelText('Send')).toBeTruthy()
  })
})

describe('redesigned composer footer', () => {
  it('keeps an empty Send disabled and voice conversation available through the mic menu', () => {
    const onStart = vi.fn()
    renderControls({
      canSubmit: false,
      hasComposerPayload: false,
      minimal: true,
      redesigned: true,
      conversation: {
        active: false,
        levelStore: atom(0),
        muted: false,
        onEnd: vi.fn(),
        onStart,
        onStopTurn: vi.fn(),
        onToggleMute: vi.fn(),
        status: 'idle'
      }
    })

    expect((screen.getByRole('button', { name: 'Send' }) as HTMLButtonElement).disabled).toBe(true)
    fireEvent.pointerDown(screen.getByRole('button', { name: 'Voice' }), { button: 0, ctrlKey: false })
    fireEvent.click(screen.getByRole('menuitem', { name: 'Start voice conversation' }))
    expect(onStart).toHaveBeenCalledTimes(1)
  })

  it('keeps queue separate from submit and exposes Stop when the draft empties', () => {
    const onQueue = vi.fn()
    renderControls({ busy: true, busyAction: 'interrupt', onQueue, redesigned: true })
    fireEvent.click(screen.getByRole('button', { name: 'Queue message' }))
    expect(onQueue).toHaveBeenCalledTimes(1)
    expect(screen.getByRole('button', { name: 'Redirect the current run' }).getAttribute('type')).toBe('submit')
    cleanup()

    renderControls({ busy: true, hasComposerPayload: false, minimal: true, redesigned: true })
    expect(screen.getByRole('button', { name: 'Stop' }).getAttribute('type')).toBe('submit')
    expect((screen.getByRole('button', { name: 'Stop' }) as HTMLButtonElement).disabled).toBe(false)
  })
})

describe('wake-word ear visibility', () => {
  afterEach(() => {
    resetWakeWordState()
  })

  // The ear lives in the mic's fan now: hover the mic to reach it.
  const findEar = async () => {
    fireEvent.pointerEnter(screen.getByLabelText('Voice dictation').parentElement!)

    return screen.findByLabelText('Wake word "hey hermes"')
  }

  it('stays reachable during a busy agent turn', async () => {
    applyWakeStatus({ available: true, enabled: true, listening: true, phrase: 'hey hermes' })
    renderControls({ busy: true, busyAction: 'stop' })

    expect((await findEar()).getAttribute('aria-pressed')).toBe('true')
  })

  it('stays reachable (enabled in config) even when a start was refused', async () => {
    applyWakeStatus({ available: true, enabled: true, listening: false, phrase: 'hey hermes' })
    // Transient refusal marks available false but enabled keeps it mounted.
    applyWakeStartResult({ hint: 'mic busy', reason: 'unavailable', started: false })
    renderControls()

    expect((await findEar()).getAttribute('aria-pressed')).toBe('false')
  })

  it('stays reachable (never hides) even when unavailable and not enabled', async () => {
    applyWakeStatus({ available: false, enabled: false, listening: false, phrase: 'hey hermes' })
    applyWakeStartResult({ hint: 'run `hermes tools` (Voice section)', reason: 'unavailable', started: false })
    renderControls()

    // The ear ALWAYS shows so the user can click to enable; a refused start
    // never hides the control.
    expect(((await findEar()) as HTMLButtonElement).disabled).toBe(false)
  })

  it('shows a disabled paused ear inside the voice-conversation pill', () => {
    applyWakeStatus({ available: true, enabled: true, listening: true, phrase: 'hey hermes' })
    renderControls({
      conversation: {
        active: true,
        levelStore: atom(0),
        muted: false,
        onEnd: vi.fn(),
        onStart: vi.fn(),
        onStopTurn: vi.fn(),
        onToggleMute: vi.fn(),
        status: 'listening'
      }
    })

    const ear = screen.getByLabelText('Wake word: "hey hermes" — paused during voice chat')
    expect((ear as HTMLButtonElement).disabled).toBe(true)
  })
})
