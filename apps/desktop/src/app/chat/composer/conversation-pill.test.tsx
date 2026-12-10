// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ChatBarState } from '@/app/chat/composer/types'
import { I18nProvider } from '@/i18n'

import { ComposerControls } from './controls'
import type { ConversationStatus } from './hooks/use-voice-conversation'

const order = vi.hoisted(() => [] as string[])

vi.mock('@/lib/haptics', () => ({ triggerHaptic: (kind: string) => order.push(`haptic:${kind}`) }))
vi.mock('./model-pill', () => ({ ModelPill: () => null }))

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { active: true, enabled: true }
}

type Conversation = React.ComponentProps<typeof ComposerControls>['conversation']

function renderPill(status: ConversationStatus, overrides: Partial<Conversation> = {}) {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <ComposerControls
        autoSpeak={false}
        busy={false}
        busyAction="stop"
        canSubmit={false}
        conversation={{
          active: true,
          levelStore: atom(0),
          muted: false,
          onEnd: vi.fn(),
          onStart: vi.fn(),
          onStopTurn: vi.fn(),
          onToggleMute: vi.fn(),
          status,
          ...overrides
        }}
        disabled={false}
        hasComposerPayload={false}
        onDictate={vi.fn()}
        onQueue={vi.fn()}
        onToggleAutoSpeak={vi.fn()}
        state={state}
        voiceStatus="idle"
      />
    </I18nProvider>
  )
}

const resumeButton = () => screen.queryByRole('button', { name: 'Tap to resume' })
const interruptButton = () => screen.queryByRole('button', { name: 'Interrupt' })
const stopButton = () => screen.queryByRole('button', { name: 'Stop listening and send' })

afterEach(() => {
  cleanup()
  order.length = 0
})

describe('conversation pill: Tap to resume', () => {
  it('shows only while the engine reports needsResume and has a resume action', () => {
    renderPill('listening', { onResume: vi.fn() })
    expect(resumeButton()).toBeNull()

    cleanup()
    renderPill('listening', { needsResume: false, onResume: vi.fn() })
    expect(resumeButton()).toBeNull()

    cleanup()
    renderPill('listening', { needsResume: true })
    expect(resumeButton()).toBeNull()

    cleanup()
    renderPill('listening', { needsResume: true, onResume: vi.fn() })
    expect(resumeButton()).not.toBeNull()
  })

  it('calls onResume inside the tap, before anything else, because iOS only unlocks audio there', () => {
    const onResume = vi.fn(() => void order.push('resume'))

    renderPill('listening', { needsResume: true, onResume })

    fireEvent.click(resumeButton() as HTMLElement)

    expect(onResume).toHaveBeenCalledTimes(1)
    expect(order[0]).toBe('resume')
  })
})

describe('conversation pill: Interrupt', () => {
  it('replaces Stop while the model is speaking and an interrupt action exists', () => {
    const onInterrupt = vi.fn()
    const onStopTurn = vi.fn()

    renderPill('speaking', { onInterrupt, onStopTurn })

    expect(stopButton()).toBeNull()

    fireEvent.click(interruptButton() as HTMLElement)

    expect(onInterrupt).toHaveBeenCalledTimes(1)
    expect(onStopTurn).not.toHaveBeenCalled()
  })

  it('does not show while listening: the ordinary Stop stays', () => {
    renderPill('listening', { onInterrupt: vi.fn() })

    expect(interruptButton()).toBeNull()
    expect(stopButton()).not.toBeNull()
  })

  it.each<ConversationStatus>(['idle', 'transcribing', 'thinking'])('does not show while %s', status => {
    renderPill(status, { onInterrupt: vi.fn() })

    expect(interruptButton()).toBeNull()
  })

  it('shows nothing extra while speaking when the engine cannot interrupt (chained)', () => {
    renderPill('speaking')

    expect(interruptButton()).toBeNull()
    expect(stopButton()).toBeNull()
    expect(screen.getByRole('button', { name: 'End voice conversation' })).not.toBeNull()
  })

  it('keeps resume and interrupt independent: both can show at once', () => {
    renderPill('speaking', { needsResume: true, onInterrupt: vi.fn(), onResume: vi.fn() })

    expect(resumeButton()).not.toBeNull()
    expect(interruptButton()).not.toBeNull()
  })
})

describe('conversation pill: paused audio', () => {
  it('hides Stop listening and announces neutral copy for an automatic pause, with no Resume button', () => {
    renderPill('listening', { paused: true })

    expect(stopButton()).toBeNull()
    expect(resumeButton()).toBeNull()
    expect(screen.getByText('Audio is paused.')).not.toBeNull()
    expect(screen.queryByText('The system paused audio. Tap to resume the voice chat.')).toBeNull()
    expect(screen.queryByText('Listening')).toBeNull()
  })

  it('hides Stop listening and offers the tap hint plus Resume for a gesture-required pause', () => {
    renderPill('listening', { needsResume: true, onResume: vi.fn() })

    expect(stopButton()).toBeNull()
    expect(resumeButton()).not.toBeNull()
    expect(screen.getByText('The system paused audio. Tap to resume the voice chat.')).not.toBeNull()
    expect(screen.queryByText('Listening')).toBeNull()
  })

  it('never tells the user to tap when needsResume has no onResume handler', () => {
    renderPill('listening', { needsResume: true })

    expect(resumeButton()).toBeNull()
    expect(screen.getByText('Audio is paused.')).not.toBeNull()
    expect(screen.queryByText('The system paused audio. Tap to resume the voice chat.')).toBeNull()
  })

  it('keeps Tap to resume while paused and the ordinary Stop once audio is back', () => {
    renderPill('listening', { needsResume: true, onResume: vi.fn(), paused: true })

    expect(resumeButton()).not.toBeNull()

    cleanup()
    renderPill('listening', { paused: false })

    expect(stopButton()).not.toBeNull()
    expect(screen.getByText('Listening')).not.toBeNull()
  })
})
