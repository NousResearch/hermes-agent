import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ChatBarState } from '@/app/chat/composer/types'
import { type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import { I18nProvider } from '@/i18n'

import { ComposerControls } from './controls'

const tileView: SessionView = {
  kind: 'tile',
  $awaitingResponse: atom(false),
  $busy: atom(false),
  $cwd: atom(''),
  $fast: atom(false),
  $lastVisibleIsUser: atom(false),
  $messages: atom([]),
  $messagesEmpty: atom(true),
  $model: atom('claude-haiku-4-5'),
  $provider: atom('anthropic'),
  $reasoningEffort: atom('medium'),
  $reasoningEffortPending: atom(false),
  $reasoningEffortWire: atom('medium'),
  $runtimeId: atom('tile-runtime'),
  $storedId: atom('stored-tile'),
  $turnStartedAt: atom<number | null>(null)
}

const chatState = (model: Partial<ChatBarState['model']> = {}): ChatBarState => ({
  model: {
    canSwitch: true,
    model: 'claude-haiku-4-5',
    modelMenuContent: <div>model menu</div>,
    provider: 'anthropic',
    reasoningMenuContent: <div>effort menu</div>,
    ...model
  },
  tools: { enabled: false, label: '' },
  voice: { active: false, enabled: false }
})

function renderControls(state: ChatBarState) {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <SessionViewProvider value={tileView}>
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
        />
      </SessionViewProvider>
    </I18nProvider>
  )
}

afterEach(cleanup)

// The model menu already carries a per-model Effort submenu; the effort pill is
// the shortcut to the active model's level. Two chips with two carets read as
// two settings, so they render as one split control: "<model> · <effort> ▾",
// each half still its own keyboard-reachable menu trigger.
describe('composer model + effort control', () => {
  it('joins the model and effort triggers into one split chip with a single caret', () => {
    renderControls(chatState())

    const group = screen.getByTestId('model-effort-control')
    const effort = within(group).getByTestId('reasoning-pill')
    const model = within(group)
      .getAllByRole('button')
      .find(button => button !== effort)!

    expect(group.getAttribute('role')).toBe('group')
    expect(model.textContent).toContain('Haiku 4.5')
    expect(effort.textContent).toContain('Med')
    expect(group.querySelectorAll('svg')).toHaveLength(1)
    expect(effort.querySelector('svg')).toBeTruthy()
  })

  it('keeps each half its own keyboard-reachable menu', () => {
    renderControls(chatState())

    const group = screen.getByTestId('model-effort-control')
    const effort = within(group).getByTestId('reasoning-pill')

    effort.focus()
    fireEvent.keyDown(effort, { key: 'Enter' })
    expect(screen.getByText('effort menu')).toBeTruthy()
    expect(screen.queryByText('model menu')).toBeNull()
  })

  it('leaves the model chip with its own caret when the model has no effort control', () => {
    renderControls(chatState({ supportsReasoning: false }))

    expect(screen.queryByTestId('model-effort-control')).toBeNull()
    expect(screen.queryByTestId('reasoning-pill')).toBeNull()

    const model = screen.getByText('Haiku 4.5').closest('button')!

    expect(model.querySelectorAll('svg')).toHaveLength(1)
  })
})
