// @vitest-environment jsdom
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { cleanup, render } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $botMeta } from '@/plugins/hermes-bots/data'
import { $fleetRoster } from '@/store/fleet-roster'
import { $activeGatewayProfile, $profiles } from '@/store/profile'
import { setConnection } from '@/store/session'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'

import { PortalComposer } from './portal-composer'

function useRuntime() {
  return useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: false,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })
}

function ComposerHarness({ dictating = false, landing }: { dictating?: boolean; landing: boolean }) {
  const runtime = useRuntime()

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <ComposerScopeProvider value={MAIN_COMPOSER_SCOPE}>
            <PortalComposer
              announce={() => {}}
              attachments={[]}
              autoSpeak={false}
              busy={false}
              canSteer={false}
              canSubmit
              composing={false}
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
              dictation={{
                activity: {
                  elapsedSeconds: dictating ? 3 : 0,
                  levelStore: atom(dictating ? 0.4 : 0),
                  status: dictating ? 'recording' : 'idle'
                },
                cancel: vi.fn(),
                status: dictating ? 'recording' : 'idle',
                stop: vi.fn(),
                stopAndSend: vi.fn()
              }}
              disabled={false}
              editorRef={{ current: null }}
              hasComposerPayload={false}
              input={<div contentEditable data-slot="composer-rich-input" role="textbox" />}
              landing={landing}
              model={{
                canSwitch: false,
                model: 'm',
                provider: 'p',
                reasoningMenuContent: <div />,
                supportsReasoning: true
              }}
              onDictate={vi.fn()}
              onInsertText={vi.fn()}
              onOpenUrlDialog={vi.fn()}
              onQueue={vi.fn()}
              onStartConversation={vi.fn()}
              onStop={vi.fn()}
              onToggleAutoSpeak={vi.fn()}
              profile="default"
              queuedPrompts={[]}
              region={null}
              scopeKey="composer-landing"
            />
          </ComposerScopeProvider>
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

beforeEach(() => {
  $activeGatewayProfile.set('default')
  $profiles.set([{ is_default: true, name: 'default' }] as typeof $profiles.value)
  $botMeta.set({})
  $fleetRoster.set(null)
  setConnection({ connectionId: 'local', mode: 'local' } as never)
})

afterEach(() => {
  cleanup()
  $activeGatewayProfile.set('default')
  $profiles.set([])
  $botMeta.set({})
  $fleetRoster.set(null)
  setConnection(null)
})

describe('Portal composer landing layout', () => {
  it('marks the empty new-chat card as the taller landing layout with every control intact', () => {
    const view = render(<ComposerHarness landing />)
    const body = view.container.querySelector<HTMLElement>('.portal-composer-body')

    expect(body?.hasAttribute('data-landing')).toBe(true)
    // Every control survives the taller two-row card: +, model, effort, mic and the
    // circular Voice/Send primary all live in the card's action row.
    expect(view.container.querySelector("button[aria-label='Add files or links']")).toBeTruthy()
    expect(view.container.querySelector("[data-testid='model-pill']")).toBeTruthy()
    expect(view.container.querySelector("[data-testid='reasoning-pill']")).toBeTruthy()
    expect(view.container.querySelector("button[aria-label='Dictate']")).toBeTruthy()
    expect(view.container.querySelector('.portal-composer-talk')).toBeTruthy()
    // The agent-named resting prompt sits in the writing area.
    expect(
      view.container
        .querySelector('[data-slot="portal-composer-placeholder"]')
        ?.textContent?.replace(/\s+/g, ' ')
        .trim()
    ).toBe('Ask Hermes anything')
  })

  it('keeps a docked conversation on the compact single-row body', () => {
    const view = render(<ComposerHarness landing={false} />)
    const body = view.container.querySelector<HTMLElement>('.portal-composer-body')

    expect(body?.hasAttribute('data-landing')).toBe(false)
    expect(view.container.querySelector("button[aria-label='Add files or links']")).toBeTruthy()
    expect(view.container.querySelector('.portal-composer-talk')).toBeTruthy()
  })

  it('drops the landing card the moment dictation starts on the empty centered chat', () => {
    const view = render(<ComposerHarness dictating landing />)
    const body = view.container.querySelector<HTMLElement>('.portal-composer-body')

    // The tall landing marker stands down so the crisp 54px dictation strip owns the card.
    expect(body?.hasAttribute('data-landing')).toBe(false)
    expect(body?.hasAttribute('data-dictating')).toBe(true)
    expect(body?.hasAttribute('data-empty')).toBe(true)
    expect(view.container.querySelector('[data-slot="portal-dictation-strip"]')).toBeTruthy()
    expect(view.container.querySelector("button[aria-label='Cancel dictation']")).toBeTruthy()
  })
})
