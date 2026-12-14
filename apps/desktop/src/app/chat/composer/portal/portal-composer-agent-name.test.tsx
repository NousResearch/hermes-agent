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
import { $shellChoice } from '@/store/shell-variant'

import { type ComposerScope, ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'

import { PortalComposer } from './portal-composer'

function useRuntime() {
  return useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: false,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })
}

function ComposerHarness({ profile, scope }: { profile?: null | string; scope: ComposerScope }) {
  const runtime = useRuntime()

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <ComposerScopeProvider value={scope}>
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
                micLevelStore: atom(0),
                wordsStore: atom(''),
                muted: false,
                onEnd: vi.fn(),
                onStart: vi.fn(),
                onStopTurn: vi.fn(),
                onToggleMute: vi.fn(),
                status: 'idle'
              }}
              dictation={{
                activity: { elapsedSeconds: 0, levelStore: atom(0), status: 'idle' },
                cancel: vi.fn(),
                status: 'idle',
                stop: vi.fn(),
                stopAndSend: vi.fn()
              }}
              disabled={false}
              editorRef={{ current: null }}
              hasComposerPayload={false}
              input={<div contentEditable data-slot="composer-rich-input" role="textbox" />}
              model={{ canSwitch: false, model: 'm', provider: 'p' }}
              onDictate={vi.fn()}
              onInsertText={vi.fn()}
              onOpenUrlDialog={vi.fn()}
              onQueue={vi.fn()}
              onStartConversation={vi.fn()}
              onStop={vi.fn()}
              onToggleAutoSpeak={vi.fn()}
              profile={profile}
              queuedPrompts={[]}
              region={null}
              scopeKey="composer-agent-name"
            />
          </ComposerScopeProvider>
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

function renderComposer(scope: Partial<ComposerScope>, profile: null | string = 'default') {
  return render(<ComposerHarness profile={profile} scope={{ ...MAIN_COMPOSER_SCOPE, ...scope }} />)
}

function placeholderText(container: HTMLElement) {
  return container
    .querySelector('[data-slot="portal-composer-placeholder"]')
    ?.textContent?.replace(/\s+/g, ' ')
    .trim()
}

beforeEach(() => {
  $shellChoice.set(true)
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
  $shellChoice.set(null)
})

describe('Portal composer agent name (HADESK-586)', () => {
  it('re-names the placeholder the moment a new profile1 chat gives way to an existing profile2 chat', () => {
    $profiles.set([
      { display_name: 'Profile One', is_default: false, name: 'profile1' },
      { display_name: 'Profile Two', is_default: false, name: 'profile2' }
    ] as typeof $profiles.value)
    $activeGatewayProfile.set('profile1')

    const view = renderComposer({}, 'profile1')

    expect(placeholderText(view.container)).toBe('Ask Profile One anything')

    view.rerender(
      <ComposerHarness
        profile="profile1"
        scope={{ ...MAIN_COMPOSER_SCOPE, connectionId: 'local', profile: 'profile2' }}
      />
    )

    expect(placeholderText(view.container)).toBe('Ask Profile Two anything')
  })

  it('names the in-place Bot chat from its composer scope, not the active profile', () => {
    $profiles.set([
      { is_default: true, name: 'default' },
      { display_name: 'Research', is_default: false, name: 'research' }
    ] as typeof $profiles.value)

    const view = renderComposer({ connectionId: 'local', profile: 'research' }, 'default')

    expect(placeholderText(view.container)).toBe('Ask Research anything')
  })

  it('shows a Portal-renamed agent title held in $botMeta', () => {
    $botMeta.set({ 'local::default': { title: 'Nova' } } as never)

    const view = renderComposer({}, 'default')

    expect(placeholderText(view.container)).toBe('Ask Nova anything')
  })

  it('prefers the profile bot_title over its display name', () => {
    $profiles.set([
      { bot_title: 'Aria', display_name: 'Research', is_default: true, name: 'default' }
    ] as typeof $profiles.value)

    const view = renderComposer({}, 'default')

    expect(placeholderText(view.container)).toBe('Ask Aria anything')
  })

  it('names a cross-connection split tile from the fleet roster', () => {
    $profiles.set([{ display_name: 'Local Research', is_default: true, name: 'default' }] as typeof $profiles.value)
    $fleetRoster.set({
      agents: [
        {
          connectionId: 'remote-1',
          connectionKind: 'remote',
          connectionLabel: 'Homelab',
          handle: 'default',
          profile: 'research',
          profileMetadata: { display_name: 'Remote Research' }
        }
      ],
      primaryConnectionId: 'local',
      sources: []
    } as never)

    const view = renderComposer({ connectionId: 'remote-1', profile: 'research' }, 'default')

    expect(placeholderText(view.container)).toBe('Ask Remote Research anything')
  })
})
