// @vitest-environment jsdom
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { act, cleanup, render } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $botMeta } from '@/plugins/hermes-bots/data'
import { $fleetRoster } from '@/store/fleet-roster'
import { $activeGatewayProfile, $newChatRoute, $profiles } from '@/store/profile'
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
  $newChatRoute.set(null)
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

  it('shows a Portal-renamed agent title held in $botMeta', () => {
    $botMeta.set({ 'local::default': { title: 'Nova' } } as never)

    const view = renderComposer({}, 'default')

    expect(placeholderText(view.container)).toBe('Ask Nova anything')
  })

  it('does not name a local default chat from another machine, connected or not', () => {
    const jarvis = [{ bot_title: 'Jarvis', is_default: true, name: 'default' }] as typeof $profiles.value

    // The unscoped record an older single-machine install left behind.
    $botMeta.set({ default: { title: 'Jarvis' }, 'remote-1::default': { title: 'Jarvis' } })
    $profiles.set([{ display_name: 'Alan', is_default: true, name: 'default' }] as typeof $profiles.value)
    $fleetRoster.set({
      agents: [
        { connectionId: 'remote-1', profile: 'default', profileMetadata: { title: 'Jarvis' } },
        { connectionId: 'local', profile: 'default', profileMetadata: { display_name: 'Alan' } }
      ],
      primaryConnectionId: 'local',
      sources: []
    } as never)

    const view = renderComposer({ connectionId: 'local', profile: 'default' })

    expect(placeholderText(view.container)).toBe('Ask Alan anything')

    act(() => {
      setConnection({ connectionId: 'remote-1', mode: 'remote' } as never)
      $profiles.set(jarvis)
    })
    expect(placeholderText(view.container)).toBe('Ask Alan anything')

    // A dropped descriptor leaves the remote's list on screen, and an unknown name is the general one.
    act(() => setConnection(null))
    expect(placeholderText(view.container)).toBe('Ask Alan anything')
    act(() => $fleetRoster.set(null))
    expect(placeholderText(view.container)).toBe('Ask Hermes anything')
  })

  it('names the machine a new chat was just pinned to when both agents are called default', () => {
    $botMeta.set({ 'local::default': { title: 'Alan' }, 'remote-1::default': { title: 'Jarvis' } })
    $newChatRoute.set({ connectionId: 'remote-1', profile: 'default' })

    const view = renderComposer({})

    expect(placeholderText(view.container)).toBe('Ask Jarvis anything')
    act(() => $newChatRoute.set({ connectionId: 'local', profile: 'default' }))
    expect(placeholderText(view.container)).toBe('Ask Alan anything')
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
