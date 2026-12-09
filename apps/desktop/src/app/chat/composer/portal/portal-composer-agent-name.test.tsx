// @vitest-environment jsdom
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { act, cleanup, render } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { getProfiles } from '@/api/profiles'
import { I18nProvider } from '@/i18n'
import { $botMeta } from '@/plugins/hermes-bots/data'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import { $activeGatewayProfile, $profiles, $profilesByConnection, refreshProfiles } from '@/store/profile'
import { setConnection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { type ComposerScope, ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'

import { PortalComposer } from './portal-composer'

vi.mock('@/api/profiles', async importOriginal => ({
  ...(await importOriginal<typeof import('@/api/profiles')>()),
  getProfiles: vi.fn()
}))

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
  return container.querySelector('[data-slot="portal-composer-placeholder"]')?.textContent?.replace(/\s+/g, ' ').trim()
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
  $profilesByConnection.set(new Map())
  $connectionsRegistry.set(null)
  $botMeta.set({})
  $fleetRoster.set(null)
  setConnection(null)
  $shellChoice.set(null)
})

describe('Portal composer agent name (HADESK-586)', () => {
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

  it('does not name a local default chat from an unscoped Bot Mode title', () => {
    $connectionsRegistry.set({
      connections: [
        { id: 'local', kind: 'local' },
        { id: 'remote-1', kind: 'remote' }
      ]
    } as never)
    $profiles.set([{ display_name: 'Alan', is_default: true, name: 'default' }] as typeof $profiles.value)
    $botMeta.set({ default: { title: 'Jarvis' }, 'remote-1::default': { title: 'Jarvis' } })

    const view = renderComposer({ connectionId: 'local', profile: 'default' })

    expect(placeholderText(view.container)).toBe('Ask Alan anything')
  })

  it('keeps an existing legacy Bot Mode rename on a known sole-local installation', () => {
    $connectionsRegistry.set({ connections: [{ id: 'local', kind: 'local' }] } as never)
    const localProfiles = [{ display_name: 'Alan', is_default: true, name: 'default' }] as typeof $profiles.value
    $profiles.set(localProfiles)
    $profilesByConnection.set(new Map([['local', localProfiles]]))
    $botMeta.set({ default: { title: 'Nova' } })

    const view = renderComposer({ connectionId: 'local', profile: 'default' })

    expect(placeholderText(view.container)).toBe('Ask Nova anything')
    act(() => setConnection(null))
    expect(placeholderText(view.container)).toBe('Ask Nova anything')
  })

  it('keeps the scoped name of an unpinned local draft across a reconnect', () => {
    $connectionsRegistry.set({ connections: [{ id: 'local', kind: 'local' }] } as never)
    $profiles.set([{ display_name: 'Alan', name: 'default' }] as typeof $profiles.value)
    $botMeta.set({ 'local::default': { title: 'Nova' } })
    const view = renderComposer({})

    expect(placeholderText(view.container)).toBe('Ask Nova anything')
    act(() => setConnection(null))
    expect(placeholderText(view.container)).toBe('Ask Nova anything')
  })

  it('names the local default chat from its own profile while a remote gateway is active', () => {
    setConnection({ connectionId: 'remote-1', mode: 'remote' } as never)
    $profiles.set([{ bot_title: 'Jarvis', is_default: true, name: 'default' }] as typeof $profiles.value)
    $profilesByConnection.set(
      new Map([['local', [{ display_name: 'Alan', is_default: true, name: 'default' }] as typeof $profiles.value]])
    )

    const localScope = { ...MAIN_COMPOSER_SCOPE, connectionId: 'local', profile: 'default' }
    const view = renderComposer(localScope)

    expect(placeholderText(view.container)).toBe('Ask Alan anything')
    view.rerender(<ComposerHarness profile="default" scope={{ ...localScope, connectionId: 'remote-1' }} />)
    expect(placeholderText(view.container)).toBe('Ask Jarvis anything')
    view.rerender(<ComposerHarness profile="default" scope={localScope} />)
    expect(placeholderText(view.container)).toBe('Ask Alan anything')
    act(() => setConnection(null))
    expect(placeholderText(view.container)).toBe('Ask Alan anything')
    act(() => setConnection({ connectionId: 'remote-1', mode: 'remote' } as never))
    expect(placeholderText(view.container)).toBe('Ask Alan anything')
  })

  it('does not borrow the local rename for an environment-configured remote without a registry ID', () => {
    $connectionsRegistry.set({ connections: [{ id: 'local', kind: 'local' }] } as never)
    $botMeta.set({ default: { title: 'Local legacy title' }, 'local::default': { title: 'Alan' } })
    setConnection({ baseUrl: 'https://fixture.invalid', mode: 'remote' } as never)
    $profiles.set([{ bot_title: 'Jarvis', is_default: true, name: 'default' }] as typeof $profiles.value)

    const view = renderComposer({})

    expect(placeholderText(view.container)).toBe('Ask Jarvis anything')
    act(() => setConnection(null))
    expect(placeholderText(view.container)).toBe('Ask Jarvis anything')
  })

  it('does not reuse a bare remote title for a local chat when a legacy remote descriptor drops', () => {
    $connectionsRegistry.set({ connections: [{ id: 'local', kind: 'local' }] } as never)
    $profilesByConnection.set(
      new Map([['local', [{ display_name: 'Alan', name: 'default' }] as typeof $profiles.value]])
    )
    $botMeta.set({ default: { title: 'Jarvis' } })
    setConnection({ baseUrl: 'https://fixture.invalid', mode: 'remote' } as never)
    const view = renderComposer({ connectionId: 'local', profile: 'default' })

    expect(placeholderText(view.container)).toBe('Ask Alan anything')
    act(() => setConnection(null))
    expect(placeholderText(view.container)).toBe('Ask Alan anything')
  })

  it('uses a host-scoped rename for an ID-less plugin launcher', () => {
    setConnection({ baseUrl: 'https://fixture.invalid', launcher: 'plugin', mode: 'remote' } as never)
    $profiles.set([{ display_name: 'Alan', name: 'default' }] as typeof $profiles.value)
    $botMeta.set({ 'local::default': { title: 'Nova' } })

    expect(placeholderText(renderComposer({}).container)).toBe('Ask Nova anything')
  })

  it.each([{ title: 'Stale title' }, { display_name: 'Stale display name' }])(
    'prefers the live foreground profile over stale roster text %j',
    profileMetadata => {
      $profiles.set([{ display_name: 'Alan', name: 'default' }] as typeof $profiles.value)
      $fleetRoster.set({
        agents: [{ connectionId: 'local', connectionKind: 'local', profile: 'default', profileMetadata }],
        primaryConnectionId: 'local',
        sources: []
      } as never)

      expect(placeholderText(renderComposer({}).container)).toBe('Ask Alan anything')
    }
  )

  it('keeps the same scoped roster name as a gateway becomes active before its profile list loads', () => {
    $fleetRoster.set({
      agents: [
        { connectionId: 'remote-1', connectionKind: 'remote', profile: 'default', profileMetadata: { title: 'Jarvis' } }
      ],
      primaryConnectionId: 'local',
      sources: []
    } as never)

    const view = renderComposer({ connectionId: 'remote-1', profile: 'default' })

    expect(placeholderText(view.container)).toBe('Ask Jarvis anything')
    act(() => setConnection({ connectionId: 'remote-1', mode: 'remote' } as never))
    expect(placeholderText(view.container)).toBe('Ask Jarvis anything')
    act(() => $profiles.set([{ name: 'default' }] as typeof $profiles.value))
    expect(placeholderText(view.container)).toBe('Ask Jarvis anything')
    act(() => $profiles.set([{ bot_title: 'Updated remote title', name: 'default' }] as typeof $profiles.value))
    expect(placeholderText(view.container)).toBe('Ask Updated remote title anything')
  })

  it('keeps the roster title while foreground activation promotes an older cached profile list', () => {
    $profilesByConnection.set(
      new Map([['remote-1', [{ name: 'default', bot_title: 'Old' }] as typeof $profiles.value]])
    )
    $fleetRoster.set({
      agents: [
        { connectionId: 'remote-1', connectionKind: 'remote', profile: 'default', profileMetadata: { title: 'New' } }
      ],
      primaryConnectionId: 'local',
      sources: []
    } as never)
    const view = renderComposer({ connectionId: 'remote-1', profile: 'default' })

    expect(placeholderText(view.container)).toBe('Ask New anything')
    act(() => setConnection({ connectionId: 'remote-1', mode: 'remote' } as never))
    expect($profiles.get()[0]?.bot_title).toBe('Old')
    expect(placeholderText(view.container)).toBe('Ask New anything')
    act(() => $profiles.set([{ name: 'default', bot_title: 'New' }] as typeof $profiles.value))
    expect(placeholderText(view.container)).toBe('Ask New anything')
  })

  it('keeps the roster name through a partial refresh but honors a complete clear', async () => {
    $profiles.set([{ name: 'default', bot_title: 'Previous' }] as typeof $profiles.value)
    $fleetRoster.set({
      agents: [
        { connectionId: 'local', connectionKind: 'local', profile: 'default', profileMetadata: { title: 'Previous' } }
      ],
      primaryConnectionId: 'local',
      sources: []
    } as never)
    const view = renderComposer({})

    expect(placeholderText(view.container)).toBe('Ask Previous anything')
    // The directory-scan fallback reports bot_title but omits display_name.
    vi.mocked(getProfiles).mockResolvedValueOnce({
      profiles: [{ name: 'default', bot_title: '' }] as typeof $profiles.value
    })
    await act(async () => {
      await refreshProfiles()
    })
    expect(placeholderText(view.container)).toBe('Ask Previous anything')

    vi.mocked(getProfiles).mockResolvedValueOnce({
      profiles: [{ name: 'default', bot_title: '', display_name: '' }] as typeof $profiles.value
    })
    await act(async () => {
      await refreshProfiles()
    })
    expect(placeholderText(view.container)).toBe('Ask Hermes anything')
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
