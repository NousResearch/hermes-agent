import { act, cleanup, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { upsertOptimisticSession } from '@/app/session/hooks/use-session-actions/utils'
import { $botMeta } from '@/plugins/hermes-bots/data'
import { $activeGatewayProfile, $activeProfile, $newChatRoute, $profiles, pinNewChatRoute } from '@/store/profile'
import {
  $activeSessionId,
  $messages,
  $sessions,
  _resetSessionOwnerHintsForTests,
  setConnection,
  setSessionOwnerHint
} from '@/store/session'
import { makeSessionInfo } from '@/test/session-info'

import { useAgentName } from './composer/portal/portal-voice-strip'
import {
  composerDisplayOwner,
  type ComposerScope,
  ComposerScopeProvider,
  MAIN_COMPOSER_SCOPE,
  useComposerScope
} from './composer/scope'
import type * as SessionTileOwner from './session-tile-owner'
import { tileOwnerRoute } from './session-tile-owner'
import { PRIMARY_SESSION_VIEW, SessionViewProvider } from './session-view'

import { ChatRuntimeBoundary } from '.'

vi.mock('./session-tile-owner', async importOriginal => {
  const actual = await importOriginal<typeof SessionTileOwner>()

  return { ...actual, tileOwnerRoute: vi.fn(actual.tileOwnerRoute) }
})

function ScopeProbe() {
  const scope = useComposerScope()
  const display = composerDisplayOwner(scope)
  const agent = useAgentName(display.profile, display.connectionId)

  return (
    <div
      data-agent={agent}
      data-connection={scope.connectionId ?? ''}
      data-profile={scope.profile ?? ''}
      data-testid="scope"
    />
  )
}

function mountBoundary($storedId = atom<string | null>(null), scope?: ComposerScope) {
  const view = {
    ...PRIMARY_SESSION_VIEW,
    $messages,
    $runtimeId: atom<string | null>('runtime'),
    $storedId
  }

  const boundary = (
    <SessionViewProvider value={view}>
      <ChatRuntimeBoundary
        busy={false}
        onCancel={vi.fn()}
        onEdit={vi.fn()}
        onReload={vi.fn()}
        onThreadMessagesChange={vi.fn()}
        suppressMessages
      >
        <ScopeProbe />
      </ChatRuntimeBoundary>
    </SessionViewProvider>
  )

  render(scope ? <ComposerScopeProvider value={scope}>{boundary}</ComposerScopeProvider> : boundary)
}

function streamFlushes(count: number) {
  for (let index = 0; index < count; index += 1) {
    act(() => $messages.set([{ id: `m${index}`, parts: [], role: 'assistant' }] as never))
  }
}

describe('ChatRuntimeBoundary session owner scope', () => {
  beforeEach(() => {
    _resetSessionOwnerHintsForTests({ storage: true })
    $activeGatewayProfile.set('alpha')
    $activeProfile.set('alpha')
    setConnection({ connectionId: 'local', mode: 'local' } as never)
    $profiles.set([
      { display_name: 'Alpha', is_default: false, name: 'alpha' },
      { display_name: 'Beta', is_default: false, name: 'beta' },
      { display_name: 'Remote Beta', is_default: false, name: 'remote-beta' }
    ] as never)
    $activeSessionId.set('runtime')
    $messages.set([])
    $sessions.set([makeSessionInfo({ id: 'stored-beta', message_count: 1, profile: 'beta' })])
    vi.mocked(tileOwnerRoute).mockClear()
  })

  afterEach(() => {
    cleanup()
    $activeGatewayProfile.set('default')
    $activeProfile.set('default')
    $profiles.set([])
    $newChatRoute.set(null)
    $botMeta.set({})
    $activeSessionId.set(null)
    $messages.set([])
    $sessions.set([])
    setConnection(null)
  })

  it('names one mounted chat surface through a draft-to-stored round trip', () => {
    const $storedId = atom<string | null>(null)
    mountBoundary($storedId)

    expect(screen.getByTestId('scope').dataset.agent).toBe('Alpha')

    act(() => $storedId.set('stored-beta'))

    expect(screen.getByTestId('scope').dataset.agent).toBe('Beta')

    act(() => $storedId.set(null))

    expect(screen.getByTestId('scope').dataset.agent).toBe('Alpha')
  })

  it('names a pinned draft for its target before the gateway becomes active', () => {
    $botMeta.set({ 'local::default': { title: 'Alan' }, 'remote-1::default': { title: 'Jarvis' } })
    pinNewChatRoute({ connectionId: 'remote-1', profile: 'default' })

    mountBoundary()

    expect(screen.getByTestId('scope').dataset.agent).toBe('Jarvis')
  })

  it('names a pinned draft for the listed profile, not its remote backend alias', () => {
    $botMeta.set({ 'remote-1::default': { title: 'Jarvis' }, 'remote-1::research': { title: 'Nova' } })
    pinNewChatRoute({ connectionId: 'remote-1', profile: 'research', targetProfile: 'default' })

    mountBoundary()

    const { dataset } = screen.getByTestId('scope')
    expect(dataset.agent).toBe('Nova')
    expect(dataset.profile).toBe('')
    expect(dataset.connection).toBe('')
    expect($newChatRoute.get()?.targetProfile).toBe('default')
  })

  it('keeps the listed name when a pinned draft becomes a stored chat', () => {
    $botMeta.set({ 'remote-1::default': { title: 'Jarvis' }, 'remote-1::research': { title: 'Nova' } })
    const route = pinNewChatRoute({ connectionId: 'remote-1', profile: 'research', targetProfile: 'default' })
    const $storedId = atom<string | null>(null)
    mountBoundary($storedId)
    expect(screen.getByTestId('scope').dataset.agent).toBe('Nova')

    act(() => {
      setConnection({ connectionId: 'remote-1', mode: 'remote' } as never)
      $activeGatewayProfile.set('research')
      setSessionOwnerHint('stored-research', route)
      $newChatRoute.set(null)
      $storedId.set('stored-research')
    })

    const { dataset } = screen.getByTestId('scope')
    expect(dataset.agent).toBe('Nova')
    expect(dataset.connection).toBe('remote-1')
    expect(dataset.profile).toBe('default')
  })

  it('keeps the listed name when the first send creates a chat on a background gateway', () => {
    $botMeta.set({ 'remote-1::default': { title: 'Jarvis' }, 'remote-1::research': { title: 'Nova' } })
    const route = pinNewChatRoute({ connectionId: 'remote-1', profile: 'research', targetProfile: 'default' })
    const $storedId = atom<string | null>(null)
    mountBoundary($storedId)
    expect(screen.getByTestId('scope').dataset.agent).toBe('Nova')

    act(() => {
      upsertOptimisticSession({} as never, 'stored-background', null, null, null, undefined, route)
      setSessionOwnerHint('stored-background', {
        connectionId: 'remote-2',
        profile: 'unrelated',
        targetProfile: 'default'
      })
      $newChatRoute.set(null)
      $storedId.set('stored-background')
    })

    const { dataset } = screen.getByTestId('scope')
    expect(dataset.agent).toBe('Nova')
    expect(dataset.connection).toBe('remote-1')
    expect(dataset.profile).toBe('default')

    act(() => {
      setSessionOwnerHint('stored-background', {
        connectionId: 'remote-1',
        profile: 'another-alias',
        targetProfile: 'default'
      })
    })
    expect(screen.getByTestId('scope').dataset.agent).toBe('Jarvis')
  })

  it('keeps an unlisted chat on the scoped owner hint', () => {
    setSessionOwnerHint('stored-unlisted', { connectionId: 'local', profile: 'beta' })
    mountBoundary(atom<string | null>('stored-unlisted'))

    expect(screen.getByTestId('scope').dataset.agent).toBe('Beta')
  })

  it('keeps a scoped owner hint ahead of a same-id row from another connection', () => {
    setSessionOwnerHint('stored-beta', { connectionId: 'remote', profile: 'remote-beta' })
    $sessions.set([makeSessionInfo({ connection_id: 'local', id: 'stored-beta', profile: 'beta' })])
    $activeGatewayProfile.set('remote-beta')
    setConnection({ connectionId: 'remote', mode: 'remote' } as never)
    mountBoundary(atom<string | null>('stored-beta'))

    expect(screen.getByTestId('scope').dataset.connection).toBe('remote')
    expect(screen.getByTestId('scope').dataset.agent).toBe('remote-beta')
  })

  it('does not repeat the owner lookup on streaming flushes', () => {
    mountBoundary(atom<string | null>('stored-beta'))
    const lookups = vi.mocked(tileOwnerRoute).mock.calls.length

    expect(screen.getByTestId('scope').dataset.profile).toBe('beta')

    streamFlushes(5)

    expect(vi.mocked(tileOwnerRoute).mock.calls.length).toBe(lookups)
    expect(screen.getByTestId('scope').dataset.profile).toBe('beta')
  })

  it('re-resolves the owner when the session lists change', () => {
    mountBoundary(atom<string | null>('stored-beta'))

    act(() => $sessions.set([makeSessionInfo({ id: 'stored-beta', message_count: 1, profile: 'alpha' })]))

    expect(screen.getByTestId('scope').dataset.profile).toBe('alpha')
  })

  it('skips the owner lookup for a tile whose scope already names its agent', () => {
    mountBoundary(atom<string | null>('stored-beta'), {
      ...MAIN_COMPOSER_SCOPE,
      connectionId: 'local',
      profile: 'remote-beta',
      target: 'tile:t1'
    })

    streamFlushes(3)

    expect(screen.getByTestId('scope').dataset.profile).toBe('remote-beta')
    expect(tileOwnerRoute).not.toHaveBeenCalled()
  })
})
