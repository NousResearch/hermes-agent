import { act, cleanup, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setFreeTierNotices } from '@/store/free-tier-notices'
import { $activeGatewayProfile, $activeProfile, $profiles } from '@/store/profile'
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
import { type ComposerScope, ComposerScopeProvider, MAIN_COMPOSER_SCOPE, useComposerScope } from './composer/scope'
import { useFreeTierChatOwner } from './free-tier-composer'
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
  const agent = useAgentName(scope.profile, scope.connectionId)

  return (
    <div
      data-agent={agent}
      data-connection={scope.connectionId ?? ''}
      data-profile={scope.profile ?? ''}
      data-profileonly={String(Boolean(scope.profileOnly))}
      data-testid="scope"
    />
  )
}

function NoticeProbe({ surfaceConnectionId }: { surfaceConnectionId?: null | string }) {
  const owner = useFreeTierChatOwner('stored-beta', surfaceConnectionId)

  return (
    <div
      data-connection={owner.ownerConnectionId ?? ''}
      data-readonly={String(owner.readOnly)}
      data-testid="notice"
    />
  )
}

type BoundaryOwner = { connectionId: string; profile: string }

function mountBoundary(
  $storedId = atom<string | null>(null),
  scope?: ComposerScope,
  routeOwner?: null | BoundaryOwner,
  surfaceConnectionId?: null | string
) {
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
        routeOwner={routeOwner}
        suppressMessages
      >
        <ScopeProbe />
      </ChatRuntimeBoundary>
      {surfaceConnectionId === undefined ? null : <NoticeProbe surfaceConnectionId={surfaceConnectionId} />}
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
    $profiles.set([
      { display_name: 'Alpha', is_default: false, name: 'alpha' },
      { display_name: 'Beta', is_default: false, name: 'beta' },
      { display_name: 'Remote Beta', is_default: false, name: 'remote-beta' }
    ] as never)
    $activeSessionId.set('runtime')
    $messages.set([])
    $sessions.set([makeSessionInfo({ id: 'stored-beta', message_count: 1, profile: 'beta' })])
    setConnection({ connectionId: 'local', mode: 'local' } as never)
    setFreeTierNotices([])
    vi.mocked(tileOwnerRoute).mockClear()
  })

  afterEach(() => {
    cleanup()
    $activeGatewayProfile.set('default')
    $activeProfile.set('default')
    $profiles.set([])
    $activeSessionId.set(null)
    $messages.set([])
    $sessions.set([])
    setConnection(null)
    setFreeTierNotices([])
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

  it('resolves one owner for the runtime and the notice when a local row shares the id', () => {
    // The collision: the list carries a local row for the same stored id, but
    // the surface was opened from a route that names a remote chat. Picking the
    // row here would gate the wrong chat's composer.
    $sessions.set([makeSessionInfo({ connection_id: 'local', id: 'stored-beta', profile: 'beta' })])
    $activeGatewayProfile.set('remote-beta')
    setConnection({ connectionId: 'remote', mode: 'remote' } as never)
    setFreeTierNotices([{ id: 'limit-local', placement: 'limit_card', title: 'Trial ended' }], 'local')

    mountBoundary(
      atom<string | null>('stored-beta'),
      undefined,
      { connectionId: 'remote', profile: 'remote-beta' },
      'remote'
    )

    expect(screen.getByTestId('scope').dataset.connection).toBe('remote')
    expect(screen.getByTestId('notice').dataset.connection).toBe('remote')
    // The local backend's limit card does not own this remote chat.
    expect(screen.getByTestId('notice').dataset.readonly).toBe('false')

    act(() => setFreeTierNotices([{ id: 'limit-remote', placement: 'limit_card', title: 'Trial ended' }], 'remote'))

    // A notice from the chat's own connection still owns it.
    expect(screen.getByTestId('notice').dataset.readonly).toBe('true')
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

  it('names the chat from the route owner when no list row or hint knows it yet', () => {
    // A chat opened from another profile keeps the active gateway profile.
    // Its route names that chat's owner before its row lands in the loaded
    // page — and a hidden chat never gets a row at all.
    $sessions.set([])
    mountBoundary(atom<string | null>('stored-beta'), undefined, { connectionId: 'local', profile: 'beta' })

    expect(screen.getByTestId('scope').dataset.connection).toBe('local')
    expect(screen.getByTestId('scope').dataset.profile).toBe('beta')
  })

  it('says when the owner is only a profile, never for an exact route or a hint', () => {
    const only = () => screen.getByTestId('scope').dataset.profileonly
    mountBoundary(atom<string | null>('stored-beta'))
    expect(only()).toBe('true')
    cleanup()

    mountBoundary(atom<string | null>('stored-beta'), undefined, { connectionId: 'local', profile: 'beta' })
    expect(only()).toBe('false')
    cleanup()

    setSessionOwnerHint('stored-beta', { connectionId: 'local', profile: 'beta' })
    mountBoundary(atom<string | null>('stored-beta'))
    expect(only()).toBe('false')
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
