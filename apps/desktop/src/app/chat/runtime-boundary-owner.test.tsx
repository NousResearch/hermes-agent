import { useStore } from '@nanostores/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { CronUndoAction } from '@/components/assistant-ui/tool/cron-undo'
import { createClientSessionState } from '@/lib/chat-runtime'
import { setFreeTierNotices } from '@/store/free-tier-notices'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $activeGatewayProfile, $activeProfile, $profiles } from '@/store/profile'
import {
  $activeSessionId,
  $messages,
  $sessions,
  _resetSessionOwnerHintsForTests,
  setConnection,
  setSessionOwnerHint
} from '@/store/session'
import type { SessionOwnerScope } from '@/store/session-request-router'
import { $sessionStates } from '@/store/session-states'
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
    <div data-connection={owner.ownerConnectionId ?? ''} data-readonly={String(owner.readOnly)} data-testid="notice" />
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

  describe('a chat no list, route or hint names: archived, or a delegate child, opened by id', () => {
    const LOCAL_JOB = '0a1b2c3d4e5f'
    const api = vi.fn(async (request: { method?: string; path: string }): Promise<unknown> =>
      request.method === 'DELETE' ? { ok: true } : request.path.startsWith('/api/cron/jobs?') ? [{ id: LOCAL_JOB }] : {}
    )
    const deletes = () => api.mock.calls.map(([request]) => request).filter(request => request.method === 'DELETE')

    const mountUndo = (
      owner: SessionOwnerScope,
      { routeOwner, scope }: { routeOwner?: BoundaryOwner; scope?: ComposerScope } = {}
    ) => {
      const queryClient = new QueryClient()
      const $rows = atom(true)
      const view = { ...PRIMARY_SESSION_VIEW, $messages, $runtimeId: atom('runtime'), $storedId: atom('stored-1') }
      $sessionStates.set({ runtime: { ...createClientSessionState('stored-1'), owner } })

      const Rows = () => (useStore($rows) ? <CronUndoAction jobId={LOCAL_JOB} /> : null)

      const chat = (
        <SessionViewProvider value={view as never}>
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
            <Rows />
          </ChatRuntimeBoundary>
        </SessionViewProvider>
      )

      render(
        <QueryClientProvider client={queryClient}>
          {scope ? <ComposerScopeProvider value={scope}>{chat}</ComposerScopeProvider> : chat}
        </QueryClientProvider>
      )

      return $rows
    }

    /** The agent "+" on Studio: a new tile there takes the foreground, and its copy of this chat may be known. */
    const focusStudio = (copyKnown: boolean) =>
      act(() => {
        $activeGatewayProfile.set('beta')
        setConnection({ connectionId: 'studio', mode: 'remote', registryScoped: true } as never)

        if (copyKnown) {
          setSessionOwnerHint('stored-1', { connectionId: 'studio', profile: 'beta' })
        }
      })

    beforeEach(() => {
      api.mockClear()
      vi.stubGlobal('hermesDesktop', { api, connections: { list: vi.fn() } })
      $primaryGatewayRoute.set({ connectionId: 'local', mode: 'local' })
      $sessions.set([])
    })

    afterEach(() => {
      vi.unstubAllGlobals()
      $sessionStates.set({})
      $primaryGatewayRoute.set({ connectionId: null, mode: null })
      _resetSessionOwnerHintsForTests({ storage: true })
    })

    it.each<[string, SessionOwnerScope, string | undefined, boolean]>([
      ['a bare profile', 'beta', undefined, false],
      ['a bare profile, its copy known on the focused machine', 'beta', undefined, true],
      ['an exact route', { connectionId: 'laptop', profile: 'beta' }, 'laptop', true]
    ])(
      'Undo stays on the resumed owner after another machine takes focus: %s',
      async (_what, owner, sent, copyKnown) => {
        const $rows = mountUndo(owner)
        focusStudio(copyKnown)
        act(() => $rows.set(false))
        act(() => $rows.set(true))
        fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
        await waitFor(() => expect(screen.getByText('Removed')).toBeTruthy())

        expect(deletes()).toHaveLength(1)
        expect(deletes()[0]).toMatchObject({ profile: 'beta' })
        expect((deletes()[0] as { connectionId?: string }).connectionId).toBe(sent)
        // Only this chat's job store was read: no session lookup, nothing on the focused machine.
        expect(api.mock.calls.every(([request]) => request.path.startsWith('/api/cron/jobs'))).toBe(true)
        expect(api.mock.calls.every(([request]) => (request as { connectionId?: string }).connectionId === sent)).toBe(
          true
        )
      }
    )

    it('keeps the opened route ahead of the resumed owner, and the resumed owner ahead of a tile guess', () => {
      const scope = () => ({ ...screen.getByTestId('scope').dataset })
      mountUndo('beta', { routeOwner: { connectionId: 'studio', profile: 'alpha' } })
      expect(scope()).toMatchObject({ connection: 'studio', profile: 'alpha', profileonly: 'false' })
      cleanup()

      mountUndo('beta', {
        scope: { ...MAIN_COMPOSER_SCOPE, connectionId: 'studio', profile: 'alpha', target: 'tile:t1' }
      })
      expect(scope()).toMatchObject({ connection: 'local', profile: 'beta', profileonly: 'true' })
    })

    it('never uses the owner of another chat still bound to the surface', () => {
      mountUndo('beta')
      act(() => $sessionStates.set({ runtime: { ...createClientSessionState('stored-other'), owner: 'beta' } }))
      expect(screen.getByTestId('scope').dataset.profile).toBe('')
    })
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
