import { act, cleanup, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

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
import { useComposerScope } from './composer/scope'
import { PRIMARY_SESSION_VIEW, SessionViewProvider } from './session-view'

import { ChatRuntimeBoundary } from '.'

function ScopeProbe() {
  const scope = useComposerScope()
  const agent = useAgentName(scope.profile, scope.connectionId)

  return (
    <div
      data-agent={agent}
      data-connection={scope.connectionId ?? ''}
      data-testid="scope"
    />
  )
}

function mountBoundary($storedId = atom<string | null>(null)) {
  const view = {
    ...PRIMARY_SESSION_VIEW,
    $messages,
    $runtimeId: atom<string | null>('runtime'),
    $storedId
  }

  render(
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
})
