// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { makeSessionInfo } from '@/test/session-info'

import { profileScopeForSessionOwner } from './session-request-router'

/**
 * Hidden canonical bot chats are parked on the unlisted owner-row atom, and
 * their owner hint is recorded on the compression-lineage tip that was opened.
 * Focused-agent and session RPC owner resolution must follow that trusted host
 * lineage evidence without inventing lineage or borrowing the active profile.
 */

const hiddenBot = (id: string, root: string, profile: string, connectionId?: string) =>
  makeSessionInfo({
    id,
    _lineage_ids: [root, id],
    _lineage_root_id: root,
    hidden: true,
    profile,
    title: 'Bot Chat',
    ...(connectionId ? { connection_id: connectionId } : {})
  })

beforeEach(() => {
  window.localStorage.clear()
  vi.resetModules()
})

afterEach(() => {
  vi.resetModules()
})

async function setup() {
  const session = await import('@/store/session')
  const focused = await import('@/store/focused-agent')
  const states = await import('@/store/session-states')
  const dispatcher = await import('@/app/contrib/session-rpc-dispatcher')

  session.$sessions.set([])
  session.$cronSessions.set([])
  session.$messagingSessions.set([])
  session.$unlistedSessionOwnerRows.set([])
  session.$selectedStoredSessionId.set(null)
  session.setConnection({ mode: 'local' } as never)
  session._resetSessionOwnerHintsForTests({ storage: true })
  states.$sessionTiles.set([])

  return { dispatcher, focused, session, states }
}

describe('focused owner for hidden bot chats', () => {
  it('resolves a restored canonical hidden chat from trusted row lineage and the persisted tip hint', async () => {
    const { dispatcher, focused, session, states } = await setup()
    const row = hiddenBot('tip-ops', 'root-ops', 'ops')

    session.$unlistedSessionOwnerRows.set([row])
    session.setSessionOwnerHint('tip-ops', { connectionId: 'local', mode: 'local', profile: 'ops' })
    session.$selectedStoredSessionId.set('root-ops')

    expect(focused.$focusedAgentOwner.get()).toEqual({ connectionId: 'local', profile: 'ops' })
    expect(focused.$focusedAgentProfile.get()).toBe('ops')
    expect(states.knownOwnerForSession('root-ops')).toEqual({ connectionId: 'local', mode: 'local', profile: 'ops' })
    expect(dispatcher.sessionRpcOwner('root-ops')).toEqual({ connectionId: 'local', mode: 'local', profile: 'ops' })
    expect(profileScopeForSessionOwner(dispatcher.sessionRpcOwner('root-ops'))).toEqual({
      connectionId: 'local',
      profile: 'ops'
    })
  })

  it('keeps the focused owner and request route on the switched-back hidden chat', async () => {
    const { dispatcher, focused, session, states } = await setup()

    session.$unlistedSessionOwnerRows.set([
      hiddenBot('tip-alpha', 'root-alpha', 'alpha'),
      hiddenBot('tip-beta', 'root-beta', 'beta')
    ])
    session.setSessionOwnerHint('tip-alpha', { connectionId: 'local', mode: 'local', profile: 'alpha' })
    session.setSessionOwnerHint('tip-beta', { connectionId: 'local', mode: 'local', profile: 'beta' })

    session.$selectedStoredSessionId.set('root-alpha')
    expect(focused.$focusedAgentOwner.get()).toEqual({ connectionId: 'local', profile: 'alpha' })

    session.$selectedStoredSessionId.set('root-beta')
    expect(focused.$focusedAgentOwner.get()).toEqual({ connectionId: 'local', profile: 'beta' })
    expect(dispatcher.sessionRpcOwner('root-beta')).toEqual({ connectionId: 'local', mode: 'local', profile: 'beta' })

    session.$selectedStoredSessionId.set('root-alpha')
    expect(focused.$focusedAgentOwner.get()).toEqual({ connectionId: 'local', profile: 'alpha' })
    expect(focused.$focusedAgentProfile.get()).toBe('alpha')
    expect(states.knownOwnerForSession('root-alpha')).toEqual({ connectionId: 'local', mode: 'local', profile: 'alpha' })
    expect(dispatcher.sessionRpcOwner('root-alpha')).toEqual({ connectionId: 'local', mode: 'local', profile: 'alpha' })
  })

  it('preserves a foreign connection route from lineage evidence instead of coercing it to local', async () => {
    const { dispatcher, focused, session, states } = await setup()

    session.$unlistedSessionOwnerRows.set([hiddenBot('tip-remote', 'root-remote', 'worker')])
    session.setSessionOwnerHint('tip-remote', {
      connectionId: 'remote-b',
      mode: 'remote',
      profile: 'worker',
      targetProfile: 'backend-worker'
    })
    session.$selectedStoredSessionId.set('root-remote')

    expect(focused.$focusedAgentOwner.get()).toEqual({ connectionId: 'remote-b', profile: 'worker' })
    expect(states.knownOwnerForSession('root-remote')).toEqual({
      connectionId: 'remote-b',
      mode: 'remote',
      profile: 'worker',
      targetProfile: 'backend-worker'
    })
    expect(dispatcher.sessionRpcOwner('root-remote')).toEqual({
      connectionId: 'remote-b',
      mode: 'remote',
      profile: 'worker',
      targetProfile: 'backend-worker'
    })
    expect(profileScopeForSessionOwner(dispatcher.sessionRpcOwner('root-remote'))).toEqual({
      connectionId: 'remote-b',
      profile: 'backend-worker'
    })
  })

  it('fails closed when lineage aliases carry conflicting owner hints', async () => {
    const { dispatcher, focused, session, states } = await setup()

    session.$unlistedSessionOwnerRows.set([hiddenBot('tip-conflict', 'root-conflict', 'alpha')])
    session.setSessionOwnerHint('root-conflict', { connectionId: 'local', mode: 'local', profile: 'alpha' })
    session.setSessionOwnerHint('tip-conflict', { connectionId: 'local', mode: 'local', profile: 'beta' })
    session.$selectedStoredSessionId.set('root-conflict')

    expect(focused.$focusedAgentOwner.get()).toBeNull()
    expect(states.knownOwnerForSession('root-conflict')).toBeUndefined()
    expect(dispatcher.sessionRpcOwner('root-conflict')).toBeUndefined()
  })

  it('fails closed when lineage rows name different connections', async () => {
    const { focused, session } = await setup()

    session.$sessions.set([makeSessionInfo({ connection_id: 'source-b', id: 'root-split', profile: 'worker' })])
    session.$unlistedSessionOwnerRows.set([hiddenBot('tip-split', 'root-split', 'worker', 'source-a')])
    session.$selectedStoredSessionId.set('root-split')

    expect(focused.$focusedAgentOwner.get()).toBeNull()
  })

  it('fails closed when trusted owner evidence is missing', async () => {
    const { dispatcher, focused, session, states } = await setup()

    session.$selectedStoredSessionId.set('hidden-without-owner')

    expect(focused.$focusedAgentOwner.get()).toBeNull()
    expect(states.knownOwnerForSession('hidden-without-owner')).toBeUndefined()
    expect(dispatcher.sessionRpcOwner('hidden-without-owner')).toBeUndefined()
  })
})
