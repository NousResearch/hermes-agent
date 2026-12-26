// @vitest-environment jsdom
import { describe, expect, it } from 'vitest'

import type { FocusedChat } from '@/store/last-focused-chat'

import { focusedChatOwnerRoute, type RememberedSession } from './use-remembered-navigation'

const row = (overrides: Partial<RememberedSession>): RememberedSession => ({
  _lineage_root_id: null,
  connection_id: 'local',
  id: 'session',
  parent_session_id: null,
  profile: 'default',
  source: 'tui',
  ...overrides
})

const chat = (overrides: Partial<FocusedChat> = {}): FocusedChat => ({
  id: 'remote-chat',
  owner: { connectionId: 'esxi', profile: 'default' },
  ...overrides
})

describe('focusedChatOwnerRoute', () => {
  it('resumes through a listed row that names the exact owner', () => {
    const sessions = [row({ id: 'remote-chat', connection_id: 'esxi', profile: 'default' })]

    expect(focusedChatOwnerRoute(sessions, chat())).toEqual({
      connectionId: 'esxi',
      profile: 'default',
      targetProfile: 'default'
    })
  })

  it('trusts the remembered owner when that owner has not listed yet (slow remote at cold start)', () => {
    // Only the startup agent has listed; the remembered chat's remote owner is
    // still dialing. The workspace tab must restore to its own agent, not
    // collapse to the startup agent's chat.
    const sessions = [row({ id: 'local-chat', connection_id: 'local', profile: 'default' })]

    expect(focusedChatOwnerRoute(sessions, chat())).toEqual({ connectionId: 'esxi', profile: 'default' })
  })

  it('drops a deleted chat once its owner has listed without it', () => {
    // The owner listed other chats but not this one: it is gone, so do not
    // resurrect it — fall back to the startup agent's remembered chat.
    const sessions = [row({ id: 'other-chat', connection_id: 'esxi', profile: 'default' })]

    expect(focusedChatOwnerRoute(sessions, chat())).toBeUndefined()
  })

  it('returns undefined for no remembered chat', () => {
    expect(focusedChatOwnerRoute([], null)).toBeUndefined()
  })

  it('does not resume a delegate child row directly', () => {
    const sessions = [row({ id: 'remote-chat', connection_id: 'esxi', profile: 'default', source: 'subagent' })]

    // The child row is not a resumable owner; with the owner already listed the
    // chat resolves to nothing rather than reopening an orphan delegate.
    expect(focusedChatOwnerRoute(sessions, chat())).toBeUndefined()
  })
})
