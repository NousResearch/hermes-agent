import { atom } from 'nanostores'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const { openBotCanonicalChat, openSession, requestGatewayForAgent } = vi.hoisted(() => ({
  openBotCanonicalChat: vi.fn(),
  openSession: vi.fn(),
  requestGatewayForAgent: vi.fn()
}))

vi.mock('@/contrib/plugins-store', async () => {
  const { atom: makeAtom } = await import('nanostores')

  return { $pluginRecords: makeAtom<Record<string, { status: string }>>({}) }
})
vi.mock('@/plugins/hermes-bots/shared', () => ({ ID: 'hermes-bots' }))
vi.mock('@/plugins/hermes-bots/canonical-chat', () => ({ CANONICAL_CHAT_TITLE: 'Bot Chat', openBotCanonicalChat }))
vi.mock('@/store/connections', () => ({ $activeConnectionId: atom('local') }))
vi.mock('@/store/gateway', () => ({ requestGatewayForAgent }))
vi.mock('@/store/profile', async () => {
  const { atom: makeAtom } = await import('nanostores')

  return {
    $activeGatewayProfile: makeAtom('default'),
    resolveActiveSourceOwnerRoute: (profile: string) =>
      profile === 'botty' ? { connectionId: 'remote', profile: 'botty' } : null
  }
})
vi.mock('@/app/open-session', () => ({ openSession }))
vi.mock('../open-session', () => ({ openSession }))

import { $pluginRecords } from '@/contrib/plugins-store'
import type { InboxItem } from '@/store/inbox'
import { $messageReveal } from '@/store/message-reveal'

import { InboxChatGoneError, openInboxMessage } from './open-message'

const pluginRecords = $pluginRecords as unknown as ReturnType<typeof atom<Record<string, { status: string }>>>
const navigate = vi.fn()

const message = (over: Partial<InboxItem> = {}): InboxItem => ({
  chat_title: 'Bot Chat',
  delivered_at: 1_800_000_000,
  job_id: '',
  job_name: 'Dana needs you',
  kind: 'message',
  message_id: 42,
  preview: 'Dana needs you',
  record_id: 'r1',
  running: false,
  session_id: 'old-tip',
  unread: true,
  ...over
})

/** The profile's gateway: a "Bot Chat" title lookup answers `canonical`; `session.info` knows `live`. */
function gateway(canonical: null | string, live: string[]) {
  requestGatewayForAgent.mockImplementation(async (_connection, _profile, method, params) => {
    if (method === 'session.list') {
      return { sessions: canonical ? [{ id: canonical, title: 'Bot Chat' }] : [] }
    }

    if (method === 'session.info') {
      if (live.includes(params.session_id)) {
        return { session_id: params.session_id }
      }

      throw Object.assign(new Error('not_found'), { data: { reason: 'not_found' } })
    }

    if (method === 'session.create') {
      return { session_id: 'rt', stored_session_id: 'minted' }
    }

    return {}
  })
}

const methods = () => requestGatewayForAgent.mock.calls.map(call => [call[1], call[2]])

beforeEach(() => {
  pluginRecords.set({})
  openBotCanonicalChat.mockReset()
  openSession.mockReset()
  requestGatewayForAgent.mockReset()
  $messageReveal.set(null)
})

describe('an Inbox message opens the chat it was saved in', () => {
  it('opens the renamed original, never the new Bot Chat that took the title', async () => {
    gateway('replacement', ['old-tip', 'replacement'])

    expect(await openInboxMessage(message(), navigate)).toBe('old-tip')
    expect(openSession).toHaveBeenCalledWith('old-tip', navigate, 'in-place', {
      ownerRoute: undefined,
      workspaceMode: 'sessions'
    })
    expect(openSession).toHaveBeenCalledTimes(1)
    expect($messageReveal.get()).toMatchObject({ rowId: 42, sessionId: 'old-tip' })
    expect(methods()).not.toContainEqual(['default', 'session.create'])
  })

  it("opens a bot's renamed chat in that bot's profile, not the active one", async () => {
    pluginRecords.set({ 'hermes-bots': { status: 'loaded' } })
    gateway('replacement', ['old-tip'])

    expect(await openInboxMessage(message({ profile: 'botty' }), navigate)).toBe('old-tip')
    expect(openBotCanonicalChat).not.toHaveBeenCalled()
    expect(openSession).toHaveBeenCalledWith('old-tip', navigate, 'in-place', {
      ownerRoute: { connectionId: 'remote', profile: 'botty' },
      workspaceMode: 'sessions'
    })
    expect(new Set(methods().map(([profile]) => profile))).toEqual(new Set(['botty']))
  })

  it("goes through Bot Mode's door while the saved chat is still the profile's Bot Chat", async () => {
    pluginRecords.set({ 'hermes-bots': { status: 'loaded' } })
    gateway('old-tip', ['old-tip'])
    openBotCanonicalChat.mockResolvedValue({ openedId: 'old-tip', registryId: 'old-root' })

    expect(await openInboxMessage(message({ profile: 'botty' }), navigate)).toBe('old-tip')
    expect(openBotCanonicalChat).toHaveBeenCalledWith('botty')
    expect(openSession).not.toHaveBeenCalled()
    expect($messageReveal.get()).toMatchObject({ rowId: 42, sessionId: 'old-tip' })
  })

  it('asks no other chat to reveal the message when the door opened a different one', async () => {
    pluginRecords.set({ 'hermes-bots': { status: 'loaded' } })
    gateway('old-tip', ['old-tip'])
    openBotCanonicalChat.mockResolvedValue({ openedId: 'someone-else', registryId: 'x' })

    expect(await openInboxMessage(message(), navigate)).toBe('someone-else')
    expect($messageReveal.get()).toBeNull()
  })

  it('never creates a replacement for a deleted saved chat: it says the chat is gone', async () => {
    gateway('replacement', ['replacement'])

    await expect(openInboxMessage(message(), navigate)).rejects.toBeInstanceOf(InboxChatGoneError)
    expect(openSession).not.toHaveBeenCalled()
    expect(openBotCanonicalChat).not.toHaveBeenCalled()
    expect(methods()).not.toContainEqual(['default', 'session.create'])
    expect($messageReveal.get()).toBeNull()
  })

  it('treats a failed existence check as an open failure, not as gone', async () => {
    requestGatewayForAgent.mockImplementation(async (_c, _p, method) => {
      if (method === 'session.info') {
        throw new Error('gateway unreachable')
      }

      return { sessions: [] }
    })

    await expect(openInboxMessage(message(), navigate)).rejects.toThrow('gateway unreachable')
    expect(openSession).not.toHaveBeenCalled()
  })

  it('falls back to the Bot Chat title only for a record saved without a session', async () => {
    gateway('bot-chat-2', ['bot-chat-2'])

    expect(await openInboxMessage(message({ profile: 'botty', session_id: '' }), navigate)).toBe('bot-chat-2')
    expect(openSession).toHaveBeenCalledWith('bot-chat-2', navigate, 'in-place', {
      ownerRoute: { connectionId: 'remote', profile: 'botty' },
      workspaceMode: 'sessions'
    })
    expect($messageReveal.get()).toMatchObject({ rowId: 42, sessionId: 'bot-chat-2' })
  })
})
